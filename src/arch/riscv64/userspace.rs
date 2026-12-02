//! The riscv64 userspace loader (Phase 3 of the RISC-V port):
//! the `sret` analogue of the x86 `iretq` loader
//! (`arch::x86_64::userspace`).
//!
//! The shape is the same — parse the ELF, map its segments,
//! stack, and heap as user pages, write the [`StartInfo`] on the
//! initial user stack, register the mapped regions for the
//! dispatcher's buffer checks, and hand the entry + `sp` to
//! [`crate::interrupts::add_user_task`] — but the mechanism is
//! Sv39, not x86 paging:
//!
//! * **Pages are identity-mapped** (VA == PA): the user slots
//!   ([`layout::USER_RANGES`]) are real RAM, and the identity
//!   map left those megapages unmapped precisely so the loader
//!   can map 4 KiB user pages there (U bit set).
//! * **Copy, then protect** (the x86 discipline): segments are
//!   first mapped writable (a store into a W-clear user page
//!   faults even from S-mode), the file bytes are copied and the
//!   BSS zeroed, then each page is unmapped and remapped with its
//!   final flags (the union over the covering segments — writable
//!   if any `PF_W`, executable if any `PF_X`).
//! * **No frame allocator**: the pages are the addresses
//!   themselves — there is no separate physical frame to allocate,
//!   so the loader takes no mapper/allocator pair, only the ELF
//!   and the layout. (A real frame allocator arrives with
//!   per-process page tables, after parity.)
//! * **`sstatus.SUM` is the copy rule**: the loader copies into
//!   U-bit pages from S-mode, which faults without `SUM`. The
//!   boot code sets `SUM` once ([`enable_sum`], before any load),
//!   and the user entry `sstatus` carries it too
//!   ([`frame::USER_ENTRY_SSTATUS`]) — so the kernel side of
//!   every trap also runs with `SUM` set.
//!
//! ## Phase 9: one page table per task
//!
//! Each load now builds its own Sv39 root first
//! ([`mmu::create_user_root`]) and maps ONLY this task's pages
//! into it — the shared kernel root maps no user pages at all
//! anymore, so a task's table cannot translate another task's
//! slot. Two consequences, both resolved here rather than
//! deferred:
//!
//! * **The copy needs a temporary `satp` switch.** The pages are
//!   only mapped in the new task's root, so the byte copy (and
//!   the `StartInfo` write) runs with that root loaded: the
//!   loader saves the current `satp`, loads the new root, copies,
//!   and restores — interrupts off throughout (the boot load and
//!   the syscall gate both run that way), so nothing can preempt
//!   between the switch and the restore. The map / protect
//!   phases need no switch: the mapper walks the root pointer,
//!   not the live table.
//! * **`SUM` stays; copyin/copyout is NOT introduced.** The
//!   Phase 3 simplification (direct dereference of validated
//!   user buffers under `SUM`) survives, because the validation
//!   is now per-task: the regions are registered under the new
//!   task's pid, and [`is_user_buffer`] checks only the CURRENT
//!   task's regions (see `regions.rs`). A cross-task pointer is
//!   `-EFAULT` before anything is dereferenced — under the
//!   old global list it would have validated and then faulted
//!   in S-mode under the caller's table. The per-task table is
//!   the second line of defence, not the first.
//!
//! [`StartInfo`]: rustos_libc::StartInfo
//! [`frame::USER_ENTRY_SSTATUS`]: super::frame::USER_ENTRY_SSTATUS

use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use rustos_hal::{MapFlags, Mmu, PhysAddr, VirtAddr};
use rustos_libc::StartInfo;
use rustos_process::elf::{parse_elf, ElfError, PF_R, PF_W, PF_X};
use rustos_scheduler::TaskId;
use spin::Mutex;

use super::layout::{START_INFO_OFFSET, UserLayout};
use super::mmu::{create_user_root, load_satp, load_satp_value, read_satp, RiscvMmu};
use super::regions::UserRegions;

/// The userspace address plan, re-exported so the boot code reads
/// the layouts from the loader, the way the x86 boot code reads
/// them from `userspace`.
pub use super::layout::{COMPOSITOR_LAYOUT, HELLO_LAYOUT, INIT_LAYOUT, SH_LAYOUT, TERMINAL_LAYOUT};

/// The embedded userspace programs, baked into the kernel image
/// by `build.rs` (which looks in the riscv64 target dir for a
/// riscv64 kernel build — an x86 ELF here would be silently
/// embedded x86 code, so the triple switch there is load-bearing).
/// Empty when the program was not built before the kernel (the
/// loader reports `MissingElf` and the kernel boots without it).
pub static HELLO_ELF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hello"));
pub static SH_ELF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sh"));
pub static INIT_ELF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/init"));
pub static COMPOSITOR_ELF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/compositor"));
pub static TERMINAL_ELF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/terminal"));

/// `sstatus.SUM` (bit 18): S-mode may access user pages.
const SSTATUS_SUM: usize = 1 << 18;

/// Set `sstatus.SUM` (see the module docs). Idempotent — called
/// once at boot before any load, and again at the top of the
/// loader, so a load never runs with `SUM` clear. A trap never
/// changes `SUM`, and the user entry `sstatus` carries it, so the
/// bit stays set from here on.
pub fn enable_sum() {
    unsafe {
        core::arch::asm!("csrs sstatus, {}", in(reg) SSTATUS_SUM);
    }
}

/// A loaded program: the entry point and the initial user stack
/// pointer the kernel's task creation needs, plus the heap region
/// (already written into the `StartInfo` on that stack), the
/// per-task page-table root ([`mmu::create_user_root`], Phase 9),
/// and the mapped regions (page-rounded) for the dispatcher's
/// per-task buffer checks — returned here so
/// [`crate::interrupts::add_user_task`] can register them under
/// the pid it assigns (the loader runs before the pid exists).
#[derive(Clone, Debug)]
pub struct LoadedUserProgram {
    /// The ELF entry point (`e_entry`).
    pub entry: u64,
    /// Initial user `sp` (`stack_top - 16`, the `StartInfo` sits
    /// at `[sp]`).
    pub user_rsp: u64,
    /// Heap base handed to the program.
    pub heap_base: u64,
    /// Heap size handed to the program.
    pub heap_size: usize,
    /// Number of `PT_LOAD` segments mapped.
    pub segments: usize,
    /// The task's own Sv39 root table, physical address (Phase 9:
    /// the `satp` value the switch path loads for this task).
    pub satp_root: usize,
    /// The mapped user regions (segments, stack, heap),
    /// page-rounded — the regions the dispatcher validates this
    /// task's syscall buffers against.
    pub regions: Vec<(u64, u64)>,
}

/// Why a program could not be loaded (same variants as the x86
/// loader — the spawn errno mapping in the dispatcher is shared).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadError {
    /// The embedded ELF is empty (the program was not built
    /// before the kernel).
    MissingElf,
    /// The ELF failed validation / parsing.
    Elf(ElfError),
    /// A segment lies outside the layout, is empty, or is not
    /// readable.
    SegmentOutsideUserRange,
    /// A page-table mapping failed (out of tables — the pool is
    /// empty, so no root for the task — or a page already mapped).
    MapFailed,
}

/// Why a program could not be spawned (same variants as x86).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpawnError {
    /// No program by that name.
    UnknownProgram,
    /// The spawn context is not installed yet (before the MMU).
    NotReady,
    /// The program failed to load.
    Load(LoadError),
}

/// The mapped user regions, keyed by pid (Phase 9 — see
/// [`regions::UserRegions`]): the dispatcher's buffer checks run
/// against the CURRENT task's regions only, so a pointer into
/// another task's slot is `-EFAULT`, never a dereference under
/// the wrong table.
static USER_REGIONS: Mutex<UserRegions> = Mutex::new(UserRegions::new());

/// Register `regions` (page-rounded) under `pid`. Called by the
/// task creator once the pid exists — the loader returns the
/// regions, it does not register them (it runs before the pid
/// exists).
pub fn register_user_regions(pid: u64, regions: &[(u64, u64)]) {
    USER_REGIONS.lock().register_all(pid, regions);
}

/// A copy of all registered regions, flattened, for diagnostics.
pub fn user_regions() -> Vec<(u64, u64)> {
    USER_REGIONS.lock().all_regions()
}

/// True when `[ptr, ptr+len)` lies wholly inside one single
/// region owned by the CURRENT task (same single-region rule as
/// the old global list — a buffer straddling two regions is not
/// one region's buffer — now scoped to the calling task, see the
/// module docs). Length 0 is always true; an overflow is false;
/// with no current task (or no regions for it) any non-empty
/// buffer is false. The dispatcher calls this before the kernel
/// dereferences a user pointer, so a cross-task pointer is
/// `-EFAULT` here, never an S-mode fault under the caller's
/// per-task table.
pub fn is_user_buffer(ptr: u64, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let Some(pid) = super::interrupts::current_task_id() else {
        return false;
    };
    USER_REGIONS.lock().is_buffer(pid.0, ptr, len)
}

/// The spawn table: `(name, ELF, layout)` — exactly the programs
/// the kernel can start by name. Init is deliberately absent
/// (like x86): it is loaded once at boot, and a second init would
/// supervise nothing.
static SPAWN_PROGRAMS: &[(&str, &[u8], &UserLayout)] = &[
    ("hello", HELLO_ELF, &HELLO_LAYOUT),
    ("sh", SH_ELF, &SH_LAYOUT),
    ("compositor", COMPOSITOR_ELF, &COMPOSITOR_LAYOUT),
    ("terminal", TERMINAL_ELF, &TERMINAL_LAYOUT),
];

/// Look a program up by name (exact, case-sensitive). Unknown is
/// `None` — the dispatcher maps it to `-ESRCH`.
fn lookup_program(name: &str) -> Option<(&'static str, &'static [u8], &'static UserLayout)> {
    SPAWN_PROGRAMS
        .iter()
        .find(|(n, _, _)| *n == name)
        .map(|(n, elf, layout)| (*n, *elf, *layout))
}

/// The spawn context is ready once the MMU is live (set by
/// [`install_spawn_context`], called from the boot code after
/// `satp` is enabled). A spawn before that is `-ENOSYS`, never a
/// map into a table that is not live yet.
static SPAWN_READY: AtomicBool = AtomicBool::new(false);

/// Mark the spawn context ready. Called once at boot, after the
/// MMU is enabled — a spawn has no other way to reach the page
/// tables, and the install must happen before any task runs.
pub fn install_spawn_context() {
    SPAWN_READY.store(true, Ordering::SeqCst);
}

/// Spawn a program by name: load it and register it as a user
/// task. Returns the new task's pid. The name is the static one
/// from the spawn table (not the caller's string), so the task
/// record holds a `&'static str`.
pub fn spawn_program(name: &str) -> Result<TaskId, SpawnError> {
    if !SPAWN_READY.load(Ordering::SeqCst) {
        return Err(SpawnError::NotReady);
    }
    let (static_name, elf, layout) =
        lookup_program(name).ok_or(SpawnError::UnknownProgram)?;
    let loaded = load_user_program(elf, layout).map_err(SpawnError::Load)?;
    let pid = crate::interrupts::add_user_task(static_name, 5, &loaded);
    Ok(pid)
}

/// Load one userspace program: build its per-task page table,
/// parse the ELF, map its segments, stack, and heap as user pages
/// in THAT table, write the `StartInfo` on the initial user stack,
/// and return the entry point, the initial user `sp`, the heap,
/// the table root, and the mapped regions. Returns the entry
/// point and the initial user `sp`.
///
/// The copy-then-protect discipline (see the module docs): every
/// touched page is first mapped `R/W/U` (writable copy phase),
/// the file bytes are copied and the BSS zeroed, then each
/// segment page is unmapped and remapped with its final flags.
/// The stack and heap stay `R/W/U` (never executable) — they are
/// mapped up front, with the segments, so the `StartInfo` write
/// lands inside the same `satp` window as the copy.
///
/// The copy runs with the new task's root loaded (Phase 9): the
/// pages exist nowhere else, so the loader saves the current
/// `satp`, loads the new root, copies + writes the `StartInfo`,
/// and restores — interrupts off throughout, so nothing preempts
/// between the switch and the restore.
pub fn load_user_program(elf: &[u8], layout: &UserLayout) -> Result<LoadedUserProgram, LoadError> {
    enable_sum();
    if elf.is_empty() {
        return Err(LoadError::MissingElf);
    }
    let parsed = parse_elf(elf).map_err(LoadError::Elf)?;
    if parsed.segments.is_empty() {
        return Err(LoadError::Elf(ElfError::BadSegmentSize));
    }
    // Validate every segment against the layout before mapping
    // anything: a half-mapped program is worse than an unloaded
    // one (its regions would already be registered).
    for seg in &parsed.segments {
        if seg.vaddr < layout.code_base
            || seg
                .vaddr
                .checked_add(seg.memsz)
                .is_none_or(|end| end > layout.image_end)
            || seg.memsz == 0
            || seg.flags & PF_R == 0
        {
            return Err(LoadError::SegmentOutsideUserRange);
        }
    }

    // Phase 9: the task's own root first — every page below is
    // mapped into it, never into the shared kernel root. A
    // failed root is a failed load, never a half-mapped program
    // in the shared table.
    let root = create_user_root().ok_or(LoadError::MapFailed)?;
    let mut mmu = RiscvMmu::new(root);
    // Pages already mapped (segments share pages — the same page
    // is never mapped twice, or the second map fails
    // `AlreadyMapped`).
    let mut mapped: Vec<u64> = Vec::new();

    // Copy phase: map every touched page R/W/U.
    for seg in &parsed.segments {
        let start = seg.vaddr & !0xFFF;
        let end = (seg.vaddr + seg.memsz + 0xFFF) & !0xFFF;
        let mut page = start;
        while page < end {
            map_page_once(
                &mut mmu,
                page,
                MapFlags::READ.with(MapFlags::WRITE).with(MapFlags::USER),
                &mut mapped,
            )?;
            page += 0x1000;
        }
    }
    // Snapshot the segment pages before the stack/heap pages
    // join `mapped` — the protect phase below remaps only these.
    let seg_pages: Vec<u64> = mapped.clone();
    // Stack (16 KiB ending at the stack top) and heap (64 KiB),
    // both R/W/U, never executable.
    let stack_start = layout.stack_top - layout.stack_size as u64;
    let mut page = stack_start;
    while page < layout.stack_top {
        map_page_once(
            &mut mmu,
            page,
            MapFlags::READ.with(MapFlags::WRITE).with(MapFlags::USER),
            &mut mapped,
        )?;
        page += 0x1000;
    }
    let heap_end = layout.heap_base + layout.heap_size as u64;
    let mut page = layout.heap_base;
    while page < heap_end {
        map_page_once(
            &mut mmu,
            page,
            MapFlags::READ.with(MapFlags::WRITE).with(MapFlags::USER),
            &mut mapped,
        )?;
        page += 0x1000;
    }

    // Copy the file bytes to their exact vaddrs (segments need
    // not be page-aligned) and zero-fill the BSS tails — with
    // this task's root loaded, because the pages exist nowhere
    // else. The ELF source is the kernel image (mapped in every
    // root), the destinations are the U-bit pages just mapped.
    // The StartInfo goes on the initial user stack in the same
    // window. Then the previous table is restored: the copy
    // window is over before the protect phase touches the tables.
    let prev_satp = read_satp();
    load_satp(root);
    for seg in &parsed.segments {
        let src = &elf[seg.offset as usize..(seg.offset + seg.filesz) as usize];
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), seg.vaddr as *mut u8, src.len());
            core::ptr::write_bytes(
                (seg.vaddr + seg.filesz) as *mut u8,
                0,
                (seg.memsz - seg.filesz) as usize,
            );
        }
    }
    // The StartInfo on the initial user stack: riscv `sp` is
    // `stack_top - 16` (16-byte aligned — see
    // `layout::START_INFO_OFFSET`).
    let user_rsp = layout.stack_top - START_INFO_OFFSET;
    unsafe {
        core::ptr::write(
            user_rsp as *mut StartInfo,
            StartInfo::new(layout.heap_base as *mut u8, layout.heap_size),
        );
    }
    load_satp_value(prev_satp);

    // Protect phase: each segment page gets the union of the
    // flags of the segments covering it (writable if any `PF_W`,
    // executable if any `PF_X` — an uncovered page cannot exist
    // here, every mapped page belongs to a segment).
    for page in seg_pages {
        let mut flags = MapFlags::USER;
        let mut covered = false;
        for seg in &parsed.segments {
            let start = seg.vaddr & !0xFFF;
            let end = (seg.vaddr + seg.memsz + 0xFFF) & !0xFFF;
            if page >= start && page < end {
                covered = true;
                if seg.flags & PF_R != 0 {
                    flags = flags.with(MapFlags::READ);
                }
                if seg.flags & PF_W != 0 {
                    flags = flags.with(MapFlags::WRITE);
                }
                if seg.flags & PF_X != 0 {
                    flags = flags.with(MapFlags::EXECUTE);
                }
            }
        }
        if !covered {
            // Cannot happen (every mapped page came from a
            // segment), but a silent R-only page would be worse
            // than a loud load failure.
            return Err(LoadError::MapFailed);
        }
        mmu.unmap(VirtAddr(page as usize));
        mmu.map(
            VirtAddr(page as usize),
            PhysAddr(page as usize),
            flags,
        )
        .map_err(|_| LoadError::MapFailed)?;
    }
    mmu.flush_tlb();

    // The regions (page-rounded) for the dispatcher's per-task
    // buffer checks — returned, not registered: the task creator
    // registers them under the pid it assigns.
    let mut regions = Vec::new();
    for seg in &parsed.segments {
        regions.push((
            seg.vaddr & !0xFFF,
            (seg.vaddr + seg.memsz + 0xFFF) & !0xFFF,
        ));
    }
    regions.push((stack_start, layout.stack_top));
    regions.push((layout.heap_base, heap_end));

    Ok(LoadedUserProgram {
        entry: parsed.entry_point,
        user_rsp,
        heap_base: layout.heap_base,
        heap_size: layout.heap_size,
        segments: parsed.segments.len(),
        satp_root: root,
        regions,
    })
}

/// Map one 4 KiB page (identity: VA == PA) unless it is already
/// in `mapped` — segments share pages, and a second map of the
/// same page fails `AlreadyMapped`.
fn map_page_once(
    mmu: &mut RiscvMmu,
    page: u64,
    flags: MapFlags,
    mapped: &mut Vec<u64>,
) -> Result<(), LoadError> {
    if mapped.contains(&page) {
        return Ok(());
    }
    mmu.map(
        VirtAddr(page as usize),
        PhysAddr(page as usize),
        flags,
    )
    .map_err(|_| LoadError::MapFailed)?;
    mapped.push(page);
    Ok(())
}
