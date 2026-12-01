//! The Sv39 MMU (Phase 2 of the RISC-V port): one shared
//! identity-mapped table — and, since Phase 9, one root per
//! userspace task.
//!
//! Layout (built by [`init_identity_map`], using
//! `rustos-memory`'s Sv39 PTE helpers):
//!
//! * `root[0]` → one L1 table with 512 2 MiB megapages covering the
//!   low 1 GiB (devices: the test finisher, CLINT, PLIC, UART0, the
//!   virtio slots — R/W, no X, no U).
//! * `root[2]` → one L1 table with `ram_len / 2 MiB` megapages
//!   covering RAM at `0x80000000` (R/W/X, no U) — EXCEPT the
//!   megapages overlapping the userspace slots
//!   ([`layout::USER_RANGES`], Phase 3): those L1 entries stay
//!   invalid until the userspace loader maps 4 KiB user pages
//!   into them, because a 4 KiB map cannot land where a megapage
//!   leaf already sits.
//! * Everything else is unmapped, so a stray access faults loudly
//!   instead of translating to nowhere.
//!
//! The tables are `#[repr(align(4096))]` statics: the heap cannot
//! guarantee 4 KiB alignment, and the tables must exist before the
//! heap does anyway. All kernel mappings carry A|D (accessed /
//! dirty) up front — Sv39 faults on first access to a page whose
//! A bit is clear, and Phase 2 has no A-fault handler to set it
//! (the fault path halts), so lazy A/D would turn every first
//! touch into a fatal fault.
//!
//! `satp` is enabled LAST, after traps / timer / scheduler are
//! wired, with boot lines bracketing it, so a bad mapping localizes
//! instead of looking like a trap or timer failure.
//!
//! ## Phase 9: per-task page tables
//!
//! The shared root above is now the *kernel* root: kernel tasks
//! (idle, workers, secondaries) run under it, and it maps NO user
//! pages at all. Each userspace task gets its own root from
//! [`create_user_root`]:
//!
//! * `root[0]` → the SAME shared device L1 (supervisor-only —
//!   sharing is safe: the table never changes after
//!   `init_identity_map`, and U-mode cannot touch it without the
//!   U bit).
//! * `root[2]` → a per-task COPY of the RAM L1: the kernel
//!   megapage leaves copied verbatim (supervisor-only), the
//!   userspace-slot entries invalid — the loader then maps ONLY
//!   this task's own pages into that copy, so another task's slot
//!   stays unmapped in this root and a cross-task access faults
//!   (page fault, kill only that task) instead of translating.
//! * `root[1]` and the rest stay 0.
//!
//! No trampoline page: the report's sketch (§10) assumes the xv6
//! shape, where the kernel is NOT mapped in the user table and the
//! trap entry must switch `satp` to reach the kernel. RustOS maps
//! the whole kernel supervisor-only into every user root, so the
//! trap entry, the handler, the kernel stacks, the devices, and
//! the heap are all reachable with the user's table still loaded
//! — the trap path is unchanged, and the `satp` reload happens
//! only on the context switch into a task ([`load_task_satp`] in
//! `tasks.rs`, before the register switch — both stacks and all
//! code are mapped in either table, so the switch runs identically
//! under the old or the new root). The trapframe is per-task
//! already (each task's frame lives in its own kernel-stack
//! buffer), so the "per-process trapframe" half of the sketch was
//! already built in Phase 3.
//!
//! Budget: the table pool ([`MAP_POOL_LEN`]) hands out 5 tables
//! per user task (root + RAM L1 copy + ~3 L0 tables for code /
//! stack / heap) — 128 tables cover ~25 user-task loads. Tables
//! are never freed (no reaper yet, like the task stacks): a spawn
//! past the budget fails with `MapFailed`, never a corrupt table.
//! The pool is only spent on per-task roots now — nothing maps
//! into the shared root after Phase 9, so the whole pool is the
//! per-task budget.

use core::sync::atomic::{AtomicUsize, Ordering};

use rustos_hal::{MapError, MapFlags, Mmu, PhysAddr, VirtAddr};
use rustos_memory::sv39::{pte_new, satp_root_pa, satp_sv39, Sv39Mapper, Sv39Table};
use rustos_memory::{SV39_PTE_A, SV39_PTE_D, SV39_PTE_G, SV39_PTE_R, SV39_PTE_W, SV39_PTE_X};

use super::RAM_BASE;

/// One 4 KiB page table, 4 KiB aligned (a PTE points at it by
/// physical page number, so the alignment is load-bearing).
#[repr(align(4096))]
#[derive(Clone, Copy)]
struct AlignedTable(Sv39Table);

/// The root table (level 2).
static mut ROOT_TABLE: AlignedTable = AlignedTable([0; 512]);
/// The L1 table for VPN[2] = 0 (the low 1 GiB: devices).
static mut LOW_L1_TABLE: AlignedTable = AlignedTable([0; 512]);
/// The L1 table for VPN[2] = 2 (RAM at `0x80000000`).
static mut RAM_L1_TABLE: AlignedTable = AlignedTable([0; 512]);

/// Pool of tables for [`Mmu::map`] and [`create_user_root`]
/// (Phase 9): roots, RAM L1 copies, and L0 tables for user pages.
/// Each table is handed out once; 128 covers ~25 user-task loads
/// at 5 tables each (root + L1 copy + ~3 L0 tables) with headroom.
/// Nothing maps into the shared root after Phase 9, so the whole
/// pool is the per-task budget — a spawn past it fails cleanly
/// with `MapFailed` (see the module docs).
const MAP_POOL_LEN: usize = 128;
static mut MAP_POOL: [AlignedTable; MAP_POOL_LEN] = [AlignedTable([0; 512]); MAP_POOL_LEN];
static MAP_POOL_NEXT: AtomicUsize = AtomicUsize::new(0);

/// Flags for device megapages: readable, writable, global,
/// accessed, dirty — never executable, never userspace.
const DEV_FLAGS: u64 = SV39_PTE_R | SV39_PTE_W | SV39_PTE_G | SV39_PTE_A | SV39_PTE_D;
/// Flags for RAM megapages: as above, plus executable (the kernel
/// runs from RAM).
const RAM_FLAGS: u64 = DEV_FLAGS | SV39_PTE_X;

/// Build the identity map: the two L1 tables plus the root's two
/// pointers. Returns the root table's physical address (== its
/// address: the tables live in the kernel image, identity-mapped).
/// `ram_len` comes from the DTB and is rounded up to whole
/// megapages.
///
/// The userspace carve-out (Phase 3): a RAM megapage overlapping
/// a userspace slot ([`layout::USER_RANGES`]) is NOT mapped here.
/// Its L1 entry stays invalid, so the userspace loader can map
/// 4 KiB user pages (U bit set) into that span later — a 4 KiB
/// map under an existing megapage leaf is refused with
/// `AlreadyMapped`, and a megapage cannot carry the U bit the
/// user pages need anyway. The kernel never touches those VAs
/// except through a user page (with `sstatus.SUM` set), so the
/// holes are invisible to it.
pub fn init_identity_map(ram_len: usize) -> usize {
    unsafe {
        let root = &mut *core::ptr::addr_of_mut!(ROOT_TABLE);
        let low = &mut *core::ptr::addr_of_mut!(LOW_L1_TABLE);
        let ram = &mut *core::ptr::addr_of_mut!(RAM_L1_TABLE);
        // Root pointers (V only: R=W=X=0 means "next level").
        root.0[0] = pte_new(low.0.as_ptr() as usize, 0);
        root.0[2] = pte_new(ram.0.as_ptr() as usize, 0);
        // Low 1 GiB: 512 megapages, devices (R/W, no X).
        for (i, slot) in low.0.iter_mut().enumerate() {
            *slot = pte_new(i * 2 * 1024 * 1024, DEV_FLAGS);
        }
        // RAM: ram_len rounded up to whole megapages, skipping
        // the userspace slots (see the doc comment above).
        let pages = ram_len.div_ceil(2 * 1024 * 1024);
        for (i, slot) in ram.0.iter_mut().take(pages).enumerate() {
            let base = RAM_BASE + i * 2 * 1024 * 1024;
            if super::layout::USER_RANGES
                .iter()
                .any(|(start, end)| base < *end as usize && base + 2 * 1024 * 1024 > *start as usize)
            {
                continue;
            }
            *slot = pte_new(base, RAM_FLAGS);
        }
        root.0.as_ptr() as usize
    }
}

/// The root table's physical address (== its address: the tables
/// live in the kernel image, identity-mapped). This is the shared
/// kernel root — the table kernel tasks run under, and the one
/// [`create_user_root`] copies the RAM L1 from. The userspace
/// loader builds its [`RiscvMmu`] over a per-task root, not this
/// one (Phase 9).
pub fn root_pa() -> usize {
    unsafe { &*core::ptr::addr_of!(ROOT_TABLE) }.0.as_ptr() as usize
}

/// Write `satp` (MODE Sv39, root PPN) and fence the TLB. The
/// caller prints the bracketing boot lines. After this returns,
/// every access goes through the identity map — the code keeps
/// running because the map is identity, so the next instruction
/// fetch lands at the same address it would have without the MMU.
pub fn enable(root_pa: usize) {
    load_satp(root_pa);
}

/// Write a raw `satp` value and fence the TLB. The loader uses
/// this to restore the previously-loaded table after its
/// temporary switch into a new task's root (it saved the raw
/// value with [`read_satp`], not a root address).
pub fn load_satp_value(satp: usize) {
    unsafe {
        core::arch::asm!("csrw satp, {}", in(reg) satp);
        core::arch::asm!("sfence.vma");
    }
}

/// Write `satp` for the root table at `root_pa` (MODE Sv39) and
/// fence the TLB. The switch path calls this before the register
/// switch into a task — the incoming task's root (a user task) or
/// the shared kernel root (a kernel task). The fence is load-
/// bearing: without ASIDs, a stale TLB entry from the outgoing
/// task's table could translate an address the incoming task must
/// fault on.
pub fn load_satp(root_pa: usize) {
    load_satp_value(satp_sv39(root_pa));
}

/// Read the current `satp` value (MODE + ASID + root PPN). The
/// loader saves it before its temporary switch into a new task's
/// root and restores it with [`load_satp_value`].
pub fn read_satp() -> usize {
    let satp: usize;
    unsafe {
        core::arch::asm!("csrr {}, satp", out(reg) satp);
    }
    satp
}

/// The root physical address behind a `satp` value (the inverse
/// of the MODE/PPN encoding in [`load_satp`]).
pub fn satp_value_root_pa(satp: usize) -> usize {
    satp_root_pa(satp)
}

/// Build one userspace task's Sv39 root table (Phase 9): a root
/// whose `root[0]` points at the shared device L1 and whose
/// `root[2]` points at a per-task COPY of the RAM L1 — the kernel
/// megapage leaves copied verbatim (supervisor-only), the
/// userspace-slot entries invalid, ready for the loader to map
/// ONLY this task's own pages into. Returns the root's physical
/// address (== its address: the tables live in the kernel image,
/// identity-mapped), or `None` when the table pool is empty.
///
/// Must run after [`init_identity_map`] (the RAM L1 copy is
/// copied from it) and before the task is ever switched to. The
/// tables are never freed — see the module docs for the budget.
pub fn create_user_root() -> Option<usize> {
    let root = RiscvMmu::alloc_table()?;
    let ram_l1 = RiscvMmu::alloc_table()?;
    unsafe {
        let low = &*core::ptr::addr_of!(LOW_L1_TABLE);
        let ram = &*core::ptr::addr_of!(RAM_L1_TABLE);
        let root_table = &mut *root;
        let l1_table = &mut *ram_l1;
        // The kernel megapages, copied: every RAM leaf the
        // identity map built, supervisor-only — and the
        // userspace-slot entries, which are invalid in the shared
        // table and stay invalid here until the loader maps this
        // task's own pages into them.
        l1_table.copy_from_slice(&ram.0);
        root_table[0] = pte_new(low.0.as_ptr() as usize, 0);
        root_table[2] = pte_new(ram_l1 as *const Sv39Table as usize, 0);
    }
    Some(root as *const Sv39Table as usize)
}

/// Translate a HAL [`MapFlags`] to Sv39 PTE bits. A|D are always
/// set (see the module docs): the kernel never uses lazy accessed /
/// dirty tracking.
fn hal_flags_to_sv39(flags: MapFlags) -> u64 {
    let mut bits = SV39_PTE_A | SV39_PTE_D;
    if flags.contains(MapFlags::READ) {
        bits |= SV39_PTE_R;
    }
    if flags.contains(MapFlags::WRITE) {
        bits |= SV39_PTE_W;
    }
    if flags.contains(MapFlags::EXECUTE) {
        bits |= SV39_PTE_X;
    }
    if flags.contains(MapFlags::USER) {
        bits |= rustos_memory::SV39_PTE_U;
    }
    if flags.contains(MapFlags::GLOBAL) {
        bits |= SV39_PTE_G;
    }
    bits
}

/// The riscv64 [`Mmu`] implementation: an Sv39 table rooted at
/// `root` — the shared kernel root for the boot-time identity map,
/// or one task's own root for the loader (Phase 9). `map`
/// allocates its intermediate tables from the static
/// [`MAP_POOL`]; the mapper only ever walks the table it was
/// built over, so mapping into a not-yet-loaded per-task root
/// never touches the live table.
pub struct RiscvMmu {
    root: *mut Sv39Table,
}

impl RiscvMmu {
    /// An MMU over the table at `root_pa` (the identity map's root
    /// after [`init_identity_map`]).
    pub fn new(root_pa: usize) -> Self {
        Self {
            root: root_pa as *mut Sv39Table,
        }
    }

    /// Hand out one zeroed L0 table from the static pool, or `None`
    /// when the pool is empty.
    fn alloc_table() -> Option<*mut Sv39Table> {
        let i = MAP_POOL_NEXT.fetch_add(1, Ordering::SeqCst);
        if i >= MAP_POOL_LEN {
            return None;
        }
        let table = unsafe { &mut *core::ptr::addr_of_mut!(MAP_POOL).cast::<AlignedTable>().add(i) };
        Some(&mut table.0)
    }
}

impl Mmu for RiscvMmu {
    fn map(&mut self, va: VirtAddr, pa: PhysAddr, flags: MapFlags) -> Result<(), MapError> {
        // The HAL and `rustos-memory` both define `PhysAddr` /
        // `VirtAddr` — distinct newtypes (hal: `usize`, memory:
        // `u64`). Convert at the boundary; the walker speaks
        // memory's.
        let va = rustos_memory::VirtAddr::new(va.as_usize() as u64);
        let pa = rustos_memory::PhysAddr::new(pa.as_usize() as u64);
        let mut mapper = Sv39Mapper::from_root(self.root);
        mapper
            .map(va, pa, hal_flags_to_sv39(flags), &mut || Self::alloc_table())
            .map_err(|e| match e {
                rustos_memory::Sv39MapError::AlreadyMapped => MapError::AlreadyMapped,
                _ => MapError::OutOfFrames,
            })
    }

    fn unmap(&mut self, va: VirtAddr) {
        let va = rustos_memory::VirtAddr::new(va.as_usize() as u64);
        let mut mapper = Sv39Mapper::from_root(self.root);
        let _ = mapper.unmap(va);
    }

    fn switch(&mut self, root: PhysAddr) {
        enable(root.as_usize());
    }

    fn flush_tlb(&mut self) {
        unsafe {
            core::arch::asm!("sfence.vma");
        }
    }
}
