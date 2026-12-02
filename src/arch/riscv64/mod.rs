//! The riscv64 backend — **booting in Phase 1, scheduling in Phase 2**.
//!
//! What exists here: the HAL trait implementations (`RiscvCpu`,
//! `RiscvTrapFrame`), the machine constants from the report (§2,
//! QEMU `virt` memory map), the SBI calls (`sbi`), the serial
//! console (`console`: SBI DBCN first, UART0 MMIO fallback), the
//! DTB parse (`boot_hand_from_dtb` over `rustos-hal`'s `dtb`
//! module), and the Rust entry (`start::riscv_kernel_main`). The
//! assembly half of the entry (`_start`) lives in the binary crate
//! (`src/riscv_entry.rs` — see `start.rs` for why).
//!
//! Phase 2 adds: the trap entry + handler (`trap`, `frame`), the
//! Sstc/SBI-TIME timer (`timer`), the PLIC driver (`plic`), the
//! riscv context switch (in `rustos-scheduler`), the heap (`heap`),
//! and the Sv39 identity map (`mmu`), with the kernel tasks in
//! `tasks`. Phase 3 adds: the syscalls (`syscall`: the `ecall`
//! entry over the shared dispatcher), the userspace loader
//! (`userspace`: the `sret` frame), the task state the dispatcher
//! calls into (`interrupts`), and the address plan (`layout`).
//! Phase 6 adds: the display (`gpu`: VirtIO-gpu over virtio-mmio,
//! 2D mode — the framebuffer console mirroring every print).
//! Phase 7 adds: the network (`net`: VirtIO-net over virtio-mmio,
//! ARP + ICMP echo over `rustos-net`, and the `ping` syscall).
//! Phase 8 adds: SMP (`smp`: SBI HSM secondary-hart bring-up,
//! one runqueue per hart, `tp` as the hart-id register).
//! Phase 9 adds: per-process `satp` — one Sv39 root per userspace
//! task (`mmu::create_user_root`), the `satp` reload on switch
//! (`tasks::load_task_satp`), and the per-pid region table the
//! dispatcher validates against (`regions`).

use core::sync::atomic::{AtomicUsize, Ordering};
use rustos_hal::dtb::{parse_dtb, DtbError, DtbInfo};
use rustos_hal::{BootHand, Cpu};

/// The SBI DBCN console, the UART fallback, and the `riscv_print!`
/// / `riscv_println!` macros.
pub mod console;
/// The riscv64 disk driver (Phase 5): VirtIO-blk over
/// virtio-mmio, mounting the RUSTFS partition as the writable
/// root fs — Batch 15 parity for RISC-V.
pub mod disk;
/// The riscv64 display driver (Phase 6): VirtIO-gpu over
/// virtio-mmio, 2D mode — the framebuffer console, mirroring
/// every console print to the display.
pub mod gpu;
/// The trap frame + the pure trap dispatcher (Phase 2).
pub mod frame;
/// The kernel heap: the one global allocator (Phase 2).
pub mod heap;
/// The riscv64 task state the shared dispatcher calls into
/// (Phase 3): yield / block / wake / exit, the fd helpers, the
/// init registration, `IrqGuard`, and the user-task creator.
pub mod interrupts;
/// The UART input ring buffer (Phase 4): the pure push/pop/drain
/// logic `console::drain_rx` fills and `read_stdin` empties.
pub mod input;
/// The riscv64 userspace address plan (Phase 3): the slots the
/// loader maps and the MMU carves out of the identity map.
pub mod layout;
/// The Sv39 MMU: one shared identity-mapped table (Phase 2),
/// plus one root per userspace task (Phase 9).
pub mod mmu;
/// The riscv64 network stack (Phase 7): VirtIO-net over
/// virtio-mmio, ARP + ICMP echo over `rustos-net`, and the
/// `ping` syscall — the first network traffic on the new
/// architecture.
pub mod net;
/// The PLIC driver (Phase 2).
pub mod plic;
/// The per-task user regions (Phase 9): the dispatcher's buffer
/// checks, keyed by pid — the check that keeps a cross-task
/// pointer an `-EFAULT` instead of an S-mode fault under a
/// per-task table.
pub mod regions;
/// The SBI calls (`ecall` to OpenSBI): DBCN console, system reset, timer.
pub mod sbi;
/// SMP (Phase 8): SBI HSM secondary-hart bring-up, one runqueue
/// per hart, and the per-hart / shared audit.
pub mod smp;
/// The Rust entry point (`riscv_kernel_main`).
pub mod start;
/// The riscv64 syscall devices + entry (Phase 3): the `ecall`
/// path over the shared dispatcher.
pub mod syscall;
/// The kernel tasks: idle + workers on the shared scheduler (Phase 2).
pub mod tasks;
/// The timer: Sstc first, SBI TIME fallback (Phase 2).
pub mod timer;
/// The trap handler: `scause` dispatch, `stvec`, `sscratch` (Phase 2).
pub mod trap;
/// The riscv64 userspace loader (Phase 3): the `sret` analogue of
/// the x86 `iretq` loader — ELF parse, user-page mapping,
/// `StartInfo`, the spawn table.
pub mod userspace;
/// The riscv64 virtio-input glue (Desktop Phase 1): probe the
/// DTB's virtio slots for device ID 18, keep the keyboards and
/// mice that come up, wire their PLIC IRQs, and feed their
/// events into one kernel ring the `input_poll` syscall drains.
pub mod virtio_input;

/// The riscv trap frame, re-exported at the module root (it lives
/// in [`frame`] now, with the dispatcher).
pub use frame::RiscvTrapFrame;

/// DRAM base on QEMU's `virt` machine (report §2). OpenSBI sits at
/// the bottom of it; the kernel loads at [`KERNEL_BASE`].
pub const RAM_BASE: usize = 0x8000_0000;

/// The kernel load address: OpenSBI jumps here in S-mode with `a0`
/// = hart id, `a1` = DTB pointer. **Not** `0x80000000` (see the
/// module docs).
pub const KERNEL_BASE: usize = 0x8020_0000;

/// UART0 (16550) MMIO base, IRQ 10 — the same UART the x86_64
/// kernel already drives, reached through MMIO here instead of ISA
/// I/O ports (`0x3F8` there).
pub const UART0_BASE: usize = 0x1000_0000;

/// PLIC (interrupt controller) base.
pub const PLIC_BASE: usize = 0x0C00_0000;

/// CLINT (timer + software interrupts) base. M-mode only under
/// OpenSBI (PMP-protected) — S-mode uses SBI TIME or Sstc instead
/// (report §4); the constant is named here so the Phase 2 timer
/// code does not have to go looking for it.
pub const CLINT_BASE: usize = 0x0200_0000;

/// SiFive test finisher: writing `0x5555` here powers off (the
/// riscv equivalent of ACPI poweroff, in one store).
pub const TEST_FINISHER_BASE: usize = 0x0010_0000;

/// `sstatus.SIE` — the supervisor interrupt-enable bit (bit 1).
const SSTATUS_SIE: usize = 1 << 1;

/// The hart id, saved by `_start` from `a0` before anything else
/// runs. There is no S-mode CSR that reads it back (`mhartid` is
/// M-mode only), so the boot code must save it — this static is
/// where it lives on the host (where there is no `tp` to read) and
/// where the boot hart's id is recorded. On riscv64 the live value
/// is the `tp` register (see [`RiscvCpu::hart_id`]): `tp` is
/// per-hart hardware state, so it stays right when a second hart
/// runs the same code — a single static cannot do that, which is
/// why Phase 8 moved the read to `tp`. `usize::MAX` until `_start`
/// sets it (Phase 1).
static HART_ID: AtomicUsize = AtomicUsize::new(usize::MAX);

/// The riscv64 [`Cpu`] implementation: interrupt masking through
/// `sstatus.SIE`, halting through `wfi`, identity through the
/// saved hart id.
pub struct RiscvCpu;

impl RiscvCpu {
    /// Save the hart id from `a0` at boot. Called once per hart,
    /// by `_start` (Phase 1) and by the secondary entry (Phase 8),
    /// before any task runs. On riscv64 this writes `tp` — the
    /// register [`Cpu::hart_id`] reads — as well as the static
    /// (the static is the host fallback and the boot hart's
    /// record). `tp` is safe to use as the hart id: the trap
    /// entry saves and restores it per frame, `switch()`/`enter()`
    /// never touch it, and the userspace programs never use it
    /// (the xv6-riscv precedent — `tp` holds the hart id there
    /// too) — so it reads as this hart's id in every context a
    /// kernel task can be in, on every hart.
    pub fn set_hart_id(hart_id: usize) {
        HART_ID.store(hart_id, Ordering::Release);
        #[cfg(target_arch = "riscv64")]
        unsafe {
            core::arch::asm!("mv tp, {}", in(reg) hart_id);
        }
    }
}

impl Cpu for RiscvCpu {
    fn interrupts_enabled() -> bool {
        let sstatus: usize;
        unsafe {
            core::arch::asm!("csrr {}, sstatus", out(reg) sstatus);
        }
        sstatus & SSTATUS_SIE != 0
    }

    fn disable_interrupts() {
        unsafe {
            core::arch::asm!("csrci sstatus, 2");
        }
    }

    fn enable_interrupts() {
        unsafe {
            core::arch::asm!("csrsi sstatus, 2");
        }
    }

    fn halt() -> ! {
        // `wfi` returns on an interrupt, so a halt loop must loop
        // it — one `wfi` would resume into whatever comes next.
        loop {
            unsafe {
                core::arch::asm!("wfi");
            }
        }
    }

    fn hart_id() -> usize {
        // On riscv64 the hart id lives in `tp` (see
        // `set_hart_id`): per-hart state, so a second hart reads
        // its own id from the same call. On the host there is no
        // `tp` — the static is the fallback (host tests never run
        // two harts, so the single value is the right answer
        // there).
        #[cfg(target_arch = "riscv64")]
        {
            let tp: usize;
            unsafe {
                core::arch::asm!("mv {}, tp", out(reg) tp);
            }
            tp
        }
        #[cfg(not(target_arch = "riscv64"))]
        {
            HART_ID.load(Ordering::Acquire)
        }
    }
}

// No `#[cfg(test)]` module here on purpose: this module only
// compiles for `riscv64`, and there is no riscv test harness to run
// host tests under — a test module would never compile anywhere.
// The host-testable pieces live in their own files and are aliased
// into `arch` for host tests (see `arch/mod.rs`): the trap frame +
// dispatcher (`frame.rs`), the PLIC register math (`plic.rs`), the
// timer deadline math (`timer.rs`).

/// The largest DTB the kernel will believe: a QEMU `virt` DTB is
/// ~10–30 KiB. The header's totalsize bounds the slice the parser
/// reads, so a garbage totalsize must be rejected *before* the
/// slice is formed — forming a slice over an unbounded length would
/// be a lie about what memory is valid.
const MAX_DTB_BYTES: usize = 1024 * 1024;

/// Read and parse the DTB at `dtb_ptr`, returning the full
/// [`DtbInfo`]. The totalsize comes from the FDT header itself
/// (bytes 4..8, big-endian); a null pointer or an implausible size
/// fails before any slice is formed. No trap handler exists yet
/// when this runs (the parse happens before `stvec` is installed),
/// so a fault here would hang silently — the pointer comes from
/// OpenSBI, which always hands over a valid DTB on QEMU `virt`,
/// and the cap above is the only defence this phase has.
fn read_dtb_info(dtb_ptr: usize) -> Result<DtbInfo, DtbError> {
    if dtb_ptr == 0 {
        return Err(DtbError::NullPointer);
    }
    let total_size = unsafe {
        let raw = core::ptr::read_unaligned((dtb_ptr + 4) as *const u32);
        u32::from_be(raw) as usize
    };
    if total_size == 0 || total_size > MAX_DTB_BYTES {
        return Err(DtbError::TooSmall);
    }
    let bytes = unsafe { core::slice::from_raw_parts(dtb_ptr as *const u8, total_size) };
    parse_dtb(bytes)
}

/// Build the firmware handoff from the DTB OpenSBI hands over in
/// `a1`.
///
/// RAM base/size come from the `/memory` node, the console address
/// from the `ns16550a` node; there is no ramdisk on RISC-V yet
/// (Phase 1 has no disk — the ramdisk arrives embedded or via
/// VirtIO-blk in Phase 5, so `ramdisk` is `None`). A parse failure
/// is an `Err`, not a panic: `riscv_kernel_main` prints it on the
/// SBI console and parks, which is debuggable — a silent hang or a
/// guessed RAM size would not be.
pub fn boot_hand_from_dtb(hart_id: usize, dtb_ptr: usize) -> Result<BootHand, DtbError> {
    let info = read_dtb_info(dtb_ptr)?;
    Ok(BootHand::new(
        hart_id,
        info.ram_base,
        info.ram_len,
        None,
        info.uart_base,
    ))
}

/// The full DTB parse (PLIC address, ISA string) for callers that
/// need more than the handoff: the boot lines in
/// [`start::riscv_kernel_main`]. A second parse of the same blob —
/// cheap at boot, and it keeps `boot_hand_from_dtb`'s contract to
/// just the handoff.
pub fn dtb_info(dtb_ptr: usize) -> Result<DtbInfo, DtbError> {
    read_dtb_info(dtb_ptr)
}
