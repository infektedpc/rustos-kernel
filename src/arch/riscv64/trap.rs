//! The riscv64 trap handler (Phase 2 of the RISC-V port): `scause`
//! dispatch.
//!
//! The entry asm (`riscv_trap_entry`, in the binary crate — the
//! linker must definitely pull it in, like `_start`) saves all 32
//! registers into the `sscratch` trap frame and calls
//! [`riscv_trap_handler`] with the frame pointer. This module is the
//! Rust half: read `scause`, dispatch through the pure
//! [`dispatch_trap`](super::frame::dispatch_trap) (see `frame.rs`),
//! and act:
//!
//! * **Timer (cause 5):** re-arm, tick the *current hart's*
//!   scheduler, switch on `Preempt` — the re-arm happens *before*
//!   the switch (the x86 EOI-before-switch rule, one arch over: a
//!   suspended handler must not leave the next tick unprogrammed,
//!   or the timer wedges the moment the handler suspends).
//! * **External (cause 11):** PLIC claim/complete; UART0 (IRQ 10)
//!   drains RX (a keypress echoes — the external path, live).
//!   A virtio-input IRQ (Desktop Phase 1) acks + drains its
//!   device's events into the kernel input ring, bounded and
//!   silent (see `virtio_input::handle_input_irq`).
//!   Hart-0-only (Phase 8): only hart 0 enables `SEIE`, so only
//!   hart 0 can ever take an external interrupt — a secondary
//!   hart that somehow lands here refuses to touch the PLIC
//!   (its claim register would be hart 0's context-1 register,
//!   not its own) and returns.
//! * **Ecall (8/9):** the syscall path (Phase 3): read the number
//!   from `a7` and the args from `a0`–`a2` through the HAL
//!   `TrapFrame` trait, call the shared dispatcher
//!   (`riscv_syscall_entry`), and write the return value back to
//!   `a0`. `sepc` was already advanced by 4 in `dispatch_trap`,
//!   so the program resumes after its `ecall`.
//! * **Page fault (12/13/15) or anything else:** a fault from a
//!   U-mode task kills only that task (print `scause`/`sepc`/
//!   `stval`, terminate with code -1 — the x86 fault-isolation
//!   rule, one arch over); a fault from S-mode is a kernel bug
//!   and halts, never a silent hang.
//!
//! `sscratch` discipline (the Batch 12 lesson, one register over):
//! `sscratch` holds the current task's trap-frame pointer. The
//! entry swaps it to get the pointer, saves the registers, then
//! restores `sscratch` to the frame pointer *before* calling this
//! handler — no arch state is held across the suspendable call
//! (the scheduler, below). `switch()`/`enter()` re-establish
//! `sscratch` from the incoming task's context, so a resumed task
//! finds its own frame again.

use core::sync::atomic::Ordering;

use rustos_hal::InterruptController;
use rustos_hal::TrapFrame;
use rustos_scheduler::TickOutcome;
use spin::Mutex;

use super::console;
use super::frame::{dispatch_trap, RiscvTrapFrame, TrapOutcome};
use super::plic::{RiscvInterruptController, IRQ_UART0};
use super::smp::MAX_HARTS;
use super::tasks::{current_hart, scheduler, switch_to_task, TOTAL_TICKS};
use super::timer::RiscvTimer;
use super::RiscvCpu;
use crate::riscv_println;
use rustos_hal::Cpu;

// The trap entry, defined by the binary crate's assembly (see
// `src/riscv_entry.rs`): the linker pulls it in because this
// module references it.
unsafe extern "C" {
    fn riscv_trap_entry();
}

/// The per-hart trap frames: what `sscratch` points at before
/// any task exists on that hart (the boot context's frame — each
/// hart's idle task keeps using its own, see `tasks.rs`). One
/// frame per hart (Phase 8): a single static was correct while
/// only hart 0 trapped, but two harts sharing one frame would
/// save one's registers over the other's. Statics in BSS,
/// zero-initialised.
pub static mut HART_TRAP_FRAMES: [RiscvTrapFrame; MAX_HARTS] =
    [RiscvTrapFrame::new(); MAX_HARTS];

/// The trap frame for `hart` (its idle task's frame — the
/// `sscratch` value that hart's boot context runs with).
pub fn hart_trap_frame(hart: usize) -> *mut RiscvTrapFrame {
    let hart = hart.min(MAX_HARTS - 1);
    unsafe { core::ptr::addr_of_mut!(HART_TRAP_FRAMES).cast::<RiscvTrapFrame>().add(hart) }
}

/// The boot trap frame: hart 0's frame (the Phase 2 name, kept
/// for the one caller that means "this hart's boot frame" on the
/// boot hart — `tasks.rs` uses [`hart_trap_frame`] for every
/// hart, secondaries included).
pub fn boot_trap_frame() -> *mut RiscvTrapFrame {
    hart_trap_frame(0)
}

/// The PLIC, once the boot code has created it. `None` until
/// [`init_plic`] runs (before interrupts are enabled, so the
/// handler can never observe it half-built).
pub static PLIC: Mutex<Option<RiscvInterruptController>> = Mutex::new(None);

/// Install `stvec` (direct mode: every trap goes to
/// `riscv_trap_entry`). Returns the entry address, for the boot
/// line. Direct mode is what RustOS wants (report §3): one entry,
/// the `scause` dispatch in Rust.
pub fn install_trap_entry() -> usize {
    let addr = riscv_trap_entry as *const () as usize;
    unsafe {
        core::arch::asm!("csrw stvec, {}", in(reg) addr);
    }
    addr
}

/// Point `sscratch` at `hart`'s trap frame. Called once per hart,
/// before any trap can occur on it (right after `stvec` is
/// installed on that hart).
pub fn set_hart_sscratch(hart: usize) {
    let addr = hart_trap_frame(hart) as usize;
    unsafe {
        core::arch::asm!("csrw sscratch, {}", in(reg) addr);
    }
}

/// Point `sscratch` at the boot trap frame (hart 0). The Phase 2
/// name — the boot hart's call site keeps it; secondaries call
/// [`set_hart_sscratch`] with their own hart.
pub fn set_boot_sscratch() {
    set_hart_sscratch(0);
}

/// Enable supervisor interrupts: `sie` gets STIE (timer) + SEIE
/// (external), then `sstatus.SIE`. Called last in the boot
/// sequence, after traps / timer / PLIC / tasks / MMU are all wired
/// — a tick landing earlier would take a handler that is not ready.
pub fn enable_interrupts() {
    // sie bits: STIE = 1<<5, SEIE = 1<<9.
    const SIE_MASK: usize = (1 << 5) | (1 << 9);
    unsafe {
        core::arch::asm!("csrs sie, {}", in(reg) SIE_MASK);
    }
    RiscvCpu::enable_interrupts();
}

/// Enable the timer interrupt only (Phase 8): `sie` gets STIE,
/// then `sstatus.SIE`. The secondary harts' enable — they never
/// claim the PLIC (hart-0-only, see `handle_external`), so `SEIE`
/// stays clear on them and an external interrupt can never land
/// on a hart whose PLIC context was never programmed.
pub fn enable_timer_interrupt() {
    // sie bit: STIE = 1<<5.
    const SIE_MASK: usize = 1 << 5;
    unsafe {
        core::arch::asm!("csrs sie, {}", in(reg) SIE_MASK);
    }
    RiscvCpu::enable_interrupts();
}

/// Create the PLIC over `base`, initialise it, enable UART0's IRQ,
/// and arm the UART's own receive interrupt. Called once at boot,
/// before interrupts are enabled.
pub fn init_plic(base: usize) {
    let mut ctrl = RiscvInterruptController::new(base);
    ctrl.init();
    ctrl.enable_irq(IRQ_UART0);
    *PLIC.lock() = Some(ctrl);
    console::enable_rx_interrupt();
}

/// Enable one more PLIC IRQ on hart 0's S-mode context (Desktop
/// Phase 1): the virtio-input bring-up calls this for each live
/// input device's IRQ, after the device is installed — so an IRQ
/// can never fire for a device the handler does not know — and
/// before interrupts go on, so the enable cannot race a trap.
/// A no-op when the PLIC is not installed yet (it always is by
/// the time a device comes up — `init_plic` runs first).
pub fn enable_plic_irq(irq: u32) {
    if let Some(plic) = PLIC.lock().as_mut() {
        plic.enable_irq(irq);
    }
}

/// Read `scause` (the trap cause: bit 63 = interrupt, low bits =
/// the cause code).
fn read_scause() -> usize {
    let cause: usize;
    unsafe {
        core::arch::asm!("csrr {}, scause", out(reg) cause);
    }
    cause
}

/// The Rust trap handler, called by `riscv_trap_entry` with the
/// trap-frame pointer in `a0`. Never returns on a fault (a
/// U-mode fault switches away to the next task inside
/// `exit_current_task`; an S-mode fault halts); on a timer /
/// external interrupt — or an `ecall` — it returns to the entry
/// asm, which restores the frame and `sret`s — possibly into
/// another task, if the tick preempted this one.
///
/// # Safety
///
/// `frame` must point at a valid, writable `RiscvTrapFrame` (the
/// one `sscratch` held on entry). Only the assembly entry calls
/// this, with exactly that pointer.
#[no_mangle]
pub unsafe extern "C" fn riscv_trap_handler(frame: *mut RiscvTrapFrame) {
    let frame = unsafe { &mut *frame };
    let scause = read_scause();
    match dispatch_trap(frame, scause) {
        TrapOutcome::Timer => handle_timer(),
        TrapOutcome::External => handle_external(),
        TrapOutcome::Ecall => handle_ecall(frame),
        TrapOutcome::Fault { cause } => handle_fault(frame, scause, cause),
        TrapOutcome::UnknownInterrupt { cause } => {
            riscv_println!(
                "riscv: TRAP unknown interrupt scause={:#x} sepc={:#x}; halting",
                cause, frame.sepc
            );
            RiscvCpu::halt();
        }
        TrapOutcome::UnknownException { cause } => handle_fault(frame, scause, cause),
    }
}

/// One `ecall` from U-mode (Phase 3): the syscall path. The number
/// comes from `a7`, the args from `a0`–`a2`, the return value goes
/// back into `a0` — the HAL `TrapFrame` roles — and `sepc` was
/// already advanced by 4 in `dispatch_trap`, so the program
/// resumes after its `ecall`. The dispatcher is the shared one
/// (`crate::syscall::dispatch` through `riscv_syscall_entry`),
/// never a riscv fork of it.
fn handle_ecall(frame: &mut RiscvTrapFrame) {
    let number = frame.syscall_number() as u64;
    let a0 = frame.syscall_arg(0) as u64;
    let a1 = frame.syscall_arg(1) as u64;
    let a2 = frame.syscall_arg(2) as u64;
    let ret = super::syscall::riscv_syscall_entry(number, a0, a1, a2);
    frame.set_syscall_return(ret as usize);
}

/// A fault (page fault 12/13/15, or an unknown exception) — from
/// a U-mode task it kills only that task; from S-mode it halts.
///
/// The U-mode rule is the x86 fault-isolation rule, one arch over:
/// print `scause`/`sepc`/`stval` and the pid, terminate the task
/// with code -1 (its mailbox dies with it, init is notified when
/// one exists), and switch to the next Ready task — which never
/// returns here. A fault from S-mode is a kernel bug: there is no
/// safe context to resume, so print and halt. `sstatus.SPP`
/// (bit 8, saved in the frame) says which privilege the trap came
/// from — the trap entry saved it before calling this handler.
fn handle_fault(frame: &RiscvTrapFrame, scause: usize, cause: usize) {
    // `sstatus.SPP` (bit 8): 0 = the trap came from U-mode.
    const SPP_BIT: usize = 1 << 8;
    if frame.sstatus & SPP_BIT == 0 {
        let pid = super::interrupts::current_task_id()
            .map(|id| id.0)
            .unwrap_or(u64::MAX);
        riscv_println!(
            "riscv: FAULT (user) pid {} scause={:#x} (cause {}) sepc={:#x} stval={:#x}; killing task",
            pid, scause, cause, frame.sepc, frame.stval
        );
        super::interrupts::exit_current_task(-1);
        // exit_current_task only returns when no task is left to
        // run (it switches away otherwise, never returning).
        RiscvCpu::halt();
    }
    riscv_println!(
        "riscv: FAULT scause={:#x} (cause {}) sepc={:#x} stval={:#x}; halting",
        scause, cause, frame.sepc, frame.stval
    );
    RiscvCpu::halt();
}

/// One timer interrupt: re-arm first, then tick the *current
/// hart's* scheduler, then switch on `Preempt`. The re-arm is
/// first so a suspended handler never leaves the next tick
/// unprogrammed (see the module docs). Every 100th tick prints
/// (1 s at 100 Hz per hart) — a tick line every 10 ms would flood
/// the serial log. The tick count is shared across harts
/// (`TOTAL_TICKS` is one atomic), so the line fires from
/// whichever hart crosses the multiple — and the line is tagged
/// with the hart that printed it, which is the per-hart proof:
/// on `-smp 4` the tick lines come from harts 0–3.
fn handle_timer() {
    RiscvTimer::arm_first();
    let outcome = {
        let mut sched = scheduler().lock();
        let outcome = sched.tick();
        TOTAL_TICKS.fetch_add(1, Ordering::Relaxed);
        outcome
    };
    let ticks = TOTAL_TICKS.load(Ordering::Relaxed);
    if ticks % 100 == 0 {
        riscv_println!("riscv: hart {} tick {}", current_hart(), ticks);
    }
    if let TickOutcome::Preempt(next) = outcome {
        switch_to_task(next);
    }
}

/// One external interrupt: claim until the PLIC says none, handle
/// each line, complete each line. UART0 drains RX (a keypress
/// echoes); a virtio-input IRQ (Desktop Phase 1) acks + drains
/// its device's events into the kernel input ring (bounded, no
/// print, no allocation — see `virtio_input::handle_input_irq`);
/// any other line is reported and completed (a line that is
/// claimed and never completed stays in-service and never fires
/// again, so completing the unexpected is load-bearing, not
/// polite).
///
/// Hart-0-only (Phase 8): the PLIC is programmed for hart 0's
/// S-mode context (context 1) and only hart 0 enables `SEIE`.
/// A secondary hart that somehow lands here returns without
/// touching the PLIC — claiming from it would read hart 0's
/// claim register, and completing there would complete an
/// interrupt this hart never owned.
fn handle_external() {
    if current_hart() != 0 {
        riscv_println!(
            "riscv: hart {} external interrupt (unexpected, PLIC is hart 0 only); ignoring",
            current_hart()
        );
        return;
    }
    let mut guard = PLIC.lock();
    let Some(plic) = guard.as_mut() else {
        return;
    };
    while let Some(irq) = plic.claim() {
        match irq {
            IRQ_UART0 => {
                let _ = console::drain_rx();
            }
            other if super::virtio_input::handle_input_irq(other) => {}
            other => {
                riscv_println!("riscv: PLIC unexpected irq {}", other);
            }
        }
        plic.complete(irq);
    }
}
