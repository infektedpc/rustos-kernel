//! SMP — multiple harts on riscv64 (Phase 8 of the RISC-V port,
//! the first after-parity item after virtio-net).
//!
//! What this phase proves: the kernel boots more than one hart
//! and schedules work across them — the first real multiprocessor
//! run of RustOS on any architecture (x86 is single-CPU too).
//!
//! ## The decision: one runqueue per hart
//!
//! The scoping report (§10, after-parity) sketches "a runqueue
//! per hart or a shared queue with locking" and leaves the choice
//! open. This phase picks **one runqueue per hart**: each hart
//! owns a [`rustos_scheduler::Scheduler`] (its own task list, its
//! own `current`, its own round-robin cursor), and a task never
//! migrates. The reason is structural, not performance: the
//! shared `Scheduler` has a *single* `current` field, so a shared
//! runqueue cannot even represent two harts running two different
//! tasks at once — making it shared would mean refactoring the
//! shared scheduler crate (which x86 also uses) into a
//! per-hart-`current` shape, a bigger and riskier change than the
//! whole SMP bring-up. Per-hart runqueues need no scheduler
//! change at all: the kernel just holds one `Scheduler` per hart
//! (see `tasks::HART_SCHEDULERS`) and the timer handler on each
//! hart locks only its own.
//!
//! The consequences, stated plainly:
//!
//! * Userspace lives on hart 0 only (init, sh, hello are created
//!   in hart 0's scheduler at boot, exactly as in Phases 3–7).
//!   Secondary harts run kernel idle + workers only.
//! * Task ids are per-scheduler in this phase: hart 1's worker-a
//!   is `TaskId(1)` in hart 1's scheduler, the same number as
//!   hart 0's worker-a in hart 0's. That is invisible to
//!   userspace (the only IPC users live on hart 0), but a global
//!   pid namespace — and with it task migration and cross-hart
//!   IPC wakeup (which needs an SBI IPI, not a shared lock) — is
//!   a later slice, not this one.
//!
//! ## Bring-up
//!
//! The boot hart (hart 0, started by OpenSBI) runs the whole
//! Phase 1–7 boot, then — after the MMU is live and init is
//! loaded, just before it enables interrupts — starts each
//! secondary hart with SBI HSM `hart_start` (EID `0x48534D`,
//! FID 0: `a0` = hart id, `a1` = start address, `a2` = opaque).
//! Every secondary enters through the *same* `_start`, at the
//! same address, and tells boot from secondary by the opaque:
//! the boot hart's `a1` is the DTB pointer (8-byte aligned, low
//! bit clear); a secondary's opaque is the DTB pointer with the
//! low bit set ([`secondary_opaque`]). No BSS flag, no
//! memory read before the BSS clear — the distinction is in
//! registers only, so it cannot misfire on un-cleared BSS.
//!
//! A secondary hart's `_start` path: set `tp` = hart id, take a
//! per-hart stack (32 KiB each, in the linker script — the boot
//! stack is shared by no one), skip the BSS clear (the boot hart
//! already did it — clearing it again would zero the live
//! globals out from under the boot hart), and call
//! [`riscv_secondary_main`]. That function installs its own
//! `stvec`/`sscratch` (its own trap frame — see `trap`), enables
//! the *shared* Sv39 identity map (the root the boot hart stored
//! in [`set_satp_root`] before starting it — a secondary starts
//! with the MMU off), arms its own timer deadline (each hart has
//! its own `stimecmp`; the timebase/`USE_SSTC` statics are
//! read-only by then), creates its own idle + workers, prints
//! its up line, enables the timer interrupt only, and idles.
//!
//! ## What is per-hart, what is shared
//!
//! Per-hart (a second hart touching another hart's copy is a
//! bug): the stack, the trap frame, `stvec`/`sscratch`/`sie`/
//! `sstatus`, the timer deadline (`stimecmp` / SBI TIME), the
//! scheduler + its tasks, the idle loop. Shared, and safe under
//! real concurrency: the heap (`LockedHeap`, a spin mutex —
//! allocation serialises, and the trap handler never allocates,
//! so a timer interrupt cannot re-enter it on the same hart),
//! the console (see `console::print`: an IRQ-safe spin lock —
//! interrupts are disabled while it is held, so a print can
//! never be preempted by a handler that wants the same lock),
//! `TOTAL_TICKS` (an atomic), the timebase statics (written once
//! by the boot hart before any secondary starts, read-only
//! after), the page tables (read-only after boot — the loader
//! maps user pages on hart 0 only, with interrupts off), the
//! GPU mirror (try-lock-and-drop, never blocks, never prints).
//! Hart-0-only, by construction: the PLIC (only hart 0 enables
//! `SEIE`, so only hart 0 ever claims — `trap::handle_external`
//! refuses to touch the PLIC from any other hart), the input
//! ring, the disk / GPU / net drivers, the IPC mailboxes, and
//! every userspace task. The audit is in the module docs of each
//! of those files; the one-sentence version is: a lock is either
//! per-hart, IRQ-safe (held with interrupts off), or only ever
//! taken on hart 0.
//!
//! ## What this phase does NOT do
//!
//! No task migration, no cross-hart wakeup (no SBI IPI yet — a
//! `msg_send` to a task on another hart cannot wake it, which is
//! why userspace stays on hart 0), no per-process `satp` (the
//! next after-parity item), no PLIC use from secondaries (their
//! `sie` has STIE only). A failed secondary start is a boot line,
//! never a halt: the kernel keeps running single-hart.

/// How many harts the kernel supports. QEMU `virt -smp 4` offers
/// 4; the cap is headroom, not a target — a DTB listing more
/// harts than this starts only the first `MAX_HARTS` and says so.
pub const MAX_HARTS: usize = 8;

/// One secondary hart's stack, in bytes (32 KiB — the secondary
/// main path is shallow: traps, timer, scheduler, idle; the deep
/// boot work — disk, GPU, net, userspace load — stays on hart 0).
/// The stacks live in the linker script, after the boot stack.
pub const SECONDARY_STACK_SIZE: usize = 32 * 1024;

/// The secondary-entry marker: the low bit of the HSM opaque.
/// The DTB pointer OpenSBI hands over is 8-byte aligned (the FDT
/// requires it), so bit 0 is free — `_start` reads it to tell a
/// secondary entry from the boot entry.
pub const SECONDARY_ENTRY_MARKER: usize = 1;

/// The HSM opaque for starting a secondary hart: the DTB pointer
/// with the secondary-entry marker set. Pure, so host tests pin
/// the encoding the `_start` branch depends on.
pub const fn secondary_opaque(dtb_ptr: usize) -> usize {
    dtb_ptr | SECONDARY_ENTRY_MARKER
}

/// True when an HSM opaque (or a boot `a1`) marks a secondary
/// entry: the low bit is set.
pub const fn opaque_is_secondary(opaque: usize) -> bool {
    opaque & SECONDARY_ENTRY_MARKER != 0
}

/// The DTB pointer carried by an HSM opaque: the marker bit
/// cleared. Pure, so the secondary's `_start` recovers the same
/// pointer OpenSBI handed the boot hart.
pub const fn opaque_dtb_ptr(opaque: usize) -> usize {
    opaque & !SECONDARY_ENTRY_MARKER
}

/// The top of a secondary hart's stack, given the top of the
/// whole secondary-stack area (the `__secondary_stacks_top`
/// linker symbol): hart `h` gets the `h`-th 32 KiB slice down
/// from the top. Hart 0's slice is unused (the boot hart runs on
/// `__stack_top`) but reserved all the same, so the arithmetic
/// never special-cases hart 0.
pub const fn secondary_stack_top(stacks_top: usize, hart: usize) -> usize {
    stacks_top - hart * SECONDARY_STACK_SIZE
}

/// The PLIC S-mode context number for a hart: context `2*hart+1`
/// (context 0 is M-mode on hart 0, context 1 is S-mode on hart 0,
/// and each hart adds two). Phase 8 does not enable external
/// interrupts on secondaries — only hart 0 claims the PLIC — but
/// the formula is pinned here, because the day a secondary does
/// claim, claiming from context 1 would read hart 0's claim
/// register, not its own.
pub const fn plic_s_context(hart: usize) -> usize {
    2 * hart + 1
}

/// The name of an HSM hart state, for the boot lines. Unknown
/// values print as `unknown(<n>)` — a future OpenSBI must not
/// turn a boot line into a panic.
pub fn hsm_state_name(state: usize) -> &'static str {
    match state {
        0 => "STARTED",
        1 => "STOPPED",
        2 => "START_PENDING",
        3 => "STOP_PENDING",
        _ => "unknown",
    }
}

/// The name of an SBI error code, for the boot lines. Only the
/// codes a `hart_start` can return are named; anything else is
/// `SBI error(<n>)`.
pub fn hsm_error_name(err: isize) -> &'static str {
    match err {
        0 => "ok",
        -1 => "FAILED",
        -2 => "NOT_SUPPORTED",
        -3 => "INVALID_PARAM",
        -4 => "DENIED",
        -5 => "INVALID_ADDRESS",
        -6 => "ALREADY_AVAILABLE",
        -7 => "ALREADY_STARTED",
        -8 => "ALREADY_STOPPED",
        _ => "SBI error",
    }
}

// The runtime half below only compiles for riscv64: it calls the
// SBI, installs `stvec`, writes `satp`, and arms the timer. The
// pure helpers above compile on the host too, and the tests at the
// bottom drive them (plus a mock-two-hart scheduler test) there —
// the same `#[path]` alias pattern as `frame.rs` / `timer.rs` /
// `plic.rs` (see `arch/mod.rs`).
#[cfg(target_arch = "riscv64")]
mod runtime {
    use core::sync::atomic::{AtomicUsize, Ordering};

    use rustos_hal::Cpu;

    use super::{hsm_error_name, hsm_state_name, secondary_opaque, MAX_HARTS};
    use crate::arch::riscv64::mmu::enable;
    use crate::arch::riscv64::sbi;
    use crate::arch::riscv64::tasks::{init_secondary_tasks, secondary_idle_loop};
    use crate::arch::riscv64::timer::RiscvTimer;
    use crate::arch::riscv64::trap::{enable_timer_interrupt, install_trap_entry, set_hart_sscratch};
    use crate::arch::riscv64::RiscvCpu;
    use crate::riscv_println;

    /// How many `hart_get_status` polls the boot hart spends on
    /// one secondary before giving up on it (the start is
    /// asynchronous — OpenSBI marks the hart STARTED when it
    /// reaches `_start`, which is microseconds away, so a million
    /// polls is far past generous; a hart that never reports
    /// STARTED gets a FAILED line and the boot continues
    /// single-hart rather than hanging on it).
    const STATUS_POLL_SPINS: usize = 1_000_000;

    /// The shared Sv39 root, stored by the boot hart after it
    /// enables the MMU and read by each secondary before it
    /// enables its own `satp`. Written once (Release) before any
    /// `hart_start`, read (Acquire) by the secondary — 0 means
    /// "not shared yet", and a secondary that sees 0 parks
    /// instead of enabling a null page table.
    static SATP_ROOT: AtomicUsize = AtomicUsize::new(0);

    /// Share the Sv39 root with the secondaries. Called once, by
    /// the boot hart, right after it enables the MMU — before any
    /// `hart_start`.
    pub fn set_satp_root(root: usize) {
        SATP_ROOT.store(root, Ordering::Release);
    }

    /// The shared Sv39 root, or 0 when the boot hart has not
    /// shared it yet.
    pub fn satp_root() -> usize {
        SATP_ROOT.load(Ordering::Acquire)
    }

    /// Start every secondary hart the DTB lists, in order
    /// `1..cpu_count`. Called by the boot hart after the MMU is
    /// live and init is loaded, just before it enables interrupts
    /// — with interrupts off, so no timer tick can interleave with
    /// the starts. Returns `(up, failed)`: harts that reported
    /// STARTED, and harts that did not. A failed start is a boot
    /// line, never a halt — the kernel keeps running on the harts
    /// that did come up (at worst, single-hart, exactly as in
    /// Phases 2–7).
    ///
    /// One hart, one `hart_start`: the start address is `_start`
    /// (the same entry the boot hart took), the opaque is the DTB
    /// pointer with the secondary marker (see [`secondary_opaque`]).
    /// After a successful start the boot hart polls
    /// `hart_get_status` until the hart reports STARTED (or the
    /// poll budget runs out — a timeout is reported as FAILED, but
    /// the hart may still come up late and print its own up line
    /// after it; the hart's own `hart N up` line is the proof, the
    /// boot hart's `started` line is the confirmation).
    pub fn start_secondary_harts(cpu_count: usize, dtb_ptr: usize) -> (usize, usize) {
        if cpu_count <= 1 {
            riscv_println!("smp: 1 hart (single-hart boot)");
            return (0, 0);
        }
        let target = cpu_count.min(MAX_HARTS);
        if cpu_count > MAX_HARTS {
            riscv_println!(
                "smp: WARNING — DTB lists {} harts, only {} supported; harts {}+ stay stopped",
                cpu_count, MAX_HARTS, MAX_HARTS
            );
        }
        riscv_println!(
            "smp: {} harts in DTB, starting {} secondaries",
            cpu_count,
            target - 1
        );
        let mut up = 0usize;
        let mut failed = 0usize;
        for hart in 1..target {
            let start_addr = _start as *const () as usize;
            let err = sbi::hart_start(hart, start_addr, secondary_opaque(dtb_ptr));
            if err != 0 {
                riscv_println!(
                    "smp: hart {} FAILED to start (hart_start: {})",
                    hart,
                    hsm_error_name(err)
                );
                failed += 1;
                continue;
            }
            // Poll for STARTED (see STATUS_POLL_SPINS).
            let mut state = sbi::HART_STATE_START_PENDING;
            let mut spins = 0usize;
            while state != sbi::HART_STATE_STARTED && spins < STATUS_POLL_SPINS {
                let (e, s) = sbi::hart_get_status(hart);
                if e != 0 {
                    state = usize::MAX;
                    break;
                }
                state = s;
                spins += 1;
            }
            if state == sbi::HART_STATE_STARTED {
                riscv_println!("smp: hart {} started", hart);
                up += 1;
            } else if state == usize::MAX {
                riscv_println!("smp: hart {} FAILED (get_status error)", hart);
                failed += 1;
            } else {
                riscv_println!(
                    "smp: hart {} FAILED to reach STARTED (state {}, {} polls)",
                    hart,
                    hsm_state_name(state),
                    spins
                );
                failed += 1;
            }
        }
        riscv_println!("smp: {} secondary harts up, {} failed", up, failed);
        (up, failed)
    }

    /// The secondary harts' Rust entry point, called by `_start`
    /// with `a0` = hart id, `a1` = DTB pointer (the marker bit
    /// already cleared by `_start`). Never returns.
    ///
    /// Bring-up order, each step localising a failure: interrupts
    /// off → hart id → `stvec` + `sscratch` (this hart's own trap
    /// frame) → the shared `satp` → the timer (this hart's own
    /// deadline) → this hart's idle + workers → the up line →
    /// timer interrupt only → idle. Nothing here re-initialises
    /// shared state: no heap init, no PLIC, no disk / GPU / net,
    /// no userspace load — the boot hart already did all of that,
    /// and doing it twice would corrupt it.
    #[no_mangle]
    pub extern "C" fn riscv_secondary_main(hart_id: usize, dtb_ptr: usize) -> ! {
        let _ = dtb_ptr; // The DTB is already parsed (boot hart);
        // the secondary needs nothing from it — the timebase and
        // the Sstc/SBI-TIME choice live in the timer statics.
        RiscvCpu::disable_interrupts();
        RiscvCpu::set_hart_id(hart_id);
        let entry = install_trap_entry();
        set_hart_sscratch(hart_id);
        let root = satp_root();
        if root == 0 {
            riscv_println!(
                "riscv: hart {} FAILED — no satp root shared yet; parking",
                hart_id
            );
            RiscvCpu::halt();
        }
        enable(root);
        RiscvTimer::arm_first();
        init_secondary_tasks(hart_id);
        riscv_println!(
            "riscv: hart {} up, stvec {:#x}, timer live",
            hart_id, entry
        );
        enable_timer_interrupt();
        secondary_idle_loop(hart_id);
    }

    // The `_start` symbol (the binary crate's assembly): the HSM
    // start address for every secondary hart. Declared here,
    // defined in the binary crate — the same pattern as
    // `riscv_trap_entry` in `trap.rs`.
    unsafe extern "C" {
        fn _start();
    }
}

#[cfg(target_arch = "riscv64")]
pub use runtime::{riscv_secondary_main, satp_root, set_satp_root, start_secondary_harts};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opaque_marks_secondary_and_recovers_the_dtb_pointer() {
        // The DTB pointer OpenSBI hands over is 8-byte aligned,
        // so the low bit is free for the marker — and `_start`
        // must recover the exact pointer from the opaque.
        let dtb = 0x87fe_0000usize;
        assert!(!opaque_is_secondary(dtb));
        let opaque = secondary_opaque(dtb);
        assert_eq!(opaque, dtb | 1);
        assert!(opaque_is_secondary(opaque));
        assert_eq!(opaque_dtb_ptr(opaque), dtb);
        // A DTB at a different alignment still round-trips.
        let dtb = 0x8000_1000usize;
        assert_eq!(opaque_dtb_ptr(secondary_opaque(dtb)), dtb);
        // The boot hart's own a1 (no marker) is not a secondary.
        assert!(!opaque_is_secondary(0x87fe_0000));
    }

    #[test]
    fn secondary_stacks_are_disjoint_slices() {
        // Hart h's stack top is the h-th 32 KiB slice down from
        // the area top: adjacent harts never share a byte, and
        // hart 0's slice (unused — the boot hart runs on
        // __stack_top) still reserves its 32 KiB.
        let top = 0x8028_0000usize;
        assert_eq!(secondary_stack_top(top, 0), top);
        assert_eq!(secondary_stack_top(top, 1), top - 32 * 1024);
        assert_eq!(secondary_stack_top(top, 2), top - 64 * 1024);
        assert_eq!(secondary_stack_top(top, 7), top - 7 * 32 * 1024);
        // Two neighbouring stacks do not overlap: hart 1's range
        // [top-64K, top-32K) ends where hart 0's [top-32K, top)
        // begins.
        let h1_top = secondary_stack_top(top, 1);
        let h0_top = secondary_stack_top(top, 0);
        assert_eq!(h1_top + SECONDARY_STACK_SIZE, h0_top);
    }

    #[test]
    fn plic_s_context_is_two_per_hart() {
        // Context 1 is S-mode on hart 0 (Phase 2's hardcoded
        // context); each hart adds two (M then S). A secondary
        // claiming from context 1 would read hart 0's claim
        // register — the formula is why the PLIC stays hart-0-only
        // in this phase.
        assert_eq!(plic_s_context(0), 1);
        assert_eq!(plic_s_context(1), 3);
        assert_eq!(plic_s_context(2), 5);
        assert_eq!(plic_s_context(3), 7);
    }

    #[test]
    fn hsm_names_cover_the_start_path() {
        assert_eq!(hsm_state_name(0), "STARTED");
        assert_eq!(hsm_state_name(1), "STOPPED");
        assert_eq!(hsm_state_name(2), "START_PENDING");
        assert_eq!(hsm_state_name(3), "STOP_PENDING");
        assert_eq!(hsm_state_name(99), "unknown");
        assert_eq!(hsm_error_name(0), "ok");
        assert_eq!(hsm_error_name(-2), "NOT_SUPPORTED");
        assert_eq!(hsm_error_name(-3), "INVALID_PARAM");
        assert_eq!(hsm_error_name(-7), "ALREADY_STARTED");
        assert_eq!(hsm_error_name(-42), "SBI error");
    }

    #[test]
    fn two_harts_run_independent_schedulers() {
        // The mock second hart: two `Scheduler`s — one per hart —
        // driven interleaved, the way two timer handlers would.
        // This pins the Phase 8 decision (one runqueue per hart):
        // each scheduler's `current`, ticks, and switches evolve
        // independently, and a preemption on hart 1 never moves
        // hart 0's current task.
        use rustos_scheduler::{Scheduler, Task, TaskId};

        fn idle_entry() {}
        fn sched_with_tasks(names: &[(&'static str, u8)]) -> (Scheduler, Vec<TaskId>) {
            let mut sched = Scheduler::new();
            let mut ids = Vec::new();
            for (name, prio) in names {
                let buf = alloc::boxed::Box::leak(alloc::boxed::Box::new([0u8; 8192]));
                let rsp = unsafe { Task::prepare_stack(buf.as_mut_ptr(), buf.len(), idle_entry) }
                    .expect("stack");
                let top = buf.as_ptr() as u64 + buf.len() as u64;
                ids.push(sched.add_task(name, *prio, rsp, top, buf.len(), idle_entry));
            }
            (sched, ids)
        }

        let (mut hart0, ids0) = sched_with_tasks(&[("idle", 5), ("worker-a", 5)]);
        let (mut hart1, ids1) = sched_with_tasks(&[("idle", 5), ("worker-a", 5)]);
        // Same TaskIds in both schedulers (per-scheduler ids, by
        // design) — but the schedulers do not see each other.
        assert_eq!(ids0, ids1);
        // Hart 0 runs its idle; hart 1 runs its idle.
        assert_eq!(hart0.run_next(), Some(ids0[0]));
        assert_eq!(hart1.run_next(), Some(ids1[0]));
        assert_eq!(hart0.current_id(), Some(ids0[0]));
        assert_eq!(hart1.current_id(), Some(ids1[0]));
        // A tick on hart 0 preempts hart 0 only: hart 1's current
        // and tick count are untouched.
        assert_eq!(
            hart0.tick(),
            rustos_scheduler::TickOutcome::Preempt(ids0[1])
        );
        hart0.switch_to(ids0[1]);
        assert_eq!(hart0.current_id(), Some(ids0[1]));
        assert_eq!(hart1.current_id(), Some(ids1[0]));
        assert_eq!(hart1.ticks(), 0);
        assert_eq!(hart0.ticks(), 1);
        // And a tick on hart 1 preempts hart 1 only.
        assert_eq!(
            hart1.tick(),
            rustos_scheduler::TickOutcome::Preempt(ids1[1])
        );
        hart1.switch_to(ids1[1]);
        assert_eq!(hart1.current_id(), Some(ids1[1]));
        assert_eq!(hart0.current_id(), Some(ids0[1]));
        assert_eq!(hart0.switches(), 2);
        assert_eq!(hart1.switches(), 2);
    }
}
