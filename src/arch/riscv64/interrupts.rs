//! The riscv64 task state (Phase 3 of the RISC-V port): the
//! `crate::interrupts::…` surface the shared modules call into,
//! mirroring `arch::x86_64::interrupts` — but the riscv half is
//! small, because the hardware side (the IDT, the GDT/TSS, the
//! `syscall` MSRs, the PIC/APIC, the PS/2 ring) does not exist
//! here. What lives here:
//!
//! * the task-state queries the dispatcher needs (`timer_ticks`,
//!   `current_task_id`, `current_task_is_user`, the fd helpers),
//! * the scheduler operations the dispatcher and the trap handler
//!   need (`scheduler_yield`, `scheduler_block_ipc`, `ipc_wake`,
//!   `exit_current_task`),
//! * the init registration (`set_init_pid` / `notify_init_of_exit`,
//!   a no-op until a Phase 4 init registers),
//! * [`IrqGuard`] (the `spin_lock_irqsave` pattern, one register
//!   over: `sstatus.SIE` instead of x86 `IF`),
//! * [`add_user_task`] — the user-task creator, which builds the
//!   `sret` entry frame (the riscv analogue of the x86
//!   `prepare_ring3_stack` + `Ring3Frame`).
//!
//! Lock discipline mirrors x86: `context_switch` first,
//! `switch_to` second, drop the scheduler lock before the
//! register switch, and return early on a null `from` (see
//! `tasks::switch_to_task`). The syscall gate runs with
//! interrupts off (a trap clears `sstatus.SIE`), so the
//! pick-then-switch window in `scheduler_yield` cannot interleave
//! with a timer tick — the same guarantee the x86 interrupt gate
//! gives its yield path.
//!
//! Phase 8 (SMP): every scheduler access here goes through
//! `tasks::scheduler()` — the *current* hart's runqueue. All of
//! these paths run on hart 0 in practice (every userspace task
//! lives in hart 0's scheduler), but the accessor keeps them
//! correct on any hart — a fault-kill or yield on a secondary
//! hart touches that hart's scheduler, never hart 0's.

use alloc::boxed::Box;
use alloc::string::String;
use core::sync::atomic::{AtomicU32, Ordering};

use rustos_hal::Cpu;
use rustos_scheduler::{
    context::prepare_initial_stack_riscv_raw, enter, switch, Context, Task, TaskId, TaskState,
};

use super::frame::{RiscvTrapFrame, TRAP_FRAME_SIZE, USER_ENTRY_SSTATUS};
use super::tasks::{scheduler, TOTAL_TICKS};
use super::RiscvCpu;
use crate::riscv_println;

// The user-entry stub (see `src/riscv_entry.rs`): the first
// `switch()` to a user task `ret`s here, and the stub `sret`s
// into U-mode from the task's trap frame. Declared here, defined
// in the binary crate — the same pattern as `riscv_trap_entry`
// in `trap.rs` (the linker resolves it at the final link).
unsafe extern "C" {
    fn riscv_user_entry();
}

/// One user task's kernel stack, in bytes (16 KiB, like x86 and
/// like the kernel workers — the trap handler, the syscall
/// dispatcher, and a nested switch all run on it).
pub const USER_KERNEL_STACK_SIZE: usize = 16 * 1024;

/// Priority of userspace tasks (same as the kernel workers — the
/// Batch 8 lesson, one arch over: a user task at a lower priority
/// than the always-Ready workers would never run).
pub const USER_PRIORITY: u8 = 5;

/// Timer ticks since boot (10 ms each — the same `uptime` (1000)
/// contract as x86).
pub fn timer_ticks() -> u64 {
    TOTAL_TICKS.load(Ordering::Relaxed)
}

/// The currently-running task, if any (`None` before `init_tasks`).
pub fn current_task_id() -> Option<TaskId> {
    scheduler().lock().current_id()
}

/// True when the currently-running task is a U-mode (userspace)
/// task. The syscall dispatcher uses this to decide whether a
/// syscall buffer must be validated against the mapped user
/// regions (see `crate::syscall`): a userspace program that passes
/// a bad address gets `-EFAULT`, not a kernel fault. False before
/// `init_tasks` and for every kernel task.
pub fn current_task_is_user() -> bool {
    let sched = scheduler().lock();
    sched
        .current_id()
        .and_then(|id| sched.task(id))
        .map(|t| t.is_user)
        .unwrap_or(false)
}

/// Open-file table of the currently-running task (Batch 14's
/// shape, one arch over — no fs on riscv yet, so the table stays
/// empty, but the helpers exist so the shared dispatcher compiles
/// and the fd calls answer `-EBADF` instead of faulting). Each
/// helper locks the scheduler briefly and drops it before
/// returning. `None` / `false` when no task is running yet.
pub fn current_task_alloc_fd(entry: rustos_scheduler::OpenFile) -> Option<u64> {
    let mut sched = scheduler().lock();
    let id = sched.current_id()?;
    sched.task_mut(id)?.alloc_fd(entry)
}

/// The open-file entry for `fd` in the current task's table.
pub fn current_task_fd(fd: u64) -> Option<rustos_scheduler::OpenFile> {
    let sched = scheduler().lock();
    let id = sched.current_id()?;
    sched.task(id)?.fd_entry(fd)
}

/// Replace the entry for an open `fd` in the current task's table.
pub fn current_task_set_fd(fd: u64, entry: rustos_scheduler::OpenFile) -> bool {
    let mut sched = scheduler().lock();
    let Some(id) = sched.current_id() else {
        return false;
    };
    sched.task_mut(id).map(|t| t.set_fd(fd, entry)).unwrap_or(false)
}

/// Close `fd` in the current task's table, freeing its slot.
pub fn current_task_close_fd(fd: u64) -> bool {
    let mut sched = scheduler().lock();
    let Some(id) = sched.current_id() else {
        return false;
    };
    sched.task_mut(id).map(|t| t.close_fd(fd)).unwrap_or(false)
}

/// Voluntary yield (syscall `SYS_YIELD`): switch to the next Ready
/// task now, from syscall context. The syscall gate runs with
/// interrupts off (a trap clears `sstatus.SIE`), so the pick and
/// the switch cannot interleave with a timer tick. When nothing
/// else is Ready the caller stays on the current task with a fresh
/// quantum; with no tasks at all it is a no-op.
pub fn scheduler_yield() {
    let next = {
        let mut scheduler = scheduler().lock();
        let Some(current) = scheduler.current_id() else {
            return;
        };
        match scheduler.pick_next() {
            Some(next) => next,
            None => {
                if let Some(t) = scheduler.task_mut(current) {
                    t.reset_quantum();
                }
                return;
            }
        }
    };
    super::tasks::switch_to_task(next);
}

/// Park the current task on IPC (`msg_recv` on an empty mailbox)
/// and switch away. Mirrors the x86 `scheduler_block_ipc`:
/// `context_switch` first, `switch_to` second, flip the outgoing
/// task to `Blocked` after the bookkeeping, drop the lock, then
/// the register switch. Returns early (no block) when there is no
/// current task or nothing else Ready — blocking the sole task
/// would deadlock.
///
/// Phase 9: the `satp` reload for the incoming task happens
/// between the lock drop and the register switch, the same as in
/// `tasks::switch_to_task` (the incoming task's own root, or the
/// shared kernel root for a kernel task).
pub fn scheduler_block_ipc() {
    let (pair, satp_root) = {
        let mut scheduler = scheduler().lock();
        let Some(current) = scheduler.current_id() else {
            return;
        };
        let Some(next) = scheduler.pick_next() else {
            return;
        };
        let Some(pair) = (unsafe { scheduler.context_switch(next) }) else {
            return;
        };
        if pair.0.is_null() {
            return;
        }
        scheduler.switch_to(next);
        // Flip the outgoing task to Blocked AFTER the pointers are
        // taken and the switch bookkeeping is done.
        scheduler.block(current, crate::ipc::BLOCKED_ON_IPC);
        let satp_root = unsafe { (*pair.1).satp_root };
        (pair, satp_root)
    };
    let (from, to) = pair;
    super::tasks::load_task_satp(satp_root);
    unsafe {
        switch(from, to);
    }
}

/// Wake a task blocked on IPC (`blocked_on` ==
/// [`crate::ipc::BLOCKED_ON_IPC`]): `Blocked` -> `Ready`. Called
/// after a successful `msg_send` to that pid
/// ([`crate::ipc::send`]). Only wakes IPC-blocked tasks. Returns
/// true when a task was woken.
pub fn ipc_wake(pid: u32) -> bool {
    let id = TaskId(pid as u64);
    let mut scheduler = scheduler().lock();
    let Some(t) = scheduler.task(id) else {
        return false;
    };
    if t.state != TaskState::Blocked || t.blocked_on != Some(crate::ipc::BLOCKED_ON_IPC) {
        return false;
    }
    scheduler.unblock(id)
}

/// Terminate the current task with `code` and switch to the next
/// Ready task. Never returns to the caller: the exiting task is
/// `Terminated` and its stack is abandoned — the switch uses
/// [`enter`] (load the next task's context, no save) instead of
/// [`switch`], because there is no context worth saving. The
/// exiting task's stack memory is not freed (no reaper yet); it
/// stays allocated until reboot.
///
/// Returns only when there is no Ready task to switch to (or no
/// task is current) — the caller must then halt, because the
/// current task is already dead. The fault-kill path funnels
/// through here too, so a faulted task's mailbox dies the same
/// way as an exited one's.
///
/// Phase 9: the `satp` reload for the incoming task happens
/// between the lock drop and the `enter()` — the exiting task's
/// table is abandoned with it, and the next task runs under its
/// own root (or the shared kernel root, for a kernel task).
pub fn exit_current_task(code: i32) {
    let (to, current, satp_root) = {
        let mut scheduler = scheduler().lock();
        let Some(current) = scheduler.current_id() else {
            return;
        };
        if !scheduler.exit(current, code) {
            return;
        }
        // The task's mailbox dies with it (Batch 12): any messages
        // still queued are dropped, and later sends to this pid
        // report -ESRCH.
        crate::ipc::drop(current.0 as u32);
        // The task's surfaces die with it (Desktop Phase 2): a
        // compositor that was killed mid-frame leaves no stale
        // surfaces behind, and a dead compositor's registration
        // clears so init can restart it and the new pid can take
        // over the display. Both run under the scheduler lock
        // (the same pattern as the mailbox drop above): the
        // surface lock is never nested under the scheduler lock
        // anywhere else, so there is no inversion, and the exit
        // path is the single funnel for exit + fault-kill.
        crate::surfaces::drop_owner_surfaces(current.0 as u32);
        super::gpu::release_if_compositor(current.0 as u32);
        let Some(next) = scheduler.pick_next() else {
            return;
        };
        let Some(task) = scheduler.task(next) else {
            return;
        };
        // Take the target's context pointer before switch_to(): the
        // bookkeeping does not reallocate the task list, so it stays
        // valid, and the lock is dropped before enter() below.
        let to = &task.context as *const Context;
        let satp_root = task.context.satp_root;
        scheduler.switch_to(next);
        (to, current, satp_root)
    };
    notify_init_of_exit(current.0 as u32, code);
    super::tasks::load_task_satp(satp_root);
    unsafe {
        enter(to);
    }
}

/// Init's pid, once the kernel has loaded it (Phase 4). 0 means
/// "no init yet" — Phase 3 loads hello directly, with no init to
/// report to. Init is pid 2 on a real boot, when it exists.
static INIT_PID: AtomicU32 = AtomicU32::new(0);

/// Register init's pid (called once by the boot code, right after
/// loading init). Phase 3 never calls it — it exists so Phase 4
/// does not have to invent the machinery.
pub fn set_init_pid(pid: u32) {
    INIT_PID.store(pid, Ordering::SeqCst);
}

/// The registered init pid, or 0 when no init is registered.
pub fn init_pid() -> u32 {
    INIT_PID.load(Ordering::SeqCst)
}

/// The exit-notification message for a task that terminated with
/// `code`: `exit <pid> <code>` — the exact format init's
/// `parse_exit_notification` accepts. Pure, so host tests pin the
/// format without touching the statics.
pub fn exit_notification_message(pid: u32, code: i32) -> String {
    alloc::format!("exit {} {}", pid, code)
}

/// Tell init that a user task exited or was killed (Batch 13):
/// send `exit <pid> <code>` to init's mailbox. Skipped when no
/// init is registered, and when the exiting task IS init.
/// Send errors are ignored: init's mailbox may already be gone.
/// Locking: the send takes MAILBOXES, then the scheduler for the
/// wake — so this must never run under the scheduler lock. The
/// only caller, [`exit_current_task`], calls it after dropping
/// that lock and before `enter(to)`.
pub fn notify_init_of_exit(pid: u32, code: i32) {
    let init = INIT_PID.load(Ordering::SeqCst);
    if init == 0 || init == pid {
        return;
    }
    let msg = exit_notification_message(pid, code);
    let _ = crate::ipc::send(init, msg.as_bytes());
}

/// Guard that disables interrupts for a critical section and
/// restores the previous SIE state on drop — the `spin_lock_irqsave`
/// pattern, one register over. Interrupts are only re-enabled if
/// they were enabled when the guard was created, so nested guards
/// and use from trap context (where SIE is already off) are both
/// safe: the inner drop restores SIE to off, the outer drop
/// restores it to on.
///
/// Why this exists (Batch 8 wedge, one arch over): a `spin::Mutex`
/// taken by preemptible S-mode code and by non-preemptible code is
/// a deadlock. The console's print lock (`console::print`) is
/// taken under this same discipline — interrupts disabled while
/// held, so a timer handler can never want it while preemptible
/// code holds it — and the scheduler lock is the same hazard:
/// the timer handler takes it, so any preemptible path that takes
/// it must hold an `IrqGuard` first (or run with interrupts
/// already off, as the boot and trap paths do).
pub struct IrqGuard {
    was_enabled: bool,
}

impl IrqGuard {
    /// Disable interrupts, remembering whether they were on.
    pub fn hold() -> Self {
        let was_enabled = RiscvCpu::interrupts_enabled();
        RiscvCpu::disable_interrupts();
        Self { was_enabled }
    }
}

impl Drop for IrqGuard {
    fn drop(&mut self) {
        if self.was_enabled {
            RiscvCpu::enable_interrupts();
        }
    }
}

/// A user task's buffer: the trap frame at the bottom (lowest
/// address), the usable kernel stack above it. 16-byte aligned —
/// the frame and the stack top both land 16-aligned (288 is
/// divisible by 16, so the usable stack starts aligned too). The
/// same shape as the kernel workers' buffers in `tasks.rs`.
#[repr(align(16))]
struct AlignedBuf([u8; USER_KERNEL_STACK_SIZE + TRAP_FRAME_SIZE]);

/// Create a U-mode task for a loaded program and register it with
/// the scheduler. `loaded` is the loader's result (entry, initial
/// user `sp`, heap, per-task page-table root, mapped regions).
/// Returns the new task's pid.
///
/// The first `switch()` to this task `ret`s into
/// `riscv_user_entry` (the stub's address is the task's `ra`, in
/// both the `Context` and the prepared kernel stack), and the stub
/// `sret`s into U-mode from the trap frame — which is pre-filled
/// here: `sepc` = entry, `regs[2]` (sp) = `user_rsp`, `sstatus` =
/// [`USER_ENTRY_SSTATUS`] (SPP=U, SPIE=1, SUM=1), `kernel_sp` =
/// the kernel stack top (the trap entry switches `sp` to it on a
/// U-mode trap, so the handler never runs on a user stack).
/// `gp`/`tp` stay 0: the programs use no gp-relative addressing
/// (verified on the hello ELF — no `R_RISCV_GPREL` relocations,
/// no `gp` use in the disassembly) and no thread pointer.
///
/// Phase 9: the task's `Context.satp_root` is the loader's
/// per-task root, so the first switch to it (and every later one)
/// loads that table — the task runs under its own mappings, and
/// no other task's pages are reachable from it. The mapped
/// regions are registered under the new pid, so the dispatcher's
/// buffer checks are scoped to this task (see `userspace`).
///
/// The task's mailbox is created here, so a send to its pid works
/// from the moment the task exists.
///
/// # Safety (callers)
///
/// Callers must run with interrupts off (the boot load and the
/// syscall gate both do): the pid is computed from the scheduler's
/// task list, and a timer tick between that read and the
/// `add_existing` below could hand out the same pid twice.
pub fn add_user_task(
    name: &'static str,
    priority: u8,
    loaded: &super::userspace::LoadedUserProgram,
) -> TaskId {
    let entry = loaded.entry;
    let user_rsp = loaded.user_rsp;
    let stub = riscv_user_entry as *const () as u64;
    let buf = Box::leak(Box::new(AlignedBuf([0u8; USER_KERNEL_STACK_SIZE + TRAP_FRAME_SIZE])));
    let base = buf.0.as_mut_ptr();
    let frame_ptr = base as usize;
    let stack_ptr = unsafe { base.add(TRAP_FRAME_SIZE) };
    let sp = unsafe { prepare_initial_stack_riscv_raw(stack_ptr, USER_KERNEL_STACK_SIZE, stub) }
        .expect("user kernel stack too small");
    let top = frame_ptr as u64 + (USER_KERNEL_STACK_SIZE + TRAP_FRAME_SIZE) as u64;
    let id = {
        let scheduler = scheduler().lock();
        TaskId(
            scheduler
                .tasks()
                .iter()
                .map(|t| t.id.0)
                .max()
                .unwrap_or(0)
                + 1,
        )
    };
    let mut task = Task::new_for_user(id, name, priority, sp, top, USER_KERNEL_STACK_SIZE, stub);
    task.context.trap_frame = frame_ptr as u64;
    // Phase 9: this task's own page-table root (0 would mean the
    // shared kernel root — only kernel tasks get that).
    task.context.satp_root = loaded.satp_root as u64;
    // Pre-fill the trap frame for the first `sret` (see the doc
    // comment above). The frame starts zeroed (the buffer is
    // zero-filled), so `gp`/`tp`/the rest stay 0.
    let frame = unsafe { &mut *(frame_ptr as *mut RiscvTrapFrame) };
    frame.sepc = entry as usize;
    frame.regs[2] = user_rsp as usize;
    frame.sstatus = USER_ENTRY_SSTATUS;
    frame.kernel_sp = top as usize;
    scheduler().lock().add_existing(task);
    super::userspace::register_user_regions(id.0, &loaded.regions);
    crate::ipc::create(id.0 as u32);
    riscv_println!(
        "task: pid {} name={} state=Ready stack {:#x}-{:#x} (user, entry {:#x}, satp root {:#x})",
        id.0,
        name,
        top - USER_KERNEL_STACK_SIZE as u64,
        top,
        entry,
        loaded.satp_root
    );
    id
}

/// True when any non-terminated userspace task exists.
pub fn has_live_user_task() -> bool {
    scheduler().lock().has_live_user_task()
}
