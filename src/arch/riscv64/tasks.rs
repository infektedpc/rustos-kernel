//! The riscv64 kernel tasks (Phase 2 of the RISC-V port): idle +
//! two workers on the shared [`Scheduler`].
//!
//! Three tasks per hart, all priority 5 — the Batch 8 lesson, one
//! arch over: idle at the same priority as the always-Ready
//! workers, or round-robin never visits it. Idle is the boot
//! context itself (TaskId(0), an empty `Context` whose `sp` the
//! first preemption fills in, `trap_frame` = the hart's static
//! boot frame); the workers get 16 KiB heap stacks each, with
//! their trap frame at the bottom of the same buffer (288 bytes
//! reserved, the struct is 280).
//!
//! The task stacks come from the kernel heap (`Box::leak`ed, never
//! freed — no reaper yet, like the x86 worker stack). The first
//! entry is the boot code enabling interrupts and becoming the idle
//! loop (`wfi` + an uptime print every 500 ticks); the first timer
//! tick preempts idle to a worker.
//!
//! Lock discipline mirrors x86 (`arch/x86_64/interrupts.rs`):
//! `switch_to_task` does `context_switch` first, `switch_to`
//! second, drops the scheduler lock before the register switch,
//! and returns early on a null `from`.
//!
//! Phase 8 (SMP): one scheduler per hart. The shared
//! [`Scheduler`] has a single `current` field, so one scheduler
//! cannot represent two harts running two different tasks —
//! [`HART_SCHEDULERS`] holds one `Mutex<Scheduler>` per hart, and
//! [`scheduler()`] returns the *current* hart's (from `tp`, see
//! `RiscvCpu::hart_id`). A task never migrates: hart 0's
//! scheduler holds idle + workers + all userspace, each secondary
//! hart's holds its own idle + workers. The timer handler, the
//! yield path, and the syscall paths all go through
//! [`scheduler()`], so each hart only ever locks its own
//! runqueue — the only locks shared across harts are the heap,
//! the console print lock, and the mailboxes (hart-0-only in
//! practice), each audited in its own module.

use core::sync::atomic::{AtomicU64, Ordering};

use alloc::boxed::Box;
use lazy_static::lazy_static;
use rustos_hal::Cpu;
use rustos_scheduler::{switch, Scheduler, Task, TaskId};
use spin::Mutex;

use super::frame::TRAP_FRAME_SIZE;
use super::smp::MAX_HARTS;
use super::trap::hart_trap_frame;
use super::RiscvCpu;
use crate::riscv_println;

// One scheduler per hart (Phase 8 — see the module docs). `Scheduler::new`
// is not `const`, so the array is built once, lazily, with
// `core::array::from_fn` — the first access (hart 0's `init_tasks`)
// builds all eight; a secondary hart's first access finds its own
// already built. Index 0 is the boot hart's scheduler — the one
// Phases 2–7 called `SCHEDULER` — and every userspace task lives
// there.
lazy_static! {
    pub static ref HART_SCHEDULERS: [Mutex<Scheduler>; MAX_HARTS] =
        core::array::from_fn(|_| Mutex::new(Scheduler::new()));
}

/// The current hart, clamped to the scheduler table: `tp` reads
/// the real hart id (see `RiscvCpu::hart_id`), and a hart at or
/// above `MAX_HARTS` can never reach here — `_start` parks it —
/// so the clamp is defensive, not a path any boot takes.
pub fn current_hart() -> usize {
    RiscvCpu::hart_id().min(MAX_HARTS - 1)
}

/// The current hart's scheduler — the runqueue the timer handler,
/// the yield path, and the syscall paths lock. Each hart only ever
/// locks its own (Phase 8).
pub fn scheduler() -> &'static Mutex<Scheduler> {
    &HART_SCHEDULERS[current_hart()]
}

/// One hart's scheduler, by number (the boot hart creating a
/// secondary's tasks before starting it uses this; anything
/// running on a hart uses [`scheduler()`] instead).
pub fn scheduler_for(hart: usize) -> &'static Mutex<Scheduler> {
    &HART_SCHEDULERS[hart.min(MAX_HARTS - 1)]
}

/// Timer ticks since boot (10 ms each — the same `uptime` (1000)
/// contract as x86). Mirrored into the scheduler's own tick count
/// by the timer handler, for the boot lines.
pub static TOTAL_TICKS: AtomicU64 = AtomicU64::new(0);

/// One worker stack, in bytes (16 KiB, like x86).
pub const WORKER_STACK_SIZE: usize = 16 * 1024;

/// All kernel tasks run at the same priority (see the module docs).
const KERNEL_PRIORITY: u8 = 5;

/// A worker's buffer: the trap frame at the bottom (lowest
/// address), the usable stack above it. 16-byte aligned — the
/// frame and the stack top both land 16-aligned (288 is divisible
/// by 16, so the usable stack starts aligned too).
#[repr(align(16))]
struct AlignedBuf([u8; WORKER_STACK_SIZE + TRAP_FRAME_SIZE]);

/// Create the three kernel tasks for `hart`, with interrupts off
/// (the timer IRQ takes the same scheduler lock — a tick landing
/// mid-creation would see a half-built task list). Prints the task
/// list. Returns nothing: the scheduler is the global
/// [`HART_SCHEDULERS`].
///
/// The caller holds the invariant: `init_tasks` (hart 0) runs
/// from the boot code with interrupts off; `init_secondary_tasks`
/// runs from the secondary's own entry, also with interrupts off
/// on that hart. The tasks are created in the *caller's* hart
/// scheduler when the caller is the boot hart creating hart 0's,
/// and in the secondary's own scheduler when the secondary
/// creates its own — never in another hart's scheduler while that
/// hart is running.
pub fn init_tasks() {
    init_hart_tasks(0);
}

/// Create the three kernel tasks for a secondary hart, in that
/// hart's own scheduler. Called by the secondary itself (see
/// `smp::riscv_secondary_main`), with interrupts off on that
/// hart — the boot hart never touches a secondary's scheduler
/// after starting it.
pub fn init_secondary_tasks(hart: usize) {
    init_hart_tasks(hart);
}

fn init_hart_tasks(hart: usize) {
    // Interrupts are already off on this hart (the boot code
    // disabled them first / the secondary entry disabled them);
    // this is a belt-and-braces re-assertion of the invariant,
    // not a toggle — `init_hart_tasks` must never run with a live
    // timer on this hart.
    RiscvCpu::disable_interrupts();

    let snapshot = {
        let mut scheduler = scheduler_for(hart).lock();
        // Idle: the kernel's own boot context on this hart. Its
        // Context starts empty — `switch()` fills in `sp` the
        // first time the timer preempts it, and that saved `sp` is
        // what resumes it. The entry is never called (see
        // `idle_entry`); the record exists so the scheduler can
        // switch back to it. TaskId(0) is the kernel's pid on this
        // hart; `current` is `Option<TaskId>`, so `Some(0)` is
        // unambiguous against "no task". Its trap frame is this
        // hart's static boot frame — the `sscratch` value the
        // hart's entry code installed. Task ids are per-scheduler
        // in Phase 8 (see the module docs): hart 1's idle is
        // TaskId(0) in hart 1's scheduler, the same number as hart
        // 0's — the schedulers never compare ids across harts.
        let mut idle = Task::new(TaskId(0), "idle", KERNEL_PRIORITY, 0, 0, 0, idle_entry);
        idle.context.trap_frame = hart_trap_frame(hart) as usize as u64;
        scheduler.add_existing(idle);

        // Two workers, each with its own heap buffer.
        create_worker(&mut scheduler, TaskId(1), "worker-a", worker_a_entry);
        create_worker(&mut scheduler, TaskId(2), "worker-b", worker_b_entry);

        // The kernel itself is the current task from here on.
        scheduler.switch_to(TaskId(0));
        scheduler
            .tasks()
            .iter()
            .map(|t| (t.id, t.name, t.state, t.stack_bottom(), t.stack_top))
            .collect::<alloc::vec::Vec<_>>()
    };

    // Prints happen with interrupts still off on this hart: the
    // first switch must not preempt idle before the task list has
    // landed in the log.
    riscv_println!("tasks: hart {} {} created", hart, snapshot.len());
    for (id, name, state, bottom, top) in snapshot {
        if id.0 == 0 {
            riscv_println!(
                "task: hart {} pid {} name={} state={:?} stack boot (untracked)",
                hart, id.0, name, state
            );
        } else {
            riscv_println!(
                "task: hart {} pid {} name={} state={:?} stack {:#x}-{:#x}",
                hart, id.0, name, state, bottom, top
            );
        }
    }
}

/// Create one worker task: leak a heap buffer, put its trap frame
/// at the bottom, prepare the usable stack above it so the first
/// `switch()` to it `ret`s into `entry`, and add it to the
/// scheduler. The frame pointer goes into the task's `Context`
/// (`switch()` loads `sscratch` from it).
fn create_worker(
    scheduler: &mut Scheduler,
    id: TaskId,
    name: &'static str,
    entry: fn(),
) {
    let buf = Box::leak(Box::new(AlignedBuf([0u8; WORKER_STACK_SIZE + TRAP_FRAME_SIZE])));
    let base = buf.0.as_mut_ptr();
    // The trap frame lives at the bottom of the buffer (the lowest
    // 288 bytes); the usable stack is the 16 KiB above it.
    let frame_ptr = base as usize;
    let stack_ptr = unsafe { base.add(TRAP_FRAME_SIZE) };
    let sp = unsafe { Task::prepare_stack(stack_ptr, WORKER_STACK_SIZE, entry) }
        .expect("worker stack too small");
    let top = frame_ptr as u64 + (WORKER_STACK_SIZE + TRAP_FRAME_SIZE) as u64;
    let mut task = Task::new(id, name, KERNEL_PRIORITY, sp, top, WORKER_STACK_SIZE, entry);
    task.context.trap_frame = frame_ptr as u64;
    scheduler.add_existing(task);
}

/// Switch the CPU to `next`. Mirrors x86 `switch_to_task`:
/// `context_switch` first (the `from`/`to` pointers),
/// `switch_to` second (the bookkeeping), drop the lock, then the
/// register switch. Returns early on a null `from` (no current
/// task to save — a null `from` would store `sp` at address 0).
/// The switch stays on this hart: `next` is a task in the
/// *current* hart's scheduler (Phase 8 — tasks never migrate).
///
/// Phase 9: the `satp` reload happens here, before the register
/// switch — the incoming task's own root for a user task, the
/// shared kernel root for a kernel task (see [`load_task_satp`]).
/// The write goes first because both kernel stacks and all kernel
/// code are mapped in either table (the kernel megapages are
/// copied into every user root, supervisor-only), so the switch
/// itself runs identically under the old or the new root.
pub fn switch_to_task(next: TaskId) {
    let (pair, satp_root) = {
        let mut scheduler = scheduler().lock();
        let Some(pair) = (unsafe { scheduler.context_switch(next) }) else {
            return;
        };
        if pair.0.is_null() {
            return;
        }
        scheduler.switch_to(next);
        // Read the incoming task's table root while the lock is
        // held: the context pointer stays valid, but the value
        // belongs with the bookkeeping above, not with the
        // register switch below.
        let satp_root = unsafe { (*pair.1).satp_root };
        (pair, satp_root)
    };
    let (from, to) = pair;
    load_task_satp(satp_root);
    unsafe {
        switch(from, to);
    }
}

/// The `satp` root for a task whose context carries `task_root`:
/// the task's own per-task root when it has one, else the shared
/// kernel root. 0 when neither is known yet (before the MMU is
/// live — and no switch runs then either).
pub fn satp_root_for(task_root: u64) -> usize {
    if task_root != 0 {
        task_root as usize
    } else {
        super::smp::satp_root()
    }
}

/// Load the `satp` for the task whose context root is
/// `task_root` (0 = a kernel task: the shared kernel root).
/// No-op before the MMU is live (no root known yet). Each hart
/// writes ITS OWN `satp` CSR (Phase 8): the value is resolved
/// from the task being switched to on this hart, so one hart's
/// table can never leak into another's — a secondary hart's
/// kernel tasks all resolve to the shared kernel root, and a
/// secondary never switches to a user task at all.
pub fn load_task_satp(task_root: u64) {
    let root = satp_root_for(task_root);
    if root != 0 {
        super::mmu::load_satp(root);
    }
}

/// The idle task's entry: never called (see `init_tasks` — the
/// boot context resumes through its saved `sp`, not through this
/// function). It exists so `Task::new` has an entry to record.
fn idle_entry() {
    loop {
        unsafe {
            core::arch::asm!("wfi");
        }
    }
}

/// The boot code's loop after interrupts are on: wait for the next
/// interrupt, and print uptime every 500 ticks (5 s at 100 Hz).
/// The first timer tick preempts this loop to a worker; the
/// scheduler brings it back when the workers' quanta run out.
pub fn idle_loop() -> ! {
    idle_loop_for(current_hart());
}

/// A secondary hart's idle loop (Phase 8): the same wait +
/// uptime print, without the GPU stats — the display is hart 0's
/// console mirror, and the secondary's uptime line still reaches
/// it through the serial print. The uptime line is tagged with
/// the hart, so on `-smp 4` the uptime lines come from all four
/// harts.
pub fn secondary_idle_loop(hart: usize) -> ! {
    let mut last_printed = 0u64;
    loop {
        unsafe {
            core::arch::asm!("wfi");
        }
        let ticks = TOTAL_TICKS.load(Ordering::Relaxed);
        if ticks >= last_printed + 500 {
            last_printed = ticks;
            riscv_println!(
                "riscv: hart {} uptime {} ticks ({} ms)",
                hart,
                ticks,
                ticks * 10
            );
        }
    }
}

fn idle_loop_for(hart: usize) -> ! {
    let mut last_printed = 0u64;
    loop {
        unsafe {
            core::arch::asm!("wfi");
        }
        let ticks = TOTAL_TICKS.load(Ordering::Relaxed);
        if ticks >= last_printed + 500 {
            last_printed = ticks;
            riscv_println!(
                "riscv: hart {} uptime {} ticks ({} ms)",
                hart,
                ticks,
                ticks * 10
            );
            // Framebuffer proof (Phase 6): the display's glyph
            // count, lit pixels, and checksum alongside the
            // uptime — a changing, non-zero checksum proves the
            // console is really rendering, not just allocated.
            // Absent when the GPU never came up (serial-only
            // boot) or when the mirror lock is busy that tick.
            if let Some(s) = super::gpu::stats() {
                riscv_println!(
                    "gpu: {}x{} {} cols x {} rows, glyphs {}, lit {}, checksum {:#x}",
                    s.width, s.height, s.cols, s.rows, s.glyphs_drawn, s.lit_pixels, s.checksum
                );
            }
        }
    }
}

/// Worker A: loop, printing every 2000 iterations so the
/// tick-driven switching is visible on the serial log. The line is
/// tagged with the hart it ran on (Phase 8): on `-smp 4` the A/B
/// lines come from every hart with workers, which is the visible
/// proof that work is scheduled across harts, not just on hart 0.
fn worker_a_entry() {
    let mut i = 0u64;
    loop {
        i += 1;
        if i % 2000 == 0 {
            riscv_println!(
                "sched: hart {} worker A iter {} (ticks {})",
                RiscvCpu::hart_id(),
                i,
                TOTAL_TICKS.load(Ordering::Relaxed)
            );
        }
    }
}

/// Worker B: as A, so the two lines alternate on the log.
fn worker_b_entry() {
    let mut i = 0u64;
    loop {
        i += 1;
        if i % 2000 == 0 {
            riscv_println!(
                "sched: hart {} worker B iter {} (ticks {})",
                RiscvCpu::hart_id(),
                i,
                TOTAL_TICKS.load(Ordering::Relaxed)
            );
        }
    }
}
