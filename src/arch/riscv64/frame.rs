//! The riscv64 trap frame + the pure trap dispatcher (Phase 2 of
//! the RISC-V port).
//!
//! The frame is the register save layout the trap entry writes into
//! the `sscratch` frame: all 32 general registers, `sepc`,
//! `sstatus`, `stval`. `#[repr(C)]` so the entry asm's offsets
//! match the struct — the asm saves `regs[i]` at `i*8`, `sepc` at
//! 256, `sstatus` at 264, `stval` at 272 — and the tests below pin
//! those offsets with `offset_of!`, so a field reorder that forgets
//! the asm fails a host test instead of saving registers into the
//! wrong slots.
//!
//! The dispatcher ([`dispatch_trap`]) is pure over the HAL
//! [`TrapFrame`] trait: it reads `scause`, classifies the trap, and
//! (for an `ecall`) advances `sepc` by 4 — no CSR access, no asm —
//! so host tests drive the real frame through it, the way Batch 12
//! tested the x86 stub. The hardware half (reading `scause`, the
//! fault print, the halt, the scheduler call) lives in `trap.rs`,
//! which only compiles for riscv64.

use rustos_hal::TrapFrame;

/// The riscv trap frame: the register save layout the trap entry
/// writes into `sscratch`'s frame.
///
/// Layout: all 32 general registers (`x0`–`x31`, with `x0` always
/// zero), `sepc` (the faulting/interrupted PC), `sstatus`, `stval`
/// (the faulting address on a page fault), and `kernel_sp` (the
/// task's kernel-stack top, read by the trap entry for a U-mode
/// trap — Phase 3). The [`TrapFrame`] trait reads the *roles* out
/// of it: `a0`–`a7` are `x10`–`x17`, so the syscall number is
/// `regs[17]` (`a7`), the arguments are `regs[10..16]` (`a0`–`a5`),
/// and the return value goes back into `regs[10]` (`a0`).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct RiscvTrapFrame {
    /// General registers `x0`–`x31`.
    pub regs: [usize; 32],
    /// Saved exception PC (`sepc`).
    pub sepc: usize,
    /// Saved supervisor status (`sstatus`).
    pub sstatus: usize,
    /// Trap value (`stval`): faulting address on a page fault.
    pub stval: usize,
    /// The task's kernel-stack top (offset 280). The trap entry
    /// switches `sp` to this when the trap came from U-mode
    /// (`sstatus.SPP` == 0): the Rust handler must never run on a
    /// user-controlled stack. Written by the kernel when the task
    /// is created, never by the entry asm (it only reads it);
    /// unused (0) for kernel tasks, which already run on their
    /// kernel stack. The struct is 288 bytes now, so this slot is
    /// the former alignment slack — `TRAP_FRAME_SIZE` is unchanged.
    pub kernel_sp: usize,
}

/// The `sstatus` value a user task is first entered with (Phase 3):
/// `SPIE` (bit 5 — interrupts enabled again on `sret`) and `SUM`
/// (bit 18 — the kernel may dereference validated user buffers,
/// the Phase 3 simplification over copyin/copyout page-table
/// walks). `SPP` is 0 (U-mode) and `SIE` is 0 (the `sret` takes
/// `SIE` from `SPIE`). The trap entry restores this value from the
/// frame on every return to the task, so a user task always runs
/// with `SUM` set — and the kernel side of every trap therefore
/// runs with `SUM` set too (a trap never changes `SUM`).
pub const USER_ENTRY_SSTATUS: usize = (1 << 5) | (1 << 18);

/// The trap frame's size in bytes: 36 `usize` slots (288 bytes),
/// so a frame buffer is 16-byte aligned (the kernel reserves this
/// much at the bottom of each task's stack).
pub const TRAP_FRAME_SIZE: usize = 288;

impl RiscvTrapFrame {
    /// A zeroed frame. `x0` stays zero by construction (the trap
    /// entry never writes it — the hardware hardwires it).
    pub const fn new() -> Self {
        Self {
            regs: [0; 32],
            sepc: 0,
            sstatus: 0,
            stval: 0,
            kernel_sp: 0,
        }
    }
}

impl Default for RiscvTrapFrame {
    fn default() -> Self {
        Self::new()
    }
}

impl TrapFrame for RiscvTrapFrame {
    fn pc(&self) -> usize {
        self.sepc
    }

    fn set_pc(&mut self, pc: usize) {
        self.sepc = pc;
    }

    fn syscall_number(&self) -> usize {
        self.regs[17] // a7
    }

    fn syscall_arg(&self, i: usize) -> usize {
        self.regs.get(10 + i).copied().unwrap_or(0) // a0–a5
    }

    fn set_syscall_return(&mut self, value: usize) {
        self.regs[10] = value; // a0
    }

    fn fault_address(&self) -> usize {
        self.stval
    }
}

/// What the dispatcher decided the trap is. The handler in
/// `trap.rs` acts on it (tick the scheduler, claim the PLIC, halt
/// with a fault line); the dispatcher itself only classifies and
/// fixes up the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrapOutcome {
    /// Supervisor timer interrupt (cause 5): the scheduler tick.
    Timer,
    /// Supervisor external interrupt (cause 11): the PLIC.
    External,
    /// Environment call from U/S-mode (cause 8/9). `sepc` is
    /// already advanced by 4 (see [`dispatch_trap`]).
    Ecall,
    /// A page fault (cause 12/13/15): `sepc` + `stval` in the
    /// frame say where. `cause` is the raw `scause` (interrupt
    /// bit clear).
    Fault { cause: usize },
    /// An interrupt the kernel does not handle. `cause` is the
    /// raw `scause` (interrupt bit set).
    UnknownInterrupt { cause: usize },
    /// An exception the kernel does not handle. `cause` is the
    /// raw `scause` (interrupt bit clear).
    UnknownException { cause: usize },
}

/// Classify one trap and fix up the frame, purely.
///
/// `scause` bit 63 set = interrupt, clear = exception (report §3).
/// The `ecall` arm advances `sepc` by 4: `sepc` points *at* the
/// `ecall` instruction, so returning without advancing would
/// re-execute the syscall forever (the riscv version of the x86
/// `sysretq` foot-gun). Phase 2's handler reports a stray `ecall`
/// and halts — no userspace exists yet, so one is a bug worth
/// surfacing — but the advance is already correct here, and
/// Phase 3's real syscall path reuses it.
pub fn dispatch_trap<F: TrapFrame>(frame: &mut F, scause: usize) -> TrapOutcome {
    const INTERRUPT_BIT: usize = 1usize << 63;
    if scause & INTERRUPT_BIT != 0 {
        match scause & !INTERRUPT_BIT {
            5 => TrapOutcome::Timer,
            11 => TrapOutcome::External,
            _ => TrapOutcome::UnknownInterrupt { cause: scause },
        }
    } else {
        match scause {
            8 | 9 => {
                frame.set_pc(frame.pc() + 4);
                TrapOutcome::Ecall
            }
            12 | 13 | 15 => TrapOutcome::Fault { cause: scause },
            _ => TrapOutcome::UnknownException { cause: scause },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_layout_matches_the_entry_asm_offsets() {
        // The trap entry asm saves regs[i] at i*8, sepc at 256,
        // sstatus at 264, stval at 272, and reads the kernel stack
        // top at 280 for a U-mode trap. A field reorder that
        // forgets the asm fails here, on the host, instead of
        // saving registers into the wrong slots on the box.
        assert_eq!(core::mem::size_of::<RiscvTrapFrame>(), 288);
        assert_eq!(core::mem::offset_of!(RiscvTrapFrame, regs), 0);
        assert_eq!(core::mem::offset_of!(RiscvTrapFrame, sepc), 256);
        assert_eq!(core::mem::offset_of!(RiscvTrapFrame, sstatus), 264);
        assert_eq!(core::mem::offset_of!(RiscvTrapFrame, stval), 272);
        assert_eq!(core::mem::offset_of!(RiscvTrapFrame, kernel_sp), 280);
        assert_eq!(TRAP_FRAME_SIZE, 288);
    }

    #[test]
    fn real_frame_register_roles() {
        // hello issues write(1, ...) on riscv: a7 = 1, a0 = 1,
        // a1 = buf, a2 = len; sepc points AT the ecall.
        let mut frame = RiscvTrapFrame::new();
        frame.regs[17] = 1; // a7 = write
        frame.regs[10] = 1; // a0 = fd
        frame.regs[11] = 0x400200; // a1 = buf
        frame.regs[12] = 13; // a2 = len
        frame.sepc = 0x400100;
        assert_eq!(frame.syscall_number(), 1);
        assert_eq!(frame.syscall_arg(0), 1);
        assert_eq!(frame.syscall_arg(1), 0x400200);
        assert_eq!(frame.syscall_arg(2), 13);
        assert_eq!(frame.pc(), 0x400100);
        // The ecall rule, through the real frame: sepc advances by
        // 4, or the program re-executes the syscall forever.
        frame.set_pc(frame.pc() + 4);
        assert_eq!(frame.pc(), 0x400104);
        // The return value goes back in a0.
        frame.set_syscall_return(13);
        assert_eq!(frame.regs[10], 13);
        // A page fault reports its address through stval.
        frame.stval = 0xdead000;
        assert_eq!(frame.fault_address(), 0xdead000);
    }

    #[test]
    fn user_entry_frame_values() {
        // What the kernel writes into a user task's frame before
        // its first `sret` (see `interrupts::add_user_task`): the
        // entry point in sepc, the user stack in regs[2] (sp), the
        // user sstatus (SPIE + SUM, SPP = U), and the kernel stack
        // top the trap entry switches to on a U-mode trap. The
        // `riscv_user_entry` stub reads exactly these four slots;
        // a wrong value here is a wrong privilege mode or a
        // handler running on a user stack, so the values are
        // pinned, not just the offsets.
        assert_eq!(USER_ENTRY_SSTATUS & (1 << 8), 0, "SPP must be U");
        assert_ne!(USER_ENTRY_SSTATUS & (1 << 5), 0, "SPIE must be set");
        assert_ne!(USER_ENTRY_SSTATUS & (1 << 18), 0, "SUM must be set");
        let mut frame = RiscvTrapFrame::new();
        frame.sepc = 0x8300_0000;
        frame.regs[2] = 0x833f_fff0; // user sp
        frame.sstatus = USER_ENTRY_SSTATUS;
        frame.kernel_sp = 0x8021_0000;
        assert_eq!(frame.pc(), 0x8300_0000);
        assert_eq!(frame.regs[2], 0x833f_fff0);
        assert_eq!(frame.kernel_sp, 0x8021_0000);
        // A fault from this frame is a U-mode fault (SPP == 0):
        // the handler kills only the task, it does not halt.
        assert_eq!(frame.sstatus & (1 << 8), 0);
    }

    #[test]
    fn dispatcher_routes_timer_and_external() {
        let mut frame = RiscvTrapFrame::new();
        assert_eq!(
            dispatch_trap(&mut frame, (1usize << 63) | 5),
            TrapOutcome::Timer
        );
        assert_eq!(
            dispatch_trap(&mut frame, (1usize << 63) | 11),
            TrapOutcome::External
        );
        assert_eq!(
            dispatch_trap(&mut frame, (1usize << 63) | 1),
            TrapOutcome::UnknownInterrupt {
                cause: (1usize << 63) | 1
            }
        );
    }

    #[test]
    fn dispatcher_advances_sepc_on_ecall() {
        let mut frame = RiscvTrapFrame::new();
        frame.sepc = 0x400100;
        frame.regs[17] = 1; // a7 = write
        assert_eq!(dispatch_trap(&mut frame, 8), TrapOutcome::Ecall);
        // sepc advanced by 4 through the real dispatcher, on the
        // real frame — the Batch 12 stub test, one arch over.
        assert_eq!(frame.sepc, 0x400104);
        // An S-mode ecall (cause 9) dispatches the same way.
        assert_eq!(dispatch_trap(&mut frame, 9), TrapOutcome::Ecall);
        assert_eq!(frame.sepc, 0x400108);
    }

    #[test]
    fn dispatcher_routes_faults_and_unknown_exceptions() {
        let mut frame = RiscvTrapFrame::new();
        frame.sepc = 0x8020_1000;
        frame.stval = 0xdead000;
        for cause in [12usize, 13, 15] {
            assert_eq!(
                dispatch_trap(&mut frame, cause),
                TrapOutcome::Fault { cause }
            );
        }
        // A fault does not move sepc (the faulting instruction is
        // the one to report, not to skip).
        assert_eq!(frame.sepc, 0x8020_1000);
        assert_eq!(frame.fault_address(), 0xdead000);
        assert_eq!(
            dispatch_trap(&mut frame, 2),
            TrapOutcome::UnknownException { cause: 2 }
        );
    }
}
