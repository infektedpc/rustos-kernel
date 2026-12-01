//! SBI (Supervisor Binary Interface) calls (Phase 1 of the RISC-V
//! port).
//!
//! SBI is the standard interface between S-mode software (the
//! kernel) and the M-mode environment (OpenSBI): conceptually the
//! same shape as a syscall interface, but kernel-to-firmware instead
//! of program-to-kernel. A call is one `ecall` from S-mode: `a7` =
//! extension ID, `a6` = function ID, `a0`–`a5` = arguments; the
//! return is an error code in `a0` and a value in `a1` (SBI 2.0).
//!
//! The kernel never hand-rolls the `ecall` sequence outside this
//! module: every firmware call goes through [`sbi_call`]. The
//! extensions used in Phase 1 are DBCN (the debug console — the
//! first serial output, before any driver exists) and SRST (system
//! reset — the riscv equivalent of ACPI poweroff, in one call).
//! Phase 2 adds TIME (`set_timer`): the timer fallback when the
//! CPU has no Sstc. Phase 8 adds HSM (`hart_start`,
//! `hart_get_status`): starting secondary harts.

/// SBI error: the operation failed (generic).
pub const ERR_FAILED: isize = -1;
/// SBI error: the extension or function is not implemented by the
/// firmware. The console uses this to fall back to UART MMIO.
pub const ERR_NOT_SUPPORTED: isize = -2;

/// Debug Console extension (DBCN), EID `0x4442434E` ("DBCN").
pub const EID_DBCN: usize = 0x4442_434E;
/// DBCN function: write one byte (`a0` = byte).
pub const FID_CONSOLE_WRITE_BYTE: usize = 0;
/// DBCN function: read one byte (returns the byte in `a1`, or -1
/// when no byte is available).
pub const FID_CONSOLE_READ_BYTE: usize = 1;
/// DBCN function: write a buffer (`a0` = byte count, `a1` =
/// physical base address of the buffer). Returns the number of
/// bytes written in `a1`.
pub const FID_CONSOLE_WRITE: usize = 2;
/// DBCN function: read into a buffer (`a0` = byte count, `a1` =
/// physical base address of the buffer).
pub const FID_CONSOLE_READ: usize = 3;

/// System Reset extension (SRST), EID `0x53525354` ("SRST").
pub const EID_SRST: usize = 0x5352_5354;
/// SRST function: reset the system (`a0` = reset type, `a1` =
/// reset reason).
pub const FID_SYSTEM_RESET: usize = 0;
/// SRST reset type: shutdown (power off).
pub const RESET_TYPE_SHUTDOWN: u32 = 0;
/// SRST reset type: cold reboot.
pub const RESET_TYPE_COLD_REBOOT: u32 = 1;
/// SRST reset type: warm reboot.
pub const RESET_TYPE_WARM_REBOOT: u32 = 2;
/// SRST reset reason: no reason.
pub const RESET_REASON_NONE: u32 = 0;

/// Timer extension (TIME), EID `0x54494D45` ("TIME") — Phase 2.
pub const EID_TIME: usize = 0x5449_4D45;
/// TIME function: set the timer deadline (`a0` = deadline, in
/// `time` units). M-mode programs `mtimecmp` and injects a
/// supervisor timer interrupt when `mtime` reaches it.
pub const FID_SET_TIMER: usize = 0;

/// Hart State Management extension (HSM), EID `0x48534D`
/// ("HSM") — Phase 8 (SMP). Starts (and stops, and reports the
/// state of) secondary harts. A hart started through HSM enters
/// S-mode at the start address with `a0` = its hart id and `a1` =
/// the opaque value the starter passed — the same two registers
/// OpenSBI hands the boot hart, so the secondary enters through
/// the same `_start` (which tells the two apart by the opaque's
/// low bit — see `arch::riscv64::smp`).
pub const EID_HSM: usize = 0x0048_534D;
/// HSM function: start a hart (`a0` = hart id, `a1` = start
/// address, `a2` = opaque value passed to the hart in `a1`).
pub const FID_HART_START: usize = 0;
/// HSM function: stop the calling hart (`a0` unused). Does not
/// return on success.
pub const FID_HART_STOP: usize = 1;
/// HSM function: report a hart's state (`a0` = hart id; the
/// state comes back in `a1` — see the `HART_STATE_*` constants).
pub const FID_HART_GET_STATUS: usize = 2;

/// HSM hart state: the hart is running.
pub const HART_STATE_STARTED: usize = 0;
/// HSM hart state: the hart is stopped.
pub const HART_STATE_STOPPED: usize = 1;
/// HSM hart state: a start is in progress (the hart has not
/// reached the start address yet).
pub const HART_STATE_START_PENDING: usize = 2;
/// HSM hart state: a stop is in progress.
pub const HART_STATE_STOP_PENDING: usize = 3;

/// SBI error: the hart is already started (a second
/// `hart_start` for a running hart).
pub const ERR_ALREADY_STARTED: isize = -7;
/// SBI error: the hart is already stopped.
pub const ERR_ALREADY_STOPPED: isize = -8;

/// One SBI call: `ecall` with `a7` = extension, `a6` = function,
/// `a0`–`a2` = the first three arguments (the rest are zero here —
/// no SBI call RustOS makes takes more than three). Returns
/// `(error, value)`: the error code in `a0` (0 = success, negative
/// = one of the `ERR_*` codes), the value in `a1`.
///
/// `a0`/`a1` are `inlateout` because SBI uses them for both the
/// call and the return; `nostack` because `ecall` never touches the
/// stack. The `ecall` traps to M-mode (OpenSBI) — it is the only
/// way S-mode reaches the firmware, and it is allowed from S-mode
/// (unlike `mret` or M-mode CSRs).
pub fn sbi_call(eid: usize, fid: usize, arg0: usize, arg1: usize, arg2: usize) -> (isize, usize) {
    let error: isize;
    let value: usize;
    unsafe {
        core::arch::asm!(
            "ecall",
            inlateout("a0") arg0 => error,
            inlateout("a1") arg1 => value,
            in("a2") arg2,
            in("a3") 0,
            in("a4") 0,
            in("a5") 0,
            in("a6") fid,
            in("a7") eid,
            options(nostack),
        );
    }
    (error, value)
}

/// Write one byte to the debug console. Returns the SBI error code
/// (0 on success, [`ERR_NOT_SUPPORTED`] when the firmware has no
/// DBCN — the console falls back to UART MMIO then).
pub fn console_write_byte(byte: u8) -> isize {
    sbi_call(
        EID_DBCN,
        FID_CONSOLE_WRITE_BYTE,
        byte as usize,
        0,
        0,
    )
    .0
}

/// Write a buffer to the debug console. Returns `(error,
/// bytes_written)`. The buffer address is passed as a physical
/// address — the MMU is off when the kernel boots, so virtual and
/// physical addresses are the same here.
pub fn console_write(bytes: &[u8]) -> (isize, usize) {
    sbi_call(
        EID_DBCN,
        FID_CONSOLE_WRITE,
        bytes.len(),
        bytes.as_ptr() as usize,
        0,
    )
}

/// Program the next timer interrupt at `deadline` (SBI TIME
/// `set_timer`, Phase 2): M-mode programs `mtimecmp` and injects a
/// supervisor timer interrupt when `mtime` reaches it. The fallback
/// when the CPU has no Sstc (see `timer.rs`); the Sstc path writes
/// the `stimecmp` CSR directly instead. Returns the SBI error code
/// (0 on success).
pub fn set_timer(deadline: u64) -> isize {
    sbi_call(EID_TIME, FID_SET_TIMER, deadline as usize, 0, 0).0
}

/// Start a secondary hart (SBI HSM `hart_start`, Phase 8): the
/// hart enters S-mode at `start_addr` with `a0` = its hart id and
/// `a1` = `opaque`. Returns the SBI error code (0 on success —
/// the hart is then `START_PENDING` until it reaches the start
/// address; use [`hart_get_status`] to confirm it is `STARTED`).
/// The start is asynchronous: a 0 return means the firmware
/// accepted the start, not that the hart is running yet.
pub fn hart_start(hart_id: usize, start_addr: usize, opaque: usize) -> isize {
    sbi_call(EID_HSM, FID_HART_START, hart_id, start_addr, opaque).0
}

/// Report a hart's state (SBI HSM `hart_get_status`, Phase 8):
/// `(error, state)` — the error in `a0` (0 on success), the
/// `HART_STATE_*` value in `a1`. A hart that was never started
/// reports `STOPPED`.
pub fn hart_get_status(hart_id: usize) -> (isize, usize) {
    sbi_call(EID_HSM, FID_HART_GET_STATUS, hart_id, 0, 0)
}

/// Shut the machine down (SBI SRST, reset type shutdown). Does not
/// return on firmware that implements SRST; when it does return
/// (unsupported firmware), park in `wfi` — there is nothing else a
/// kernel without a console driver can do, and returning to the
/// caller would resume a kernel that asked to die.
pub fn shutdown() -> ! {
    let _ = sbi_call(
        EID_SRST,
        FID_SYSTEM_RESET,
        RESET_TYPE_SHUTDOWN as usize,
        RESET_REASON_NONE as usize,
        0,
    );
    loop {
        unsafe {
            core::arch::asm!("wfi");
        }
    }
}
