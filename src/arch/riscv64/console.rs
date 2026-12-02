//! The riscv64 serial console (Phase 1 of the RISC-V port).
//!
//! UART0 MMIO only — **DBCN is deliberately not used.** The
//! original design wrote through SBI DBCN (`console_write_byte`,
//! one `ecall` per byte) with UART0 MMIO as the fallback when the
//! firmware answered `ERR_NOT_SUPPORTED`. That fallback never
//! fired, because the failure is worse than unsupported: on
//! 2026-12-02 the trap log proved the kernel dies on its very
//! first DBCN ecall — exactly one `supervisor_ecall` in the run,
//! then OpenSBI itself faults on a load from address 0
//! (`fault_load`, epc `0x8000b4fc`, tval 0, on the boot hart,
//! immediately after the ecall). The ecall was well-formed
//! (EID DBCN, FID 0, byte in `a0`); the fault is inside
//! OpenSBI 1.6's DBCN write path, and no return ever happens,
//! so no fallback can run. The UART-only diagnostic kernel
//! (SHA `50e7e1c7…`) booted straight past it — workers
//! scheduling on harts 0 and 3 within seconds — so the UART
//! is the console now and DBCN stays out. OpenSBI initialises
//! the UART for its own console, so the divisor and FIFO state
//! are already sane by the time the kernel runs; the console
//! only ever writes THR, it never reprograms the UART. S-mode
//! can reach the UART: the banner's PMP regions grant S/U
//! read/write on `0x10000000-0x10000fff`.
//!
//! Deliberately minimal, and deliberately NOT a `Console` trait
//! (the HAL's Phase 0 deviation 3, re-confirmed in Phase 4):
//! there is exactly one backend here, and no shared code needs
//! the abstraction — the dispatcher calls `write_byte` through
//! `RiscvDevices`, and the x86 console paths never touch the HAL,
//! so a trait would be an abstraction with one implementation.
//! The trait lands if a second backend ever needs the same call
//! sites; until then the module is the interface. The kernel's
//! `riscv_print!` / `riscv_println!` macros are the output
//! surface; the input surface is the ring buffer ([`INPUT`]):
//! the PLIC UART handler pushes keystrokes here (`drain_rx`),
//! `read_stdin` pops them out (`read_input`). The shell owns the
//! line discipline — echo, backspace, CR/LF — exactly as on x86,
//! so the kernel delivers raw bytes and nothing else (see
//! `input.rs`).

use core::fmt::Write;
use spin::Mutex;

use rustos_hal::Cpu;

use super::input::RingBuffer;
use super::{RiscvCpu, UART0_BASE};

/// UART0 register offsets (16550, MMIO).
const UART_THR: usize = 0; // Transmit holding register (write).
const UART_RBR: usize = 0; // Receiver buffer register (read).
const UART_IER: usize = 1; // Interrupt enable register (write).
const UART_LSR: usize = 5; // Line status register (read).
/// LSR bit 0: data ready (a byte waits in RBR).
const UART_LSR_DR: u8 = 1 << 0;
/// LSR bit 5: transmitter holding register empty (ready for a byte).
const UART_LSR_THRE: u8 = 1 << 5;
/// IER bit 0: received-data-available interrupt enable.
const UART_IER_RDA: u8 = 1 << 0;

/// The print lock (Phase 8, SMP): one hart's `riscv_println!`
/// must not interleave its bytes with another hart's mid-line —
/// without it, two harts printing at once garble both lines on
/// the single serial console. IRQ-safe by construction: the lock
/// is only ever taken with `sstatus.SIE` clear (see [`print`]),
/// so a timer handler can never want it while preemptible code
/// holds it — the Batch 8 wedge class, closed before it can
/// happen. The other hart spins briefly (a line is short) with
/// its own interrupts disabled, so its tick waits instead of
/// deadlocking. The mirror (`gpu::mirror`, called from
/// `Console::write_str` while this lock is held) never prints
/// and never blocks — try-lock-and-drop — so no lock order
/// exists to invert.
static PRINT_LOCK: Mutex<()> = Mutex::new(());

/// Write one byte to the console (UART0 MMIO — see the module
/// docs for why DBCN is not used). Never panics, never blocks
/// forever: the UART path spins boundedly on the THR-empty bit
/// and gives up rather than hanging the boot on a wedged UART.
///
/// Raw (unlocked): only called with [`PRINT_LOCK`] held (from
/// [`print`]) or from early boot before any second hart exists.
/// Every other caller uses [`write_byte_locked`].
pub fn write_byte(byte: u8) {
    uart_write_byte(byte);
}

/// Write one byte straight to UART0's transmit holding register,
/// after the line status register says it is empty. Bounded spin
/// (a million polls): a UART with no clock or a wrong divisor never
/// sets THRE, and the boot must not hang on it.
fn uart_write_byte(byte: u8) {
    unsafe {
        let lsr = (UART0_BASE + UART_LSR) as *const u8;
        let mut spins = 0u32;
        while core::ptr::read_volatile(lsr) & UART_LSR_THRE == 0 {
            spins += 1;
            if spins > 1_000_000 {
                return;
            }
        }
        core::ptr::write_volatile((UART0_BASE + UART_THR) as *mut u8, byte);
    }
}

/// Write one byte to the console, taking [`PRINT_LOCK`] (Phase 8):
/// the locked single-byte path for callers outside [`print`] —
/// the UART RX echo in [`drain_rx`], which runs in trap context
/// on hart 0 and must not interleave its echoed byte into another
/// hart's line. Interrupts are disabled while the lock is held
/// (the same discipline as [`print`]).
pub fn write_byte_locked(byte: u8) {
    let was_enabled = RiscvCpu::interrupts_enabled();
    RiscvCpu::disable_interrupts();
    let _guard = PRINT_LOCK.lock();
    write_byte(byte);
    drop(_guard);
    if was_enabled {
        RiscvCpu::enable_interrupts();
    }
}

/// Enable the UART receive-data interrupt (Phase 2): with IER bit 0
/// set, a keypress raises PLIC IRQ 10, and the trap handler drains
/// it (see [`drain_rx`]). Called once, after the PLIC is up — the
/// PLIC enable for IRQ 10 alone is not enough, the UART itself must
/// ask for the interrupt.
pub fn enable_rx_interrupt() {
    unsafe {
        core::ptr::write_volatile((UART0_BASE + UART_IER) as *mut u8, UART_IER_RDA);
    }
}

/// The input ring (Phase 4): keystrokes the PLIC UART handler
/// pushed, waiting for a `read(fd 0)`. Both sides run with
/// interrupts off (trap context), so the `spin::Mutex` is
/// uncontended and cannot deadlock — it exists because the two
/// sides are different call sites, not because they can race.
static INPUT: Mutex<RingBuffer> = Mutex::new(RingBuffer::new());

/// Drain up to `buf.len()` input bytes into `buf`, oldest first.
/// Returns the byte count (0 when nothing is waiting) — the
/// `read_stdin` side of the ring.
pub fn read_input(buf: &mut [u8]) -> usize {
    INPUT.lock().drain_into(buf)
}

/// Drain received bytes (PLIC IRQ 10): read RBR while LSR says data
/// is ready (bounded: at most 64 bytes per call, so a stuck UART
/// cannot wedge the handler). Where each byte goes depends on
/// whether a userspace task is alive yet (the x86 idle loop's
/// rule, one arch over — checked once per call, which is safe
/// because no task state can change while this handler runs with
/// interrupts off):
///
/// * **No user task yet** (boot): echo the byte on the console
///   and drop it — the boot-time proof that the interrupt path
///   is live, and the shell is not there to read it anyway.
/// * **A user task is alive** (sh running): push the byte into
///   the input ring, silently — the shell echoes it exactly
///   once when it reads it. A full ring drops the byte (the
///   typed line is already complete).
///
/// Returns the number of bytes drained. Reading RBR is what
/// deasserts the interrupt line: a handler that never reads it
/// would re-trap on the same IRQ forever.
pub fn drain_rx() -> usize {
    let live = super::interrupts::has_live_user_task();
    let mut n = 0usize;
    unsafe {
        let lsr = (UART0_BASE + UART_LSR) as *const u8;
        let rbr = (UART0_BASE + UART_RBR) as *const u8;
        while n < 64 && core::ptr::read_volatile(lsr) & UART_LSR_DR != 0 {
            let b = core::ptr::read_volatile(rbr);
            if live {
                INPUT.lock().push(b);
            } else {
                write_byte_locked(b);
            }
            n += 1;
        }
    }
    n
}

/// The console as a `core::fmt::Write`: `write!` / `writeln!`
/// over [`write_byte`].
pub struct Console;

impl Write for Console {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        for b in s.bytes() {
            write_byte(b);
        }
        // Framebuffer mirror (Phase 6): the same bytes onto the
        // display, if the GPU console is up — and a flush, so
        // the display tracks the serial log line by line. The
        // mirror is best-effort (it drops bytes when its lock is
        // busy — see `gpu.rs`); serial is authoritative.
        super::gpu::mirror(s.as_bytes());
        Ok(())
    }
}

/// Format arguments onto the console. The `let _ =` swallows the
/// `fmt::Result`: the console never fails (a byte either goes out
/// or is dropped), and a print must never panic the kernel.
///
/// The whole formatted write holds [`PRINT_LOCK`] with interrupts
/// disabled (Phase 8): one hart's line is atomic against every
/// other hart's, and a timer interrupt can never fire mid-line
/// and take the same lock from the handler. `was_enabled` is read
/// from `sstatus.SIE` *before* disabling: in trap context it is
/// already clear (the hardware cleared it on entry), so the drop
/// restores it to clear — a print from a handler never
/// re-enables interrupts early.
pub fn print(args: core::fmt::Arguments) {
    let was_enabled = RiscvCpu::interrupts_enabled();
    RiscvCpu::disable_interrupts();
    let _guard = PRINT_LOCK.lock();
    let _ = Console.write_fmt(args);
    drop(_guard);
    if was_enabled {
        RiscvCpu::enable_interrupts();
    }
}

/// Print to the riscv64 serial console, no newline. The riscv
/// analogue of the x86 kernel's `serial_print!` (which is VGA +
/// COM1; this one is UART0 MMIO).
#[macro_export]
macro_rules! riscv_print {
    ($($arg:tt)*) => ($crate::arch::riscv64::console::print(format_args!($($arg)*)));
}

/// Print to the riscv64 serial console, with a newline.
#[macro_export]
macro_rules! riscv_println {
    () => ($crate::riscv_print!("\n"));
    ($($arg:tt)*) => ($crate::riscv_print!("{}\n", format_args!($($arg)*)));
}
