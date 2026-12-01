//! The riscv64 timer (Phase 2 of the RISC-V port): Sstc first, SBI
//! TIME fallback (report §4).
//!
//! **Scheme — RAW `time` units** (documented in the HAL `Timer`
//! trait, which allows each backend one consistent scheme):
//! `now_ticks` is the raw `time` CSR; `ticks_per_second` is the
//! platform timebase (10 MHz on QEMU `virt`, from the DTB's
//! `timebase-frequency`, assumed 10 MHz when the DTB never says
//! so); the kernel arms `deadline = now + timebase / 100` for a
//! 10 ms (100 Hz) tick — the same 100 Hz the x86 PIT runs, so the
//! scheduler's `uptime` (1000) keeps counting 10 ms ticks and the
//! timeslice stays 10 ms.
//!
//! Sstc writes the `stimecmp` CSR directly (no firmware trip); the
//! fallback calls SBI TIME `set_timer` (one `ecall` per arm).
//! Detection is the DTB ISA string (`has_sstc()`); the SBI path
//! needs no detection — it works everywhere. The timer is
//! initialised from the DTB once, at boot, into the statics below;
//! the `Timer` trait methods themselves are stateless (they are
//! associated functions), so the statics are where the boot-time
//! values live.

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rustos_hal::Timer;

/// The assumed timebase, in Hz, when the DTB has no
/// `timebase-frequency` property: QEMU `virt` runs its `time` CSR
/// at 10 MHz. Recorded explicitly, not silently — the boot line
/// says "assumed" when this value is used.
pub const DEFAULT_TIMEBASE_HZ: u64 = 10_000_000;

/// True once boot has detected Sstc (from the DTB ISA string).
static USE_SSTC: AtomicBool = AtomicBool::new(false);

/// The platform timebase, in Hz. `DEFAULT_TIMEBASE_HZ` until
/// [`init_timer`] runs.
static TIMEBASE_HZ: AtomicU64 = AtomicU64::new(DEFAULT_TIMEBASE_HZ);

/// Initialise the timer from the DTB: Sstc when the ISA string says
/// so, else SBI TIME; the timebase from `timebase_hz`, else the
/// 10 MHz assumption. Returns `(sstc, timebase_hz, assumed)` for
/// the boot line.
pub fn init_timer(has_sstc: bool, timebase_hz: Option<u64>) -> (bool, u64, bool) {
    let (tb, assumed) = match timebase_hz {
        Some(hz) => (hz, false),
        None => (DEFAULT_TIMEBASE_HZ, true),
    };
    TIMEBASE_HZ.store(tb, Ordering::Release);
    USE_SSTC.store(has_sstc, Ordering::Release);
    (has_sstc, tb, assumed)
}

/// One 10 ms tick ahead of `now`, in raw `time` units. Pure, so
/// host tests pin the re-arm arithmetic (the pattern the timer
/// handler uses on every tick).
pub const fn next_deadline(now: u64, timebase_hz: u64) -> u64 {
    now + timebase_hz / 100
}

/// The riscv64 [`Timer`] implementation.
pub struct RiscvTimer;

impl RiscvTimer {
    /// Arm the first deadline, one tick ahead of now.
    pub fn arm_first() {
        Self::set_deadline(next_deadline(Self::now_ticks(), Self::ticks_per_second()));
    }

    /// True when the Sstc path is in use (not the SBI fallback).
    pub fn uses_sstc() -> bool {
        USE_SSTC.load(Ordering::Acquire)
    }
}

impl Timer for RiscvTimer {
    fn now_ticks() -> u64 {
        // The `time` CSR runs at the platform timebase. M-mode must
        // set `mcounteren` bit 1 for S-mode to read it — OpenSBI
        // does. On the host (tests) there is no CSR: 0.
        #[cfg(target_arch = "riscv64")]
        {
            let t: u64;
            unsafe {
                core::arch::asm!("csrr {}, time", out(reg) t);
            }
            t
        }
        #[cfg(not(target_arch = "riscv64"))]
        {
            0
        }
    }

    fn set_deadline(deadline: u64) {
        #[cfg(target_arch = "riscv64")]
        {
            if USE_SSTC.load(Ordering::Acquire) {
                // Sstc: write `stimecmp` directly. Writing it on a
                // CPU without Sstc raises an illegal-instruction
                // exception — hence the DTB detection, never a
                // probe-and-pray.
                unsafe {
                    core::arch::asm!("csrw stimecmp, {}", in(reg) deadline);
                }
            } else {
                // SBI TIME fallback: one ecall per arm.
                let _ = crate::arch::riscv64::sbi::set_timer(deadline);
            }
        }
        #[cfg(not(target_arch = "riscv64"))]
        {
            let _ = deadline;
        }
    }

    fn ticks_per_second() -> u64 {
        TIMEBASE_HZ.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deadline_is_one_tick_ahead() {
        // The re-arm pattern the timer handler uses on every tick:
        // one 10 ms period ahead of now, in raw `time` units.
        assert_eq!(next_deadline(0, 10_000_000), 100_000);
        assert_eq!(next_deadline(1_000_000, 10_000_000), 1_100_000);
        // A 25 MHz timebase arms 250,000 ticks ahead — the period
        // follows the timebase, not a hardcoded 100,000.
        assert_eq!(next_deadline(0, 25_000_000), 250_000);
        // The period is exactly 1/100th of the timebase (100 Hz).
        assert_eq!(10_000_000 / 100, 100_000);
    }

    #[test]
    fn init_timer_records_sstc_and_timebase() {
        // Sstc + a DTB timebase.
        let (sstc, tb, assumed) = init_timer(true, Some(25_000_000));
        assert!(sstc);
        assert_eq!(tb, 25_000_000);
        assert!(!assumed);
        assert!(RiscvTimer::uses_sstc());
        assert_eq!(RiscvTimer::ticks_per_second(), 25_000_000);
        // No Sstc + no DTB timebase: the SBI fallback and the
        // 10 MHz assumption, stated, not silent.
        let (sstc, tb, assumed) = init_timer(false, None);
        assert!(!sstc);
        assert_eq!(tb, DEFAULT_TIMEBASE_HZ);
        assert!(assumed);
        assert!(!RiscvTimer::uses_sstc());
        assert_eq!(RiscvTimer::ticks_per_second(), 10_000_000);
    }
}
