//! The PLIC driver (Phase 2 of the RISC-V port): S-mode context 1
//! (report §4).
//!
//! Register map (all u32, volatile MMIO, offsets from the PLIC
//! base):
//!
//! | Offset | What it is |
//! |---|---|
//! | `4 * irq` | Priority of `irq` (0 = never interrupt) |
//! | `0x2080 + 4 * (irq / 32)` | Enable bits, S-mode context 1 |
//! | `0x201000` | Priority threshold, S-mode context 1 |
//! | `0x201004` | Claim / complete, S-mode context 1 |
//!
//! Context 1 is S-mode on hart 0 (context 0 is M-mode). The
//! claim/complete handshake is the PLIC's EOI: `claim` returns the
//! highest-priority pending IRQ and marks it in-service; the
//! handler must `complete` the same number when done, or the line
//! stays claimed and never fires again. UART0 is IRQ 10, the
//! virtio-mmio slots are IRQ 1–8.
//!
//! Pure register math over a base address — no CSR access, no riscv
//! asm — so host tests drive the real controller against a fake
//! MMIO window (see the tests).

use rustos_hal::InterruptController;

/// UART0's PLIC interrupt line.
pub const IRQ_UART0: u32 = 10;

/// Enable bits for S-mode context 1.
const PLIC_ENABLE_BASE: usize = 0x2080;
/// Priority threshold for S-mode context 1.
const PLIC_THRESHOLD: usize = 0x201000;
/// Claim / complete register for S-mode context 1.
const PLIC_CLAIM: usize = 0x201004;

/// The interrupt controller: the PLIC on riscv, over volatile MMIO.
/// The base comes from the DTB (`riscv,plic0` node) — the
/// `PLIC_BASE` constant in `super` is the QEMU `virt` value, used
/// only when the DTB has no PLIC node.
pub struct RiscvInterruptController {
    base: usize,
}

impl RiscvInterruptController {
    /// A controller over the PLIC at `base`.
    pub const fn new(base: usize) -> Self {
        Self { base }
    }

    /// This controller's PLIC base (for the boot line).
    pub const fn base(&self) -> usize {
        self.base
    }

    fn read(&self, offset: usize) -> u32 {
        unsafe { core::ptr::read_volatile((self.base + offset) as *const u32) }
    }

    fn write(&self, offset: usize, value: u32) {
        unsafe { core::ptr::write_volatile((self.base + offset) as *mut u32, value) }
    }

    /// Priority register offset for `irq`.
    const fn priority_offset(irq: u32) -> usize {
        4 * irq as usize
    }

    /// Enable-register offset + bit for `irq` (context 1).
    const fn enable_offset_bit(irq: u32) -> (usize, u32) {
        (
            PLIC_ENABLE_BASE + 4 * (irq as usize / 32),
            1 << (irq % 32),
        )
    }
}

impl InterruptController for RiscvInterruptController {
    fn init(&mut self) {
        // Threshold 0: every enabled interrupt (priority >= 1) can
        // fire. Priority 1 for the lines the kernel uses — UART0
        // and the virtio slots. Priority 0 would mean "never
        // interrupt", so a line left at 0 is silently dead.
        self.write(PLIC_THRESHOLD, 0);
        for irq in 1..=8 {
            self.write(Self::priority_offset(irq), 1);
        }
        self.write(Self::priority_offset(IRQ_UART0), 1);
    }

    fn enable_irq(&mut self, irq: u32) {
        // Priority 1, idempotent (a line whose priority is already
        // 1 stays 1).
        self.write(Self::priority_offset(irq), 1);
        let (offset, bit) = Self::enable_offset_bit(irq);
        let cur = self.read(offset);
        self.write(offset, cur | bit);
    }

    fn claim(&mut self) -> Option<u32> {
        // 0 means "no interrupt pending".
        match self.read(PLIC_CLAIM) {
            0 => None,
            irq => Some(irq),
        }
    }

    fn complete(&mut self, irq: u32) {
        // Completing an irq that was never claimed is a backend bug
        // and must be ignored, never panic (the trait contract) —
        // the write itself is harmless: the PLIC ignores a
        // complete for an irq that is not in-service.
        self.write(PLIC_CLAIM, irq);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fake PLIC MMIO window: big enough to cover the claim
    /// register at 0x201004 (about 2 MiB of u32s). Held as a boxed
    /// slice — `vec!` allocates it on the heap directly, so no
    /// 2 MiB array literal ever sits on the test thread's stack
    /// (that overflowed it).
    struct Window {
        regs: alloc::boxed::Box<[u32]>,
    }

    impl Window {
        fn new() -> Self {
            Self {
                regs: alloc::vec![0u32; 0x201008 / 4].into_boxed_slice(),
            }
        }

        fn base(&self) -> usize {
            self.regs.as_ptr() as usize
        }

        fn read(&self, offset: usize) -> u32 {
            self.regs[offset / 4]
        }

        fn write(&mut self, offset: usize, value: u32) {
            self.regs[offset / 4] = value;
        }
    }

    #[test]
    fn init_sets_threshold_and_priorities() {
        let window = Window::new();
        let mut plic = RiscvInterruptController::new(window.base());
        plic.init();
        assert_eq!(window.read(PLIC_THRESHOLD), 0);
        assert_eq!(window.read(4 * IRQ_UART0 as usize), 1);
        for irq in 1..=8 {
            assert_eq!(window.read(4 * irq as usize), 1);
        }
        // Nothing is enabled yet — init only sets priorities.
        assert_eq!(window.read(PLIC_ENABLE_BASE), 0);
    }

    #[test]
    fn enable_irq_sets_the_right_bit() {
        let window = Window::new();
        let mut plic = RiscvInterruptController::new(window.base());
        plic.init();
        plic.enable_irq(IRQ_UART0);
        // Context-1 enable word 0, bit 10.
        assert_eq!(window.read(PLIC_ENABLE_BASE), 1 << 10);
        // Priority (re)written to 1.
        assert_eq!(window.read(4 * IRQ_UART0 as usize), 1);
        // Enabling a second line ORs its bit in, it does not clear
        // the first.
        plic.enable_irq(1);
        assert_eq!(window.read(PLIC_ENABLE_BASE), (1 << 10) | (1 << 1));
    }

    #[test]
    fn claim_complete_handshake_over_mmio() {
        let mut window = Window::new();
        let mut plic = RiscvInterruptController::new(window.base());
        plic.init();
        plic.enable_irq(IRQ_UART0);
        // Nothing pending: claim is None.
        assert_eq!(plic.claim(), None);
        // The hardware presents IRQ 10 in the claim register.
        window.write(PLIC_CLAIM, IRQ_UART0);
        assert_eq!(plic.claim(), Some(IRQ_UART0));
        // Completing writes the number back to the same register.
        plic.complete(IRQ_UART0);
        assert_eq!(window.read(PLIC_CLAIM), IRQ_UART0);
        // Completing an irq that was never claimed does not panic
        // (the trait contract) — it just writes.
        plic.complete(99);
        assert_eq!(window.read(PLIC_CLAIM), 99);
    }
}
