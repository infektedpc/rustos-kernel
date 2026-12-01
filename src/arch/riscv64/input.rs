//! The UART input ring buffer (Phase 4 of the RISC-V port).
//!
//! Pure — no CSR access, no asm, no allocation — so this file is
//! aliased into `arch` for host tests (see `arch/mod.rs`): the
//! buffer the kernel's UART handler fills and `read_stdin` drains
//! is the same code the host tests drive, and a push/pop/drain
//! drift fails a host test instead of eating keystrokes on the
//! boot.
//!
//! ## The input model (shared with x86)
//!
//! `read(fd 0)` is non-blocking on both arches: it returns the
//! bytes already waiting, or `-EAGAIN` when nothing is waiting,
//! and the shell polls one byte at a time, yielding on every empty
//! read (see `rustos_sh::read_line`). This buffer is the riscv
//! half of that contract — the analogue of the x86 PS/2 key ring
//! plus the COM1 FIFO: the PLIC UART handler pushes bytes here
//! (`console::drain_rx`), `read_stdin` pops them out. There is
//! no kernel line discipline on either arch: the shell echoes,
//! backspaces, and ends lines itself, so the kernel delivers raw
//! bytes and nothing else.
//!
//! ## Echo discipline
//!
//! The buffer only fills while a userspace task is alive —
//! `drain_rx` echoes and discards keypresses before that (the
//! boot-time proof that the interrupt path is live) and buffers
//! them silently after (the shell echoes, exactly once). That is
//! the x86 idle loop's rule, one arch over: the kernel echoes
//! only while no user task exists to own the input.
//!
//! ## Capacity
//!
//! 256 bytes — one full shell line (`MAX_LINE` is 256). A full
//! buffer drops the newest byte (the typed line is already
//! complete; the earliest keystrokes are the ones the shell
//! needs). Overflow is silent by design: the UART has no
//! flow control to signal with, and a dropped keystroke is
//! visible (the character never echoes) where a wedged handler
//! would not be.

/// Capacity of the input ring, in bytes: one full shell line.
pub const INPUT_CAPACITY: usize = 256;

/// A fixed-size byte ring: the UART handler's `push` side and
/// `read_stdin`'s `pop` / `drain_into` side. Single producer,
/// single consumer in practice (trap handler vs syscall path),
/// but the kernel guards it with a `spin::Mutex` anyway — both
/// sides run with interrupts off, so the lock is uncontended and
/// cannot deadlock.
#[derive(Clone, Debug)]
pub struct RingBuffer {
    buf: [u8; INPUT_CAPACITY],
    /// Next write slot.
    head: usize,
    /// Next read slot.
    tail: usize,
    /// Bytes currently held.
    len: usize,
}

impl Default for RingBuffer {
    /// An empty ring — the same as `new()`. Manual, because
    /// `[u8; 256]` has no `Default` (arrays only implement it up
    /// to length 32), so `#[derive(Default)]` cannot work here.
    fn default() -> Self {
        Self::new()
    }
}

impl RingBuffer {
    /// An empty ring. `const` so the kernel's static can hold it.
    pub const fn new() -> Self {
        Self {
            buf: [0u8; INPUT_CAPACITY],
            head: 0,
            tail: 0,
            len: 0,
        }
    }
    /// Bytes currently held.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when no byte is held.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// True when no more bytes fit.
    pub fn is_full(&self) -> bool {
        self.len == INPUT_CAPACITY
    }

    /// Push one byte. Returns `false` (byte dropped) when full.
    pub fn push(&mut self, byte: u8) -> bool {
        if self.is_full() {
            return false;
        }
        self.buf[self.head] = byte;
        self.head = (self.head + 1) % INPUT_CAPACITY;
        self.len += 1;
        true
    }

    /// Pop the oldest byte, or `None` when empty.
    pub fn pop(&mut self) -> Option<u8> {
        if self.is_empty() {
            return None;
        }
        let byte = self.buf[self.tail];
        self.tail = (self.tail + 1) % INPUT_CAPACITY;
        self.len -= 1;
        Some(byte)
    }

    /// Drain up to `buf.len()` bytes into `buf`, oldest first.
    /// Returns the byte count (0 when empty).
    pub fn drain_into(&mut self, buf: &mut [u8]) -> usize {
        let mut n = 0usize;
        for slot in buf.iter_mut() {
            let Some(byte) = self.pop() else {
                break;
            };
            *slot = byte;
            n += 1;
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_push_pop_round_trip() {
        let mut ring = RingBuffer::new();
        assert!(ring.is_empty());
        assert_eq!(ring.len(), 0);
        assert_eq!(ring.pop(), None);
        assert!(ring.push(b'a'));
        assert!(!ring.is_empty());
        assert_eq!(ring.len(), 1);
        assert_eq!(ring.pop(), Some(b'a'));
        assert!(ring.is_empty());
        assert_eq!(ring.pop(), None);
    }

    #[test]
    fn fifo_order_is_preserved() {
        let mut ring = RingBuffer::new();
        for b in b"hello" {
            assert!(ring.push(*b));
        }
        let mut out = [0u8; 5];
        assert_eq!(ring.drain_into(&mut out), 5);
        assert_eq!(&out, b"hello");
        assert!(ring.is_empty());
    }

    #[test]
    fn full_drops_the_newest_byte() {
        let mut ring = RingBuffer::new();
        for _ in 0..INPUT_CAPACITY {
            assert!(ring.push(b'x'));
        }
        assert!(ring.is_full());
        assert_eq!(ring.len(), INPUT_CAPACITY);
        // The 257th byte is dropped, and the ring still holds
        // exactly the first 256.
        assert!(!ring.push(b'y'));
        assert_eq!(ring.len(), INPUT_CAPACITY);
        let mut out = [0u8; INPUT_CAPACITY];
        assert_eq!(ring.drain_into(&mut out), INPUT_CAPACITY);
        assert!(out.iter().all(|&b| b == b'x'));
    }

    #[test]
    fn wraparound_keeps_order() {
        let mut ring = RingBuffer::new();
        // Fill halfway, drain a quarter, then fill to the top:
        // head has wrapped past the end of the buffer by then.
        for _ in 0..128 {
            assert!(ring.push(b'a'));
        }
        let mut out = [0u8; 32];
        assert_eq!(ring.drain_into(&mut out), 32);
        for _ in 0..160 {
            assert!(ring.push(b'b'));
        }
        assert_eq!(ring.len(), 128 + 160 - 32);
        // The remaining order: 96 a's, then 160 b's.
        let mut all = [0u8; 256];
        assert_eq!(ring.drain_into(&mut all), 256);
        assert!(all[..96].iter().all(|&b| b == b'a'));
        assert!(all[96..].iter().all(|&b| b == b'b'));
        assert!(ring.is_empty());
    }

    #[test]
    fn drain_into_is_capped_by_the_buffer() {
        let mut ring = RingBuffer::new();
        for b in b"abc" {
            assert!(ring.push(*b));
        }
        let mut small = [0u8; 2];
        assert_eq!(ring.drain_into(&mut small), 2);
        assert_eq!(&small, b"ab");
        assert_eq!(ring.len(), 1);
        assert_eq!(ring.pop(), Some(b'c'));
    }

    #[test]
    fn drain_into_empty_buffer_returns_zero() {
        let mut ring = RingBuffer::new();
        let mut buf = [0u8; 8];
        assert_eq!(ring.drain_into(&mut buf), 0);
        assert_eq!(ring.drain_into(&mut []), 0);
    }
}
