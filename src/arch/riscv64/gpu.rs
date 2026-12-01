//! The riscv64 virtio-gpu console (Phase 6 of the RISC-V port):
//! the framebuffer console, on RISC-V at last — the display the
//! report (§6, §10) deferred until after parity, now that the
//! serial console has carried Phases 1–5.
//!
//! The discovery half is the DTB: `rustos-hal`'s `dtb` module
//! collects the `virtio,mmio` slots (base + PLIC IRQ) into
//! `DtbInfo::virtio_slots`, and `riscv_kernel_main` hands all of
//! them to [`init_gpu`]. The GPU is found by probing every slot
//! for device ID 16 — the disk code's slot-0-only rule does not
//! apply here, because the GPU's slot depends on the QEMU
//! command line's device order (blk first keeps the disk at slot
//! 0; the GPU takes the next slot). Probing is read-only (magic /
//! version / device ID), so probing a blk slot is harmless.
//!
//! The console half mirrors the x86 framebuffer console
//! (`arch::x86_64::fbcon`): [`init_gpu`] builds a
//! [`rustos_fb::Framebuffer`] over the GPU's guest framebuffer
//! (B8G8R8X8 — exactly `rustos-fb`'s `Bgr`) and a
//! [`rustos_tty::Terminal`] over that, and every console print
//! after that is mirrored to the display — the kernel's
//! `riscv_print!` (via `console::Console::write_str`) and
//! userspace stdout/stderr (via `RiscvDevices::write_console`)
//! both call [`mirror`]. Serial stays the log channel and the
//! authoritative record; the display is the mirror.
//!
//! The mirror's lock discipline is the Batch 8 wedge, learned
//! the riscv way. The x86 console holds an `IrqGuard` around
//! every framebuffer write so a holder can never be preempted
//! mid-print. RISC-V has no `IrqGuard` — and a plain `spin::Mutex`
//! would wedge: a worker task holding the terminal lock with
//! interrupts on can be preempted by a tick, and the task the
//! tick switches to then prints from the syscall gate with
//! interrupts off, spinning on a lock whose holder can never run
//! again. So [`mirror`] uses `try_lock` and drops the bytes when
//! the lock is busy: the display misses a line under contention,
//! the serial log never does. A flush that finds the GPU lock
//! busy is likewise skipped — the next mirror call flushes the
//! whole screen, so the missed bytes catch up on the next print
//! (and the idle loop's 5-second stats line flushes regularly
//! even on a quiet machine). `mirror` never prints, never
//! panics, and never blocks: it is called from the console
//! itself, so a print from here would recurse.
//!
//! The display comes up mid-boot: [`init_gpu`] runs after the
//! disk mount and the fs self-test, so the early boot lines are
//! serial-only and the display shows everything from the
//! `gpu: console mirror live` line onward — including the
//! `rustos> ` prompt and the shell's output. A failed GPU init
//! is a boot-line message, never a panic: the kernel boots
//! serial-only, exactly as Phases 1–5 did.
//!
//! This module has no sibling dependencies (its MMIO struct is
//! its own, not `disk.rs`'s `PhysMmio`) so it compiles on the
//! host too — see `arch/mod.rs` (`riscv64_gpu`): the slot scan
//! ([`find_gpu_slot`]) is host-tested there, and the driver
//! itself is covered by `rustos-storage`'s `SimVirtioGpu`
//! tests. The live proof is the boot line plus the display.

use rustos_fb::{FrameBufferInfo as FbInfo, Framebuffer, PixelFormat as FbPixelFormat};
use rustos_storage::ahci::Mmio;
use rustos_storage::{GpuError, VirtioGpu, VirtioMmio, VIRTIO_DEV_GPU};
use rustos_tty::Terminal;
use spin::Mutex;

/// What [`init_gpu`] established about the display.
#[derive(Debug, Clone, Copy)]
pub struct GpuInit {
    /// Display width in pixels.
    pub width: u32,
    /// Display height in pixels.
    pub height: u32,
    /// Pixels per line (equal to `width` — the guest
    /// framebuffer has no stride padding).
    pub stride: usize,
    /// Address of the guest framebuffer (heap, identity-mapped).
    pub addr: usize,
    /// Text columns that fit.
    pub cols: usize,
    /// Text rows that fit.
    pub rows: usize,
    /// Which DTB virtio slot the GPU was probed on.
    pub slot: usize,
    /// The slot's PLIC IRQ from the DTB — recorded, not used:
    /// the driver polls (no interrupts until a later phase).
    pub irq: u32,
}

/// Live-proof snapshot of the GPU console (see [`stats`]).
#[derive(Debug, Clone, Copy)]
pub struct GpuStats {
    /// Display width in pixels.
    pub width: usize,
    /// Display height in pixels.
    pub height: usize,
    /// Text columns that fit.
    pub cols: usize,
    /// Text rows that fit.
    pub rows: usize,
    /// Glyphs drawn since the terminal was created.
    pub glyphs_drawn: u64,
    /// Pixels that differ from black.
    pub lit_pixels: u64,
    /// FNV-1a checksum of the pixel buffer.
    pub checksum: u64,
}

/// Why the display did not come up. Every variant is a boot-line
/// message, not a panic: the kernel boots serial-only after any
/// of these.
#[derive(Debug)]
pub enum GpuInitError {
    /// No DTB virtio-mmio slot is a GPU (no
    /// `-device virtio-gpu-device` on the QEMU line).
    NoGpu,
    /// The GPU probe / bring-up / scanout setup failed.
    Init(GpuError),
    /// The driver's framebuffer could not become a
    /// `rustos-fb` framebuffer (bad geometry — unreachable for a
    /// driver-reported size, but a construction failure must not
    /// become a panic).
    BadFramebuffer,
}

impl From<GpuError> for GpuInitError {
    fn from(e: GpuError) -> Self {
        GpuInitError::Init(e)
    }
}

/// MMIO over a virtio-mmio register block, reached through the
/// Sv39 identity map (VA == PA for device space — the low 1 GiB
/// is 512 device megapages, see `arch::riscv64::mmu`). The
/// registers are dword-aligned, so the offset is a dword index.
/// (A sibling of `disk.rs`'s `PhysMmio`, not a reuse of it: this
/// module must compile on the host for its `find_gpu_slot`
/// tests, and `disk.rs` is only aliased for its own tests.)
struct GpuMmio {
    base: *mut u8,
}

impl GpuMmio {
    /// `base` is the slot's physical address (== its virtual
    /// address under the identity map).
    ///
    /// # Safety
    ///
    /// The caller must have the page at `base` mapped as MMIO
    /// (the identity map covers it — see the module docs).
    unsafe fn new(base: usize) -> Self {
        Self { base: base as *mut u8 }
    }
}

impl Mmio for GpuMmio {
    fn read_u32(&mut self, offset: u32) -> u32 {
        // SAFETY: `base` is a mapped virtio-mmio block (see
        // `new`), and the offset is a dword inside it — the
        // driver only ever reads the registers the spec defines.
        unsafe {
            core::ptr::read_volatile(
                (self.base as *const u32).add((offset / 4) as usize),
            )
        }
    }

    fn write_u32(&mut self, offset: u32, value: u32) {
        // SAFETY: as above.
        unsafe {
            core::ptr::write_volatile(
                (self.base as *mut u32).add((offset / 4) as usize),
                value,
            )
        }
    }
}

// The GPU is single-flight polling behind the statics below
// (one CPU, interrupts off on the syscall path) — the same
// justification as the disk driver's `PhysMmio`'s `Send`.
unsafe impl Send for GpuMmio {}

/// The live GPU device, once [`init_gpu`] has run.
static GPU: Mutex<Option<VirtioGpu<GpuMmio>>> = Mutex::new(None);
/// The framebuffer terminal over the GPU's framebuffer, once
/// [`init_gpu`] has run.
static GPU_TERM: Mutex<Option<Terminal>> = Mutex::new(None);

/// Whether the GPU console is initialised.
pub fn available() -> bool {
    GPU_TERM.lock().is_some()
}

/// Find the GPU among the DTB's virtio-mmio slots: the first
/// slot whose `probe` answers with device ID 16. `probe` maps a
/// slot base to its device ID (`None` when the slot holds no
/// virtio device at all, or a device that is not a GPU — the
/// caller reads the ID; the probe itself is read-only, so
/// probing a blk/net slot is harmless). Returns the slot index,
/// base, and PLIC IRQ. Pure — host-tested (see the test module).
pub fn find_gpu_slot<F>(slots: &[(usize, u32)], mut probe: F) -> Option<(usize, usize, u32)>
where
    F: FnMut(usize) -> Option<u32>,
{
    for (i, &(base, irq)) in slots.iter().enumerate() {
        if probe(base) == Some(VIRTIO_DEV_GPU) {
            return Some((i, base, irq));
        }
    }
    None
}

/// Bring up the virtio-gpu on the first GPU slot in `slots` and
/// build the framebuffer console over it. Returns the display
/// geometry on success, or [`GpuInitError::NoGpu`] / `Init` on
/// failure (the caller logs it and boots serial-only).
///
/// Needs the kernel heap (the GPU's framebuffer and queue are
/// heap allocations) and the Sv39 identity map (the driver
/// touches device MMIO through it), so the kernel calls this
/// after the MMU is live and the disk is mounted.
pub fn init_gpu(slots: &[(usize, u32)]) -> Result<GpuInit, GpuInitError> {
    // The probe closure: a fresh transport over the slot, read
    // the device ID, drop it (the real bring-up constructs its
    // own transport — the probe reads nothing the bring-up
    // depends on).
    let probe = |base: usize| {
        // SAFETY: the identity map covers the virtio slots as
        // device megapages; `base` came from the DTB's
        // `virtio,mmio` node, so it is a real slot.
        let mmio = unsafe { GpuMmio::new(base) };
        let mut t = VirtioMmio::new(mmio);
        t.probe(VIRTIO_DEV_GPU).ok()
    };
    let (slot, base, irq) = find_gpu_slot(slots, probe).ok_or(GpuInitError::NoGpu)?;
    // SAFETY: as above — this is the slot the probe just
    // identified as a GPU.
    let mmio = unsafe { GpuMmio::new(base) };
    let gpu = VirtioGpu::new(mmio)?;
    let (width, height) = (gpu.width(), gpu.height());
    let addr = gpu.framebuffer_ptr() as usize;
    let pixels = gpu.framebuffer_len();
    let info = FbInfo {
        byte_len: pixels * 4,
        width: width as usize,
        height: height as usize,
        pixel_format: FbPixelFormat::Bgr,
        bytes_per_pixel: 4,
        stride: width as usize,
    };
    // SAFETY: `framebuffer_ptr` points at `pixels` writable
    // `u32` pixels the driver owns for the device's lifetime,
    // unaliased by any other live reference — the terminal is
    // the only writer from here on (the driver only reads the
    // buffer, on transfer).
    let framebuffer = unsafe { Framebuffer::new(gpu.framebuffer_ptr(), pixels, info) }
        .ok_or(GpuInitError::BadFramebuffer)?;
    let term = Terminal::new(framebuffer);
    let (cols, rows) = (term.cols(), term.rows());
    *GPU_TERM.lock() = Some(term);
    *GPU.lock() = Some(gpu);
    Ok(GpuInit {
        width,
        height,
        stride: width as usize,
        addr,
        cols,
        rows,
        slot,
        irq,
    })
}

/// Mirror `bytes` onto the display, if the GPU console is up.
/// No-op while it is not, and no-op when either lock is busy
/// (see the module docs: the display is a best-effort mirror,
/// the serial log is authoritative). Never prints, never panics,
/// never blocks — it is called from the console itself. A flush
/// that finds the GPU lock busy is skipped; the next mirror
/// call flushes the whole screen, so the missed bytes catch up.
pub fn mirror(bytes: &[u8]) {
    if let Some(mut guard) = GPU_TERM.try_lock() {
        if let Some(term) = guard.as_mut() {
            term.write_bytes(bytes);
        }
        // Drop the terminal lock before taking the GPU lock:
        // lock order is TERM then GPU, never the reverse — and
        // the flush below needs the GPU lock on its own.
        drop(guard);
        if let Some(mut guard) = GPU.try_lock() {
            if let Some(gpu) = guard.as_mut() {
                // A failed flush leaves the display stale; the
                // next mirror call retries it. The error is
                // swallowed deliberately (see above: no printing
                // from here).
                let _ = gpu.flush_full();
            }
        }
    }
}

/// Snapshot the console for the serial log: geometry, glyphs
/// drawn, lit pixels, and a checksum of the pixel buffer.
/// `None` while the console is uninitialised, or when the lock
/// is busy (the caller prints the uptime line without it then).
pub fn stats() -> Option<GpuStats> {
    let guard = GPU_TERM.try_lock()?;
    let term = guard.as_ref()?;
    Some(GpuStats {
        width: term.fb_width(),
        height: term.fb_height(),
        cols: term.cols(),
        rows: term.rows(),
        glyphs_drawn: term.glyphs_drawn(),
        lit_pixels: term.lit_pixels(),
        checksum: term.checksum(),
    })
}

/// The display geometry as `(width, height)` for tests: the
/// fallback the driver uses when the device reports no usable
/// scanout (the spec's suggested 1024x768).
#[cfg(test)]
pub fn fallback_geometry() -> (u32, u32) {
    (
        rustos_storage::virtio_gpu::FALLBACK_WIDTH,
        rustos_storage::virtio_gpu::FALLBACK_HEIGHT,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fake DTB slot list: slot 0 is the disk (device 2), slot
    /// 1 is the GPU (device 16), slot 2 is a net card (device 1).
    /// The probe closure answers from the table.
    fn probe_from_table(base: usize) -> Option<u32> {
        match base {
            0x1000_1000 => Some(2),
            0x1000_2000 => Some(16),
            0x1000_3000 => Some(1),
            _ => None,
        }
    }

    #[test]
    fn find_gpu_slot_picks_the_gpu_slot() {
        let slots = [(0x1000_1000, 1), (0x1000_2000, 2), (0x1000_3000, 3)];
        assert_eq!(
            find_gpu_slot(&slots, probe_from_table),
            Some((1, 0x1000_2000, 2))
        );
        // No GPU anywhere: None (a GPU-less QEMU line boots
        // serial-only).
        let slots = [(0x1000_1000, 1), (0x1000_3000, 3)];
        assert_eq!(find_gpu_slot(&slots, probe_from_table), None);
        // No slots at all: None.
        assert_eq!(find_gpu_slot(&[], probe_from_table), None);
        // A slot that probes as nothing (bad magic) is skipped,
        // not fatal.
        let slots = [(0x1000_9000, 9), (0x1000_2000, 2)];
        assert_eq!(
            find_gpu_slot(&slots, probe_from_table),
            Some((1, 0x1000_2000, 2))
        );
    }

    #[test]
    fn mirror_without_init_is_a_noop() {
        // No GPU initialised on the host: mirror drops the bytes
        // silently, and the console reports unavailable.
        mirror(b"hello, display");
        assert!(!available());
        assert!(stats().is_none());
    }

    #[test]
    fn fallback_geometry_is_1024x768() {
        assert_eq!(fallback_geometry(), (1024, 768));
    }

    #[test]
    fn terminal_over_a_gpu_sized_buffer_draws() {
        // The shape `init_gpu` builds, minus the hardware: a
        // 1024x768 Bgr framebuffer over a leaked Vec, a Terminal
        // over it — the mirror path's drawing half, proving the
        // geometry the driver reports (128 cols x 48 rows) is
        // what the terminal lays out. The buffer must outlive
        // the test's terminal: leak it (the test process is
        // short-lived — the Batch 14 fbcon-test UAF rule).
        let buf = alloc::vec![0u32; 1024 * 768].leak();
        let info = FbInfo {
            byte_len: buf.len() * 4,
            width: 1024,
            height: 768,
            pixel_format: FbPixelFormat::Bgr,
            bytes_per_pixel: 4,
            stride: 1024,
        };
        let fb = unsafe { Framebuffer::new(buf.as_mut_ptr(), buf.len(), info) }.unwrap();
        let mut term = Terminal::new(fb);
        assert_eq!((term.cols(), term.rows()), (128, 48));
        term.write_bytes(b"gpu: console mirror live\n");
        assert!(term.glyphs_drawn() > 0);
        assert!(term.lit_pixels() > 0);
        assert_ne!(term.checksum(), 0);
    }
}
