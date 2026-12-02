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
use rustos_syscall::{ERR_AGAIN, ERR_INVAL, ERR_NOSYS};
use rustos_tty::Terminal;
use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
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

/// The registered compositor's pid (Desktop Phase 2): 0 while no
/// compositor has taken over. One atomic, not a flag plus a pid:
/// `take_over`'s compare-exchange on this single word is the
/// whole registration — no window where the flag is set but the
/// pid is not, so a second caller can never observe a half-taken
/// display. The exit path clears it with the same word (see
/// [`release_if_compositor`]).
static COMPOSITOR_PID: AtomicU32 = AtomicU32::new(0);
/// The guest framebuffer's address, once [`init_gpu`] has run —
/// what [`blit`] writes through (the terminal owns the same
/// pointer through its `Framebuffer`; after takeover the mirror
/// is off, so the blit is the only writer). 0 while uninitialised.
static FB_PTR: AtomicUsize = AtomicUsize::new(0);
/// The display width, once [`init_gpu`] has run (see [`FB_PTR`]).
static FB_WIDTH: AtomicU32 = AtomicU32::new(0);
/// The display height, once [`init_gpu`] has run (see [`FB_PTR`]).
static FB_HEIGHT: AtomicU32 = AtomicU32::new(0);

/// True when a compositor has taken over the display.
pub fn taken_over() -> bool {
    COMPOSITOR_PID.load(Ordering::SeqCst) != 0
}

/// True when `pid` is the registered compositor.
pub fn is_compositor(pid: u32) -> bool {
    pid != 0 && COMPOSITOR_PID.load(Ordering::SeqCst) == pid
}

/// The registered compositor's pid, or 0 while no compositor has
/// taken over (Desktop Phase 3 — input routing needs the value,
/// not just the predicate: mouse events go to this pid once one
/// exists, keyboard events never go to it).
pub fn compositor_pid() -> u32 {
    COMPOSITOR_PID.load(Ordering::SeqCst)
}

/// Register `pid` as the compositor (Desktop Phase 2): after
/// this the kernel stops mirroring console prints to the display
/// (see [`mirror`]) and only `pid` may `fb_blit` /
/// `surface_read`. Idempotent for the registered compositor
/// (re-takeover after an init restart returns success); a second
/// caller gets `-EBUSY`. The compare-exchange is the whole
/// registration — no lock, no window (see [`COMPOSITOR_PID`]).
pub fn take_over(pid: u32) -> Result<(), i64> {
    use rustos_syscall::ERR_BUSY;
    if pid == 0 {
        return Err(ERR_INVAL);
    }
    match COMPOSITOR_PID.compare_exchange(0, pid, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => Ok(()),
        Err(current) if current == pid => Ok(()),
        Err(_) => Err(ERR_BUSY),
    }
}

/// Release the takeover when the compositor exits: if `pid` is
/// the registered compositor, the display goes back to the
/// console mirror (the terminal still holds the last frame, so
/// new prints mirror again from the next line). Called from the
/// task-exit path — the single funnel for exits and fault-kills —
/// so a dead compositor can never hold the display forever, and
/// a restarted compositor (a new pid) can take over again. A
/// no-op for any other pid.
pub fn release_if_compositor(pid: u32) {
    let _ = COMPOSITOR_PID.compare_exchange(pid, 0, Ordering::SeqCst, Ordering::SeqCst);
}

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
    // Desktop Phase 2: the blit path writes through this pointer
    // (see `FB_PTR`) — record it and the geometry now, while the
    // driver is in hand, so `blit` never needs the GPU lock just
    // to learn the address.
    FB_PTR.store(addr, Ordering::SeqCst);
    FB_WIDTH.store(width, Ordering::SeqCst);
    FB_HEIGHT.store(height, Ordering::SeqCst);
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
/// No-op while it is not, no-op once the compositor has taken
/// over (Desktop Phase 2 — the display is the compositor's from
/// then on; serial stays the log channel, and the shell's stdout
/// still reaches it through `write_console`), and no-op when
/// either lock is busy (see the module docs: the display is a
/// best-effort mirror, the serial log is authoritative). Never
/// prints, never panics, never blocks — it is called from the
/// console itself. A flush that finds the GPU lock busy is
/// skipped; the next mirror call flushes the whole screen, so
/// the missed bytes catch up.
pub fn mirror(bytes: &[u8]) {
    if taken_over() {
        return;
    }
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
/// `None` while the console is uninitialised, when the lock is
/// busy (the caller prints the uptime line without it then), or
/// once the compositor has taken over (Desktop Phase 2 — the
/// console checksum is frozen at the last mirrored frame, and
/// reporting it as live would lie about a display the kernel no
/// longer draws; the idle loop's uptime line already handles
/// `None`).
pub fn stats() -> Option<GpuStats> {
    if taken_over() {
        return None;
    }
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

/// Copy a row-major Bgr rect (`src`, `w*h*4` bytes, caller
/// stride == `w`) into a flat `u32` framebuffer slice of
/// `dst_width` pixels per line, at (`x`, `y`). Pure — host-tested
/// below, and the copy half of [`blit`] (which adds the lock and
/// the flush). Out-of-screen rects, zero sizes, and short source
/// buffers are `-EINVAL`, never a partial copy: the caller (the
/// dispatcher handler) validates first, so this is belt-and-
/// braces, and the check runs before any byte is written.
pub fn copy_rect_into(
    dst: &mut [u32],
    dst_width: usize,
    src: &[u8],
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) -> Result<(), i64> {
    if w == 0 || h == 0 {
        return Err(ERR_INVAL);
    }
    if src.len() < w * h * 4 {
        return Err(ERR_INVAL);
    }
    let dst_height = dst.len() / dst_width.max(1);
    if x + w > dst_width || y + h > dst_height {
        return Err(ERR_INVAL);
    }
    for row in 0..h {
        let src_row = &src[row * w * 4..(row + 1) * w * 4];
        let dst_off = (y + row) * dst_width + x;
        let dst_row = &mut dst[dst_off..dst_off + w];
        for (i, chunk) in src_row.chunks_exact(4).enumerate() {
            dst_row[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
    }
    Ok(())
}

/// Blit a Bgr rect into the kernel framebuffer at (`x`, `y`) and
/// flush that rect to the display (Desktop Phase 2): the
/// compositor's `fb_blit`, after the devices layer checked it is
/// the compositor. `pixels` holds exactly `w*h*4` bytes (the
/// handler validated the length). No GPU yet is `-ENOSYS`; an
/// out-of-screen rect is `-EINVAL`; a busy GPU lock is `-EAGAIN`
/// — the compositor retries next frame (its damage is still
/// tracked, so the rect is not lost). The lock is `try_lock`,
/// never a spin: a worker holding it with interrupts on can be
/// preempted by a tick, and the blit runs with interrupts off —
/// spinning on it would wedge exactly like the Batch 8 terminal
/// lock (see the module docs). After takeover the blit is the
/// only GPU-lock user (the mirror is off), so the busy case is
/// only the takeover transition itself.
pub fn blit(pixels: &[u8], x: u32, y: u32, w: u32, h: u32) -> Result<(), i64> {
    let ptr = FB_PTR.load(Ordering::SeqCst);
    if ptr == 0 {
        return Err(ERR_NOSYS);
    }
    let (width, height) = (
        FB_WIDTH.load(Ordering::SeqCst) as usize,
        FB_HEIGHT.load(Ordering::SeqCst) as usize,
    );
    if (x as usize) + (w as usize) > width || (y as usize) + (h as usize) > height {
        return Err(ERR_INVAL);
    }
    let Some(mut guard) = GPU.try_lock() else {
        return Err(ERR_AGAIN);
    };
    let Some(gpu) = guard.as_mut() else {
        return Err(ERR_NOSYS);
    };
    // SAFETY: `ptr` is the driver's framebuffer (see `FB_PTR`),
    // `width*height` u32s, unaliased by any other live reference
    // while the GPU lock is held — the terminal is the only other
    // writer, and the mirror is off after takeover.
    let fb = unsafe { core::slice::from_raw_parts_mut(ptr as *mut u32, width * height) };
    copy_rect_into(fb, width, pixels, x as usize, y as usize, w as usize, h as usize)?;
    // A failed flush leaves the display stale; the compositor's
    // damage is still tracked, so the next frame retries it.
    let _ = gpu.flush(x, y, w, h);
    Ok(())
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
    fn takeover_is_single_owner_and_idempotent() {
        // Desktop Phase 2: one compositor at a time, and the
        // registered compositor re-taking over is success, not
        // -EBUSY. One test, end to end, so the static is never
        // left taken and no parallel test can observe it
        // half-way: the sequence below restores the free state.
        assert!(!taken_over());
        assert!(!is_compositor(6));
        assert_eq!(take_over(6), Ok(()));
        assert!(taken_over());
        assert!(is_compositor(6));
        assert!(!is_compositor(7));
        // Idempotent for the owner.
        assert_eq!(take_over(6), Ok(()));
        // A second caller is -EBUSY.
        assert_eq!(take_over(7), Err(rustos_syscall::ERR_BUSY));
        assert!(is_compositor(6));
        // Releasing as the wrong pid is a no-op.
        release_if_compositor(7);
        assert!(taken_over());
        // Releasing as the owner frees the display, and a new
        // pid can take over (the init-restart path).
        release_if_compositor(6);
        assert!(!taken_over());
        assert_eq!(take_over(7), Ok(()));
        assert!(is_compositor(7));
        release_if_compositor(7);
        assert!(!taken_over());
        // Pid 0 can never take over (it is the kernel itself).
        assert_eq!(take_over(0), Err(rustos_syscall::ERR_INVAL));
        assert!(!taken_over());
        // stats() is None while taken over (the frozen console
        // checksum must not be reported as live) — and None on
        // the host anyway (no GPU), so this only pins the
        // takeover half: take over, stats is None, release.
        assert_eq!(take_over(6), Ok(()));
        assert!(stats().is_none());
        release_if_compositor(6);
        assert!(stats().is_none(), "no GPU on the host");
    }

    #[test]
    fn copy_rect_into_draws_exact_pixels() {
        // Desktop Phase 2: the blit's copy half, pure — a 4x3
        // framebuffer, a 2x2 rect at (1, 1), every pixel exact.
        let mut fb = [0u32; 12];
        let src: Vec<u8> = [0x11u32, 0x22, 0x33, 0x44]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        assert_eq!(copy_rect_into(&mut fb, 4, &src, 1, 1, 2, 2), Ok(()));
        // Rows 0 and 3 untouched; the rect sits at (1,1)-(2,2).
        assert_eq!(fb[0..4], [0, 0, 0, 0]);
        assert_eq!(fb[4..8], [0, 0x11, 0x22, 0]);
        assert_eq!(fb[8..12], [0, 0x33, 0x44, 0]);
        // A full-width row copies contiguously.
        let mut fb = [0u32; 8];
        let src: Vec<u8> = [1u32, 2, 3, 4]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        assert_eq!(copy_rect_into(&mut fb, 4, &src, 0, 1, 4, 1), Ok(()));
        assert_eq!(fb, [0, 0, 0, 0, 1, 2, 3, 4]);
    }

    #[test]
    fn copy_rect_into_rejects_bad_rects_without_writing() {
        let mut fb = [0u32; 12];
        let src = [0u8; 16];
        // Out of screen (right, bottom), zero size, short source.
        assert_eq!(
            copy_rect_into(&mut fb, 4, &src, 3, 0, 2, 2),
            Err(rustos_syscall::ERR_INVAL)
        );
        assert_eq!(
            copy_rect_into(&mut fb, 4, &src, 0, 2, 2, 2),
            Err(rustos_syscall::ERR_INVAL)
        );
        assert_eq!(
            copy_rect_into(&mut fb, 4, &src, 0, 0, 0, 2),
            Err(rustos_syscall::ERR_INVAL)
        );
        assert_eq!(
            copy_rect_into(&mut fb, 4, &src, 0, 0, 2, 0),
            Err(rustos_syscall::ERR_INVAL)
        );
        assert_eq!(
            copy_rect_into(&mut fb, 4, &src[..8], 0, 0, 2, 2),
            Err(rustos_syscall::ERR_INVAL)
        );
        assert_eq!(fb, [0u32; 12], "nothing was written");
    }

    #[test]
    fn blit_without_init_is_enosys() {
        // No GPU initialised on the host: the blit has no
        // framebuffer to write through.
        let px = [0u8; 16];
        assert_eq!(blit(&px, 0, 0, 2, 2), Err(rustos_syscall::ERR_NOSYS));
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
