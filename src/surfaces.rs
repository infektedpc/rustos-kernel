//! The kernel surface relay pool (Desktop Phase 2): the bounded
//! kernel-side store that carries client pixels to the compositor.
//!
//! Why a relay, not shared memory: per-task `satp` (Phase 9) means
//! a task sees only its own slot pages, and mapping one task's
//! buffer into another's root — plus the lifecycle and revocation
//! that needs — is a new shared-memory mechanism, too big for this
//! phase. IPC mailboxes are 256 B, so they cannot carry pixel
//! buffers either. The relay is the smallest new mechanism that
//! lets a real cross-task client exist: a client `surface_submit`s
//! pixels into this kernel pool, the compositor `surface_read`s
//! them out and composites them, and `fb_blit` puts the composed
//! frame on the display. Mapping the framebuffer into userspace
//! and a real shm primitive are the Phase 3 optimization —
//! explicitly deferred, not built here.
//!
//! ## Bounds
//!
//! At most [`MAX_SURFACES`] surfaces ([`rustos_syscall::MAX_SURFACES`],
//! 8), each at most [`MAX_SURFACE_W`] x [`MAX_SURFACE_H`] pixels
//! (256x256 — 256 KiB of pixels at most, 2 MiB for a full pool).
//! The pool lives in kernel heap memory; surfaces are owned by
//! the submitting pid and dropped when that task exits (the exit
//! path calls [`drop_owner_surfaces`]). A full pool answers
//! `-ENOSPC` on submit, oversize geometry `-EFBIG`.
//!
//! ## Shape
//!
//! [`SurfaceStore`] is the pure pool logic — no statics, no locks
//! — so host tests drive the real submit/destroy/read rules. The
//! live kernel holds one store behind the [`SURFACES`] mutex; the
//! free functions below are the thin wrappers the riscv devices
//! call. The dispatcher tests drive a store of their own through
//! the fake devices (see `crate::syscall::tests`).

use alloc::vec::Vec;
use rustos_syscall::{
    surface_read_size, SurfaceHeader, ERR_FBIG, ERR_INVAL, ERR_NOSPC, ERR_PERM, ERR_SRCH,
    MAX_SURFACES, MAX_SURFACE_H, MAX_SURFACE_W, SURFACE_HEADER_LEN,
};
use spin::Mutex;

/// One relay surface: its geometry, its owner, and its pixels
/// (Bgr `u32`s, row-major, exactly `w*h` of them).
#[derive(Debug, Clone)]
pub struct Surface {
    /// The id `surface_submit` allocated (never 0 — 0 is the
    /// "allocate" sentinel, not a surface id).
    pub id: u32,
    /// The submitting task's pid: only this task may update or
    /// destroy the surface, and the surface dies with it.
    pub owner: u32,
    /// Screen x of the surface's top-left corner.
    pub x: u32,
    /// Screen y of the surface's top-left corner.
    pub y: u32,
    /// Surface width in pixels.
    pub w: u32,
    /// Surface height in pixels.
    pub h: u32,
    /// Z-order (0 bottom, 255 top).
    pub z: u32,
    /// The pixels, Bgr `u32`s, row-major, `w*h` long.
    pub pixels: Vec<u32>,
}

/// The surface relay pool: the pure logic, over a [`Vec`] of
/// surfaces (at most [`MAX_SURFACES`]) plus the next id to hand
/// out. No statics here — the live kernel holds one behind a
/// mutex (see [`SURFACES`]), and host tests hold their own.
#[derive(Debug, Default)]
pub struct SurfaceStore {
    surfaces: Vec<Surface>,
    /// Next id to allocate (starts at 1 — 0 is the sentinel, and
    /// ids never repeat within a boot: the counter only wraps
    /// after 2^32-1 surfaces, past any real session).
    next_id: u32,
}

impl SurfaceStore {
    /// An empty pool. `const` so the kernel's static can hold it
    /// (`Vec::new()` is `const`).
    pub const fn new() -> Self {
        Self {
            surfaces: Vec::new(),
            next_id: 1,
        }
    }

    /// Surfaces currently held.
    pub fn len(&self) -> usize {
        self.surfaces.len()
    }

    /// True when no surface is held.
    pub fn is_empty(&self) -> bool {
        self.surfaces.is_empty()
    }

    /// One surface by id, or `None` — the lookup every other
    /// operation funnels through.
    pub fn get(&self, id: u32) -> Option<&Surface> {
        self.surfaces.iter().find(|s| s.id == id)
    }

    /// Submit pixels: `id == 0` allocates a new surface and
    /// returns its id; `id != 0` updates the caller's OWN
    /// surface (geometry and pixels both replaced). `pixels` is
    /// the raw Bgr bytes, exactly `w*h*4` of them — the caller
    /// (the dispatcher handler) validated the length before this
    /// is called, so a short slice here is `-EINVAL` belt-and-
    /// braces, never a panic. Oversize geometry is `-EFBIG`,
    /// a full pool is `-ENOSPC`, an unknown id is `-ESRCH`,
    /// another task's id is `-EPERM`. The id counter never hands
    /// out 0 (it skips it on wrap).
    pub fn submit(
        &mut self,
        owner: u32,
        id: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        z: u32,
        pixels: &[u8],
    ) -> Result<u32, i64> {
        if w == 0 || h == 0 {
            return Err(ERR_INVAL);
        }
        if w > MAX_SURFACE_W || h > MAX_SURFACE_H {
            return Err(ERR_FBIG);
        }
        let need = (w as usize) * (h as usize) * 4;
        if pixels.len() < need {
            return Err(ERR_INVAL);
        }
        // Decode the pixel bytes into Bgr words (little-endian —
        // the same order the framebuffer stores them).
        let words: Vec<u32> = pixels[..need]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if id == 0 {
            if self.surfaces.len() >= MAX_SURFACES {
                return Err(ERR_NOSPC);
            }
            let new_id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1);
            if self.next_id == 0 {
                self.next_id = 1;
            }
            self.surfaces.push(Surface {
                id: new_id,
                owner,
                x,
                y,
                w,
                h,
                z,
                pixels: words,
            });
            Ok(new_id)
        } else {
            let Some(s) = self.surfaces.iter_mut().find(|s| s.id == id) else {
                return Err(ERR_SRCH);
            };
            if s.owner != owner {
                return Err(ERR_PERM);
            }
            s.x = x;
            s.y = y;
            s.w = w;
            s.h = h;
            s.z = z;
            s.pixels = words;
            Ok(id)
        }
    }

    /// Destroy the caller's own surface: unknown id is `-ESRCH`,
    /// another task's surface is `-EPERM`.
    pub fn destroy(&mut self, owner: u32, id: u32) -> Result<(), i64> {
        let Some(pos) = self.surfaces.iter().position(|s| s.id == id) else {
            return Err(ERR_SRCH);
        };
        if self.surfaces[pos].owner != owner {
            return Err(ERR_PERM);
        }
        self.surfaces.swap_remove(pos);
        Ok(())
    }

    /// Read one surface into `buf`: the header
    /// ([`SurfaceHeader`], [`SURFACE_HEADER_LEN`] bytes) plus the
    /// pixels, Bgr bytes. Returns the bytes written. A
    /// zero-length `buf` probes: it returns the total bytes the
    /// surface needs ([`surface_read_size`]) without copying. A
    /// buffer shorter than that is `-EINVAL` (the surface stays
    /// for a bigger buffer — no half-delivery); an unknown id is
    /// `-ESRCH`. Any task may read any surface through this
    /// function — the compositor-only gate lives in the devices
    /// layer, not the pool (the pool does not know who the
    /// compositor is).
    pub fn read(&self, id: u32, buf: &mut [u8]) -> Result<usize, i64> {
        let Some(s) = self.get(id) else {
            return Err(ERR_SRCH);
        };
        let need = surface_read_size(s.w, s.h);
        if buf.is_empty() {
            return Ok(need);
        }
        if buf.len() < need {
            return Err(ERR_INVAL);
        }
        let header = SurfaceHeader::new(s.id, s.x, s.y, s.w, s.h, s.z, s.owner);
        buf[..SURFACE_HEADER_LEN].copy_from_slice(&header.to_bytes());
        for (i, word) in s.pixels.iter().enumerate() {
            buf[SURFACE_HEADER_LEN + i * 4..SURFACE_HEADER_LEN + (i + 1) * 4]
                .copy_from_slice(&word.to_le_bytes());
        }
        Ok(need)
    }

    /// Drop every surface owned by `owner` — the exit hook (the
    /// task's surfaces die with it, so a dead task's pixels can
    /// never outlive it and its ids never leak a stale frame to
    /// the compositor).
    pub fn drop_owner(&mut self, owner: u32) {
        self.surfaces.retain(|s| s.owner != owner);
    }
}

/// The live relay pool, once the kernel is up. One store behind
/// a mutex — the syscall path runs with interrupts off, so the
/// lock is uncontended in practice, and no path ever nests it
/// under another lock.
static SURFACES: Mutex<SurfaceStore> = Mutex::new(SurfaceStore::new());

/// Submit into the live pool (see [`SurfaceStore::submit`]).
pub fn submit(
    owner: u32,
    id: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    z: u32,
    pixels: &[u8],
) -> Result<u32, i64> {
    SURFACES
        .lock()
        .submit(owner, id, x, y, w, h, z, pixels)
}

/// Destroy in the live pool (see [`SurfaceStore::destroy`]).
pub fn destroy(owner: u32, id: u32) -> Result<(), i64> {
    SURFACES.lock().destroy(owner, id)
}

/// Read from the live pool (see [`SurfaceStore::read`]).
pub fn read(id: u32, buf: &mut [u8]) -> Result<usize, i64> {
    SURFACES.lock().read(id, buf)
}

/// Drop every surface owned by `owner` in the live pool — the
/// exit hook (called from the task-exit path, so a dead task's
/// surfaces die with it; see [`SurfaceStore::drop_owner`]).
pub fn drop_owner_surfaces(owner: u32) {
    SURFACES.lock().drop_owner(owner);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Solid-colour pixel bytes for a `w`x`h` surface: every
    /// pixel the same Bgr word, little-endian.
    fn solid_pixels(w: u32, h: u32, word: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..w * h {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out
    }

    #[test]
    fn submit_allocates_ids_from_one() {
        let mut pool = SurfaceStore::new();
        assert!(pool.is_empty());
        let px = solid_pixels(2, 2, 0x00FF_0000);
        assert_eq!(pool.submit(4, 0, 10, 20, 2, 2, 0, &px), Ok(1));
        assert_eq!(pool.submit(4, 0, 0, 0, 1, 1, 0, &solid_pixels(1, 1, 0)), Ok(2));
        assert_eq!(pool.len(), 2);
        // The stored surface keeps its geometry, owner, and
        // pixels (decoded as Bgr words).
        let s = pool.get(1).unwrap();
        assert_eq!((s.owner, s.x, s.y, s.w, s.h, s.z), (4, 10, 20, 2, 2, 0));
        assert_eq!(s.pixels, vec![0x00FF_0000; 4]);
    }

    #[test]
    fn submit_update_replaces_geometry_and_pixels() {
        let mut pool = SurfaceStore::new();
        let px = solid_pixels(2, 2, 0x00FF_0000);
        assert_eq!(pool.submit(4, 0, 10, 20, 2, 2, 0, &px), Ok(1));
        // Same owner, same id, new geometry and pixels.
        let px2 = solid_pixels(1, 1, 0x0000_FF00);
        assert_eq!(pool.submit(4, 1, 5, 5, 1, 1, 3, &px2), Ok(1));
        assert_eq!(pool.len(), 1);
        let s = pool.get(1).unwrap();
        assert_eq!((s.x, s.y, s.w, s.h, s.z), (5, 5, 1, 1, 3));
        assert_eq!(s.pixels, vec![0x0000_FF00]);
        // A different size replaces the pixel vec wholesale.
        let px3 = solid_pixels(3, 1, 0x0000_00FF);
        assert_eq!(pool.submit(4, 1, 0, 0, 3, 1, 0, &px3), Ok(1));
        assert_eq!(pool.get(1).unwrap().pixels, vec![0x0000_00FF; 3]);
    }

    #[test]
    fn submit_update_enforces_ownership_and_existence() {
        let mut pool = SurfaceStore::new();
        let px = solid_pixels(1, 1, 0);
        assert_eq!(pool.submit(4, 0, 0, 0, 1, 1, 0, &px), Ok(1));
        // Another task's id is -EPERM, and the surface is
        // untouched.
        assert_eq!(pool.submit(5, 1, 0, 0, 1, 1, 0, &px), Err(ERR_PERM));
        assert_eq!(pool.get(1).unwrap().owner, 4);
        // An unknown id is -ESRCH.
        assert_eq!(pool.submit(4, 99, 0, 0, 1, 1, 0, &px), Err(ERR_SRCH));
        assert_eq!(pool.submit(5, 99, 0, 0, 1, 1, 0, &px), Err(ERR_SRCH));
    }

    #[test]
    fn submit_rejects_zero_and_oversize_geometry() {
        let mut pool = SurfaceStore::new();
        let px = solid_pixels(1, 1, 0);
        assert_eq!(pool.submit(4, 0, 0, 0, 0, 1, 0, &px), Err(ERR_INVAL));
        assert_eq!(pool.submit(4, 0, 0, 0, 1, 0, 0, &px), Err(ERR_INVAL));
        // 257 wide / tall is -EFBIG; 256 is the cap and works.
        assert_eq!(pool.submit(4, 0, 0, 0, 257, 1, 0, &px), Err(ERR_FBIG));
        assert_eq!(pool.submit(4, 0, 0, 0, 1, 257, 0, &px), Err(ERR_FBIG));
        assert_eq!(
            pool.submit(4, 0, 0, 0, 256, 256, 0, &solid_pixels(256, 256, 0)),
            Ok(1)
        );
        // A buffer shorter than w*h*4 is -EINVAL, never a panic.
        assert_eq!(pool.submit(4, 0, 0, 0, 2, 2, 0, &px), Err(ERR_INVAL));
        assert_eq!(pool.len(), 1);
    }

    #[test]
    fn submit_pool_full_is_enospc() {
        let mut pool = SurfaceStore::new();
        let px = solid_pixels(1, 1, 0);
        for expect in 1..=MAX_SURFACES as u32 {
            assert_eq!(pool.submit(4, 0, 0, 0, 1, 1, 0, &px), Ok(expect));
        }
        // The 9th surface is -ENOSPC — but updating an existing
        // one still works (it is not an allocation).
        assert_eq!(pool.submit(4, 0, 0, 0, 1, 1, 0, &px), Err(ERR_NOSPC));
        assert_eq!(pool.submit(4, 1, 0, 0, 1, 1, 0, &px), Ok(1));
        assert_eq!(pool.len(), MAX_SURFACES);
        // Destroying one makes room for exactly one more.
        assert_eq!(pool.destroy(4, 1), Ok(()));
        assert_eq!(pool.submit(4, 0, 0, 0, 1, 1, 0, &px), Ok(9));
    }

    #[test]
    fn destroy_enforces_ownership_and_existence() {
        let mut pool = SurfaceStore::new();
        let px = solid_pixels(1, 1, 0);
        assert_eq!(pool.submit(4, 0, 0, 0, 1, 1, 0, &px), Ok(1));
        assert_eq!(pool.destroy(5, 1), Err(ERR_PERM));
        assert_eq!(pool.destroy(4, 99), Err(ERR_SRCH));
        assert_eq!(pool.destroy(4, 1), Ok(()));
        assert!(pool.is_empty());
        // Destroying it twice is -ESRCH the second time.
        assert_eq!(pool.destroy(4, 1), Err(ERR_SRCH));
    }

    #[test]
    fn read_returns_header_plus_pixels_and_probes() {
        let mut pool = SurfaceStore::new();
        let px = solid_pixels(2, 1, 0x00AA_BBCC);
        assert_eq!(pool.submit(4, 0, 10, 20, 2, 1, 7, &px), Ok(1));
        // Probe (len 0): the total size, no copy.
        assert_eq!(pool.read(1, &mut []), Ok(SURFACE_HEADER_LEN + 8));
        // A short buffer is -EINVAL, and the surface stays.
        let mut short = [0u8; 10];
        assert_eq!(pool.read(1, &mut short), Err(ERR_INVAL));
        assert_eq!(short, [0u8; 10]);
        // A full buffer: header + pixels, in order.
        let mut buf = [0u8; SURFACE_HEADER_LEN + 8];
        assert_eq!(pool.read(1, &mut buf), Ok(SURFACE_HEADER_LEN + 8));
        let header = SurfaceHeader::from_bytes(buf[..SURFACE_HEADER_LEN].try_into().unwrap());
        // The header carries the submitting pid (4) as its owner
        // (Desktop Phase 3 — the compositor's click-to-focus
        // target).
        assert_eq!(header, SurfaceHeader::new(1, 10, 20, 2, 1, 7, 4));
        assert_eq!(header.pixel_len, 8);
        assert_eq!(&buf[SURFACE_HEADER_LEN..], &px[..]);
        // An unknown id is -ESRCH, even for a probe.
        assert_eq!(pool.read(99, &mut []), Err(ERR_SRCH));
        assert_eq!(pool.read(99, &mut buf), Err(ERR_SRCH));
    }

    #[test]
    fn drop_owner_removes_only_that_tasks_surfaces() {
        let mut pool = SurfaceStore::new();
        let px = solid_pixels(1, 1, 0);
        assert_eq!(pool.submit(4, 0, 0, 0, 1, 1, 0, &px), Ok(1));
        assert_eq!(pool.submit(5, 0, 0, 0, 1, 1, 0, &px), Ok(2));
        assert_eq!(pool.submit(4, 0, 0, 0, 1, 1, 0, &px), Ok(3));
        pool.drop_owner(4);
        assert_eq!(pool.len(), 1);
        assert!(pool.get(1).is_none());
        assert!(pool.get(2).is_some());
        assert!(pool.get(3).is_none());
        // Dropping a pid with no surfaces is a no-op.
        pool.drop_owner(99);
        assert_eq!(pool.len(), 1);
    }
}
