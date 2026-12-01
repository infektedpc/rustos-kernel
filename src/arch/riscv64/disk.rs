//! The riscv64 disk driver (Phase 5 of the RISC-V port):
//! VirtIO-blk over virtio-mmio on QEMU `virt`, mounting the
//! RUSTFS partition as the writable root fs — Batch 15 parity for
//! RISC-V.
//!
//! The discovery half is the DTB: `rustos-hal`'s `dtb` module
//! collects the `virtio,mmio` nodes (base + PLIC IRQ) into
//! `DtbInfo::virtio_slots`, and `riscv_kernel_main` hands them
//! to [`find_disk_slot`], which takes the first slot whose
//! probe answers with device ID 2 (the same shape as
//! `gpu::find_gpu_slot` and `net::find_net_slot`). The slot
//! order is the QEMU command-line order, so the disk is slot 0
//! on the usual boot line — but the scan means a net card that
//! got there first no longer breaks the mount (Phase 7: three
//! virtio devices now share the slots).
//!
//! The mount half mirrors the x86 AHCI driver
//! (`arch::x86_64::disk::mount_disk`) exactly: probe the device,
//! read the first 34 sectors in 8-sector chunks, parse GPT, find
//! the RUSTFS partition, read the whole partition into heap,
//! count the files, open it as a [`rustos_fs::Filesystem`], and
//! install it as the writable root fs ([`crate::fs::install_disk`]).
//! The differences are the transport (virtio-mmio, not AHCI) and
//! the fallback: there is no ramdisk on riscv (no ESP to read one
//! from), so a failed mount leaves the kernel with no root fs at
//! all — `open` answers `-ENOENT`, and the boot line says why.
//! Every mount failure is a boot-line message, never a panic
//! (Batch 15's rule).
//!
//! The sector device is [`rustos_storage::VirtioBlkDisk`]: one
//! virtqueue, single-flight polling, FLUSH when negotiated —
//! the same polling discipline as the x86 AHCI driver (no
//! interrupts until a later phase; the PLIC IRQ from the DTB is
//! recorded in [`DiskMount`] and otherwise unused).
//!
//! `fs_self_test` (below) is the on-box proof, through the real
//! dispatcher: open/read/close of `/hello.txt`, then — when the
//! disk is mounted — the Batch 15 write round-trip
//! (`/selftest.txt`, create/write/close/re-open/read-back). It
//! runs as pid 0 with interrupts off, calling
//! `riscv_syscall_entry` directly (the same code path minus the
//! trap entry, which Phase 3 already proved).

use alloc::boxed::Box;
use rustos_storage::ahci::Mmio;
use rustos_storage::block::{BlockDevice, BlockError};
use rustos_storage::partition::{find_partition, parse_gpt, PartitionKind};
use rustos_storage::{VirtioBlkDisk, VirtioError, VIRTIO_DEV_BLK, SECTOR_SIZE};
#[cfg(all(not(test), target_arch = "riscv64"))]
use rustos_storage::VirtioMmio;

/// What `mount_disk` found, for the boot line.
#[derive(Debug, Clone, Copy)]
pub struct DiskMount {
    /// Files in the mounted partition.
    pub files: usize,
    /// Sectors the device reports (its config capacity).
    pub sectors: u64,
    /// First LBA of the RUSTFS partition.
    pub first_lba: u64,
    /// Which DTB virtio slot the disk was probed on (0 on QEMU
    /// `virt` with one `-device virtio-blk-device`).
    pub slot: usize,
    /// The slot's PLIC IRQ from the DTB (1 for slot 0) — recorded,
    /// not used: the driver polls (no interrupts until a later
    /// phase).
    pub irq: u32,
}

/// Why the disk did not mount. Every variant is a boot-line
/// message, not a panic: there is no ramdisk fallback on riscv,
/// so `open` answers `-ENOENT` after any of these.
#[derive(Debug)]
pub enum DiskError {
    /// The DTB has no virtio-mmio slot at all (no `-device
    /// virtio-blk-device` on the QEMU line).
    NoVirtio,
    /// The slot's virtio probe / bring-up failed (wrong device,
    /// legacy version, no VERSION_1, queue too small).
    Probe(VirtioError),
    /// A sector transfer failed (timeout, device error).
    Disk(BlockError),
    /// The first 34 sectors do not parse as GPT.
    Gpt(rustos_storage::partition::PartitionError),
    /// GPT parses, but it has no RUSTFS partition.
    NoPartition,
    /// The partition bytes are not a rustfs image.
    Fs(rustos_fs::reader::FsError),
    /// Out of heap for the partition image (the 16 MiB heap holds
    /// an 8 MiB partition — this fires only on a much bigger one).
    OutOfMemory,
}

impl From<VirtioError> for DiskError {
    fn from(e: VirtioError) -> Self {
        DiskError::Probe(e)
    }
}

impl From<BlockError> for DiskError {
    fn from(e: BlockError) -> Self {
        DiskError::Disk(e)
    }
}

impl From<rustos_storage::partition::PartitionError> for DiskError {
    fn from(e: rustos_storage::partition::PartitionError) -> Self {
        DiskError::Gpt(e)
    }
}

impl From<rustos_fs::reader::FsError> for DiskError {
    fn from(e: rustos_fs::reader::FsError) -> Self {
        DiskError::Fs(e)
    }
}

/// MMIO over a virtio-mmio register block, reached through the
/// Sv39 identity map (VA == PA for device space — the low 1 GiB
/// is 512 device megapages, see `arch::riscv64::mmu`). The
/// registers are dword-aligned, so the offset is a dword index.
struct PhysMmio {
    base: *mut u8,
}

impl PhysMmio {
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

impl Mmio for PhysMmio {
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

// The device is single-flight polling behind the DISK_FS mutex
// (one CPU, interrupts off on the syscall path) — the same
// justification as the x86 `PhysMmio`'s `Send`.
unsafe impl Send for PhysMmio {}

/// Find the disk among the DTB's virtio-mmio slots: the first
/// slot whose `probe` answers with device ID 2. `probe` maps a
/// slot base to its device ID (`None` when the slot holds no
/// virtio device at all, or a device that is not a block
/// device — the caller reads the ID; the probe itself is
/// read-only, so probing a gpu/net slot is harmless). Returns
/// the slot index, base, and PLIC IRQ. Pure — host-tested (see
/// the test module). The same shape as `gpu::find_gpu_slot`
/// and `net::find_net_slot` (Phase 7: three virtio devices now
/// share the slots, so the disk can no longer assume slot 0).
pub fn find_disk_slot<F>(slots: &[(usize, u32)], mut probe: F) -> Option<(usize, usize, u32)>
where
    F: FnMut(usize) -> Option<u32>,
{
    for (i, &(base, irq)) in slots.iter().enumerate() {
        if probe(base) == Some(VIRTIO_DEV_BLK) {
            return Some((i, base, irq));
        }
    }
    None
}

/// The real probe for [`find_disk_slot`]: a fresh transport
/// over the slot, answering with its device ID (`None` when
/// the slot holds no virtio device at all). Read-only — the
/// status dance happens later, in `mount_disk`.
#[cfg(all(not(test), target_arch = "riscv64"))]
pub fn probe_disk_slot(base: usize) -> Option<u32> {
    // SAFETY: the identity map covers the virtio slots as device
    // megapages (see the module docs); `base` came from the
    // DTB's `virtio,mmio` node, so it is a real slot.
    let mut t = VirtioMmio::new(unsafe { PhysMmio::new(base) });
    t.probe(VIRTIO_DEV_BLK).ok()
}

/// Mount the RUSTFS partition on the virtio-blk device at
/// `virtio_base` (a DTB slot base, e.g. 0x10001000) as the
/// writable root fs, and install it ([`crate::fs::install_disk`]).
///
/// `slot` / `irq` are the DTB slot's index and PLIC IRQ, for the
/// boot line (the driver polls; the IRQ is recorded, not used).
/// Returns what was mounted, for the boot line. Every failure is
/// a [`DiskError`] — the caller prints it and boots without a
/// disk (no ramdisk fallback on riscv).
pub fn mount_disk(
    virtio_base: usize,
    slot: usize,
    irq: u32,
) -> Result<DiskMount, DiskError> {
    // SAFETY: the identity map covers the virtio slots as device
    // megapages (see the module docs); `virtio_base` came from
    // the DTB's `virtio,mmio` node, so it is a real slot.
    let mmio = unsafe { PhysMmio::new(virtio_base) };
    let mut disk = VirtioBlkDisk::new(mmio)?;
    let sectors = disk.sector_count();
    // GPT: the first 34 sectors hold the protective MBR, the
    // primary header, and the entry array (128 entries x 128 B
    // = 32 sectors). Read them in 8-sector chunks through the
    // 4 KiB staging buffer (see `VirtioBlkDisk::read_sectors`).
    let mut gpt = alloc::vec![0u8; 34 * SECTOR_SIZE];
    for (i, chunk) in gpt.chunks_mut(8 * SECTOR_SIZE).enumerate() {
        disk.read_sectors((i * 8) as u64, chunk)?;
    }
    let parts = parse_gpt(&gpt)?;
    let part = find_partition(&parts, PartitionKind::RustFs).ok_or(DiskError::NoPartition)?;
    let part_sectors = part.last_lba - part.first_lba + 1;
    // The whole partition, cached in heap (Batch 15's shape: the
    // 16 MiB heap holds the 8 MiB partition). `try_reserve_exact`
    // first, so an oversized partition is `OutOfMemory`, not an
    // allocator abort (`vec!` aborts on alloc failure).
    let mut image = alloc::vec::Vec::new();
    image
        .try_reserve_exact(part_sectors as usize * SECTOR_SIZE)
        .map_err(|_| DiskError::OutOfMemory)?;
    image.resize(part_sectors as usize * SECTOR_SIZE, 0);
    for (i, chunk) in image.chunks_mut(8 * SECTOR_SIZE).enumerate() {
        disk.read_sectors(part.first_lba + (i * 8) as u64, chunk)?;
    }
    let files = crate::fs::file_count_in(&image)?;
    let fs = rustos_fs::Filesystem::open(image)?;
    let first_lba = part.first_lba;
    crate::fs::install_disk(fs, Box::new(disk), first_lba);
    Ok(DiskMount {
        files,
        sectors,
        first_lba,
        slot,
        irq,
    })
}

/// Boot self-test: open/read/close through the real dispatcher
/// (`riscv_syscall_entry`, called directly — the same code path
/// minus the trap entry, which Phase 3 already proved), and the
/// Batch 15 write round-trip when the disk is mounted. Runs as
/// pid 0 with interrupts off, after the disk mount and before
/// init loads, so the fd table belongs to the idle task and the
/// test cannot be preempted mid-syscall.
///
/// Expected output on a working boot:
/// ```text
/// fs self-test: open(/hello.txt) -> 3
/// fs self-test: read -> 19 ("Hello from RustOS!")
/// fs self-test: close -> 0
/// fs self-test: open(/selftest.txt, O_WRONLY|O_CREAT|O_TRUNC) -> 3
/// fs self-test: write -> 9 ("selftest\n")
/// fs self-test: close -> 0
/// fs self-test: reopen(/selftest.txt) -> 3
/// fs self-test: read -> 9 ("selftest\n")
/// fs self-test: close -> 0
/// ```
/// A missing disk prints `open -> -2` for `/hello.txt` instead —
/// the boot continues, and `ls` / `cat` answer the same `-ENOENT`
/// from the shell.
#[cfg(all(not(test), target_arch = "riscv64"))]
pub fn fs_self_test() {
    use crate::riscv_println;
    use crate::syscall::{O_CREAT, O_TRUNC, O_WRONLY, SYS_CLOSE, SYS_OPEN, SYS_READ, SYS_WRITE};
    let path = b"/hello.txt\0";
    let fd = super::syscall::riscv_syscall_entry(SYS_OPEN, path.as_ptr() as u64, 0, 0);
    riscv_println!("fs self-test: open(/hello.txt) -> {}", fd);
    if fd < 0 {
        riscv_println!("fs self-test: no disk mounted (open -> {})", fd);
        return;
    }
    let mut buf = [0u8; 32];
    let n = super::syscall::riscv_syscall_entry(
        SYS_READ,
        fd as u64,
        buf.as_mut_ptr() as u64,
        buf.len() as u64,
    );
    let got = if n > 0 {
        core::str::from_utf8(&buf[..n as usize]).unwrap_or("<non-utf8>")
    } else {
        "<none>"
    };
    riscv_println!("fs self-test: read -> {} (\"{}\")", n, got);
    let c = super::syscall::riscv_syscall_entry(SYS_CLOSE, fd as u64, 0, 0);
    riscv_println!("fs self-test: close -> {}", c);

    // Batch 15: when the disk is mounted, prove the write path
    // through the real dispatcher — create /selftest.txt, write,
    // close, re-open read-only, read back. Without a disk the
    // write would be -EBADF, so the line says so instead.
    if crate::fs::disk_mounted() {
        let path = b"/selftest.txt\0";
        let fd = super::syscall::riscv_syscall_entry(
            SYS_OPEN,
            path.as_ptr() as u64,
            (O_WRONLY | O_CREAT | O_TRUNC) as u64,
            0,
        );
        riscv_println!(
            "fs self-test: open(/selftest.txt, O_WRONLY|O_CREAT|O_TRUNC) -> {}",
            fd
        );
        if fd >= 0 {
            let msg = b"selftest\n";
            let n = super::syscall::riscv_syscall_entry(
                SYS_WRITE,
                fd as u64,
                msg.as_ptr() as u64,
                msg.len() as u64,
            );
            riscv_println!("fs self-test: write -> {} (\"selftest\\n\")", n);
            let c = super::syscall::riscv_syscall_entry(SYS_CLOSE, fd as u64, 0, 0);
            riscv_println!("fs self-test: close -> {}", c);
            let fd = super::syscall::riscv_syscall_entry(SYS_OPEN, path.as_ptr() as u64, 0, 0);
            riscv_println!("fs self-test: reopen(/selftest.txt) -> {}", fd);
            if fd >= 0 {
                let mut buf = [0u8; 32];
                let n = super::syscall::riscv_syscall_entry(
                    SYS_READ,
                    fd as u64,
                    buf.as_mut_ptr() as u64,
                    buf.len() as u64,
                );
                let got = if n > 0 {
                    core::str::from_utf8(&buf[..n as usize]).unwrap_or("<non-utf8>")
                } else {
                    "<none>"
                };
                riscv_println!("fs self-test: read -> {} (\"{}\")", n, got);
                let c = super::syscall::riscv_syscall_entry(SYS_CLOSE, fd as u64, 0, 0);
                riscv_println!("fs self-test: close -> {}", c);
            }
        }
    } else {
        riscv_println!("fs self-test: no disk mounted (write would be -EBADF)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exact bytes `mount_disk` consumes on-box, minus the
    /// hardware: a GPT disk built by `rustos-image`'s
    /// `build_rustfs_disk`, then the kernel's own parse — GPT
    /// header, entry array, RUSTFS partition, rustfs superblock,
    /// seed file — all through the same functions `mount_disk`
    /// calls. The virtio half cannot run on the host (no MMIO,
    /// no device); its host coverage is `rustos-storage`'s
    /// `SimVirtioBlk` tests, and the live proof is the boot line
    /// (see `mount_disk`).
    #[test]
    fn gpt_rustfs_partition_parses_and_opens() {
        let dir = std::env::temp_dir();
        let rustfs_img = dir.join("disk-riscv-test-rustfs.img");
        let disk_img = dir.join("disk-riscv-test.img");
        let mut fs = rustos_fs::Filesystem::create_mb(8).unwrap();
        fs.write_file("/disk.txt", b"This file lives on the disk partition.\n")
            .unwrap();
        fs.write_file("/hello.txt", b"Hello from RustOS!\n").unwrap();
        std::fs::write(&rustfs_img, fs.into_image()).unwrap();
        let info = rustos_image::build_rustfs_disk(&rustfs_img, &disk_img).unwrap();
        assert_eq!(info.first_lba, 34);
        assert_eq!(info.sectors, 8 * 1024 * 1024 / 512);
        // What mount_disk reads: the first 34 sectors, parsed as
        // GPT, then the whole partition, opened as rustfs.
        let img = std::fs::read(&disk_img).unwrap();
        let gpt = &img[..34 * SECTOR_SIZE];
        let parts = parse_gpt(gpt).unwrap();
        let part = find_partition(&parts, PartitionKind::RustFs).unwrap();
        assert_eq!(part.first_lba, info.first_lba);
        assert_eq!(part.last_lba, info.last_lba);
        let start = part.first_lba as usize * SECTOR_SIZE;
        let end = (part.last_lba as usize + 1) * SECTOR_SIZE;
        let part_bytes = &img[start..end];
        assert_eq!(&part_bytes[0..7], b"RUSTFS1");
        let files = crate::fs::file_count_in(part_bytes).unwrap();
        assert_eq!(files, 2);
        let fs = rustos_fs::Filesystem::open(part_bytes.to_vec()).unwrap();
        assert_eq!(
            fs.read_file("/disk.txt").unwrap(),
            b"This file lives on the disk partition.\n"
        );
        assert_eq!(fs.read_file("/hello.txt").unwrap(), b"Hello from RustOS!\n");
        let _ = std::fs::remove_file(&rustfs_img);
        let _ = std::fs::remove_file(&disk_img);
    }

    #[test]
    fn find_disk_slot_picks_the_blk_device() {
        // Slots: 0 = net (1), 1 = gpu (16), 2 = blk (2), 3 = empty.
        let slots = [
            (0x1000_1000usize, 1u32),
            (0x1000_2000, 2),
            (0x1000_3000, 3),
            (0x1000_4000, 4),
        ];
        let table = [1u32, 16, 2, 0];
        let probe = |base: usize| {
            let i = (base - 0x1000_1000) / 0x1000;
            let id = table[i];
            if id == 0 {
                None
            } else {
                Some(id)
            }
        };
        assert_eq!(find_disk_slot(&slots, probe), Some((2, 0x1000_3000, 3)));
        assert_eq!(find_disk_slot(&slots[..2], probe), None);
        assert_eq!(find_disk_slot(&[], probe), None);
    }
}
