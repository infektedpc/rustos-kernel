//! The disk driver (Batch 15): find the SATA controller over PCI,
//! bring up its AHCI port, and mount the RUSTFS partition as the
//! writable root fs.
//!
//! The boot disk is SATA/AHCI on q35, so legacy ATA PIO would
//! never see it — the whole path is AHCI: PCI enumeration finds
//! the controller (class 01, subclass 06), BAR5 is its register
//! block (ABAR), [`rustos_storage::ahci_disk::AhciDisk`] drives
//! one port in polling mode, and the GPT parse finds the RUSTFS
//! partition `rustos-image append-rustfs` added after the ESP.
//!
//! Polling only, no interrupts: the HBA's interrupt-enable bit
//! (`GHC_IE`, set by `AhciHba::enable`) can assert the device's
//! INTx line on completion, but the PIC mask only unmasks IRQ0/1
//! (timer/keyboard), so the line never reaches the CPU. The driver
//! spins on `CI` instead, bounded — a dead device is
//! [`DiskError::Timeout`], not a hung boot.
//!
//! DMA buffers are whole frames from the boot frame allocator
//! (page-aligned, physically contiguous per frame, and already
//! mapped through the physical-memory offset — no mapper calls
//! needed for them). The ABAR page is mapped identity with
//! [`crate::memory::map_mmio_page`] (NO_CACHE, like the LAPIC).
//!
//! The mount reads the whole 8 MiB partition into kernel heap
//! and hands it to [`crate::fs`] as a [`rustos_fs::Filesystem`]
//! plus the live [`rustos_storage::block::BlockDevice`]: the fs
//! mutates its in-memory image and the driver flushes the dirty
//! blocks to disk, synchronously, per write syscall (see
//! [`crate::fs::write_installed`]). There is no block cache yet —
//! every `read` copies the whole file out of the cached image
//! (files are at most 48 KiB, so this is cheap, not a design).
//!
//! Only the first active SATA port is used, and only port 0 on
//! QEMU's q35 in practice. A boot with no controller, no device,
//! no GPT, or no RUSTFS partition is not an error — the kernel
//! boots with the ramdisk as root fs, `write` answers `-EBADF`,
//! and the boot line says why (see [`mount_disk`]).

use rustos_nic::pci::{enumerate_bus0, PciConfig, PciConfigSpace, OFF_COMMAND};
use rustos_nic::ports::RealPorts;
use rustos_nic::BarKind;
use rustos_storage::ahci::{AhciHba, Mmio};
use rustos_storage::ahci_disk::{AhciDisk, AhciDma};
use rustos_storage::block::{BlockDevice, BlockError};
use rustos_storage::partition::{find_partition, parse_gpt, PartitionKind};
use rustos_storage::SECTOR_SIZE;
use x86_64::structures::paging::{FrameAllocator, OffsetPageTable, PhysFrame, Size4KiB};

/// One 4 KiB frame, held for the disk's lifetime.
struct DmaFrame {
    /// Virtual address (through the physical-memory offset).
    virt: *mut u8,
    /// Physical address (what the HBA is programmed with).
    phys: u64,
}

/// What `mount_disk` found, for the boot line.
#[derive(Debug, Clone, Copy)]
pub struct DiskMount {
    /// Files in the mounted partition.
    pub files: usize,
    /// Sectors the device reports (IDENTIFY).
    pub sectors: u64,
    /// First LBA of the RUSTFS partition.
    pub first_lba: u64,
    /// AHCI port the disk was brought up on.
    pub port: u8,
}

/// Why the disk did not mount. Every variant is a boot-line
/// message, not a panic: the ramdisk fallback covers them all.
#[derive(Debug)]
pub enum DiskError {
    /// No PCI device with class 01 / subclass 06 on bus 0.
    NoController,
    /// The controller's BAR5 is missing or an I/O BAR.
    NoBar,
    /// The ABAR page could not be mapped.
    MapFailed,
    /// No implemented port has a device present.
    NoDevice,
    /// AHCI bring-up / IDENTIFY / a sector transfer failed.
    Disk(BlockError),
    /// The first 34 sectors do not parse as GPT.
    Gpt(rustos_storage::partition::PartitionError),
    /// GPT parses, but it has no RUSTFS partition.
    NoPartition,
    /// The partition bytes are not a rustfs image.
    Fs(rustos_fs::reader::FsError),
    /// Out of frames for the DMA buffers, or out of heap for the
    /// partition image.
    OutOfMemory,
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

/// MMIO over the ABAR page, mapped identity by
/// [`crate::memory::map_mmio_page`].
struct PhysMmio {
    base: *mut u8,
}

impl PhysMmio {
    /// `base` is the ABAR physical address (== its virtual
    /// address after the identity map).
    ///
    /// # Safety
    ///
    /// The caller must have mapped the page at `base` as MMIO.
    unsafe fn new(base: u64) -> Self {
        Self { base: base as *mut u8 }
    }
}

impl Mmio for PhysMmio {
    fn read_u32(&mut self, offset: u32) -> u32 {
        // SAFETY: the ABAR page is mapped MMIO; the offset is a
        // dword register inside it (the HBA layout bounds offsets
        // to the 4 KiB page — see `rustos-storage/src/ahci.rs`).
        unsafe { (self.base.add(offset as usize) as *const u32).read_volatile() }
    }

    fn write_u32(&mut self, offset: u32, value: u32) {
        // SAFETY: as above; volatile so the write reaches the
        // device and is never elided or reordered by the compiler.
        unsafe { (self.base.add(offset as usize) as *mut u32).write_volatile(value) }
    }
}

// SAFETY: the ABAR page is mapped once at mount and only touched
// through this struct, behind the `DISK_FS` mutex — and the
// kernel runs on one CPU, with the syscall path that uses it
// holding interrupts off. The pointer never escapes the driver.
unsafe impl Send for PhysMmio {}

/// The AHCI DMA buffers: four frames from the boot frame
/// allocator, one each for the command list (1 KiB), the FIS
/// area (256 B), the command table (256 B), and the 4 KiB data
/// staging buffer. A whole frame each is wasteful on paper (the
/// FIS and table use a fraction of theirs) and exactly right in
/// practice: every buffer is page-aligned, so the HBA's
/// alignment checks pass without carving one page into pieces.
///
/// The frames are held for the disk's lifetime — the HBA keeps
/// their physical addresses in its port registers, so they must
/// never be handed back to the allocator.
struct KernelDma {
    cmd_list: DmaFrame,
    fis: DmaFrame,
    cmd_table: DmaFrame,
    data: DmaFrame,
}

impl KernelDma {
    /// Allocate the four frames. `phys_mem_offset` is the
    /// bootloader's physical-memory offset: the frames are
    /// already mapped at `phys + offset`, so no mapper calls.
    fn new(
        frame_allocator: &mut impl FrameAllocator<Size4KiB>,
        phys_mem_offset: u64,
    ) -> Result<Self, DiskError> {
        // A closure cannot take `impl Trait` parameters, so the
        // frame taker is a `dyn` closure over the allocator.
        let alloc =
            |fa: &mut dyn FrameAllocator<Size4KiB>| -> Result<DmaFrame, DiskError> {
                let frame: PhysFrame =
                    fa.allocate_frame().ok_or(DiskError::OutOfMemory)?;
                let phys = frame.start_address().as_u64();
                Ok(DmaFrame {
                    virt: (phys_mem_offset + phys) as *mut u8,
                    phys,
                })
            };
        Ok(Self {
            cmd_list: alloc(frame_allocator)?,
            fis: alloc(frame_allocator)?,
            cmd_table: alloc(frame_allocator)?,
            data: alloc(frame_allocator)?,
        })
    }

    /// The frame's bytes as a mutable slice.
    ///
    /// # Safety
    ///
    /// The frame is owned by this struct and mapped writable;
    /// the slice borrows it for the caller's use only (the HBA
    /// reads/writes it too, but only while a command runs — and
    /// the driver never holds a slice across a command).
    unsafe fn slice(frame: &mut DmaFrame) -> &mut [u8] {
        core::slice::from_raw_parts_mut(frame.virt, 4096)
    }
}

impl AhciDma for KernelDma {
    fn command_list(&mut self) -> (&mut [u8], u64) {
        // SAFETY: the frame is owned by self; the slice lives
        // only for this call (see `KernelDma::slice`).
        let phys = self.cmd_list.phys;
        (unsafe { Self::slice(&mut self.cmd_list) }, phys)
    }

    fn fis(&mut self) -> (&mut [u8], u64) {
        let phys = self.fis.phys;
        (unsafe { Self::slice(&mut self.fis) }, phys)
    }

    fn command_table(&mut self) -> (&mut [u8], u64) {
        let phys = self.cmd_table.phys;
        (unsafe { Self::slice(&mut self.cmd_table) }, phys)
    }

    fn data_buffer(&mut self) -> (&mut [u8], u64) {
        let phys = self.data.phys;
        (unsafe { Self::slice(&mut self.data) }, phys)
    }
}

// SAFETY: as for `PhysMmio` — the frames are owned by this struct,
// mapped once at mount, and only touched through the driver behind
// the `DISK_FS` mutex on one CPU. The pointers never escape it.
unsafe impl Send for KernelDma {}

/// Find the SATA controller on bus 0, bring up its first active
/// port, and mount the RUSTFS partition as the writable root fs.
///
/// Returns the mount info for the boot line, or a [`DiskError`]
/// — every failure leaves the kernel bootable on the ramdisk
/// fallback, and the caller prints the reason. Runs before any
/// task exists, so no syscall can observe a half-mounted disk.
pub fn mount_disk(
    mapper: &mut OffsetPageTable,
    frame_allocator: &mut impl FrameAllocator<Size4KiB>,
    phys_mem_offset: u64,
) -> Result<DiskMount, DiskError> {
    // PCI first: class 01 (mass storage), subclass 06 (SATA).
    // Bus 0 only — QEMU and a simple PC put every device there
    // (see `rustos-nic/src/pci.rs::enumerate_bus0`).
    let mut cfg = PciConfigSpace::new(RealPorts);
    let devices = enumerate_bus0(&mut cfg);
    let dev = devices
        .iter()
        .find(|d| d.class == 0x01 && d.subclass == 0x06)
        .ok_or(DiskError::NoController)?;
    // Memory space + bus master: the HBA's registers are MMIO
    // (BAR5) and the engine DMAs on its own. Bits: 0x2 MEM, 0x4
    // bus-master. Preserve the rest of the command register.
    let cmd = cfg.read_u16(dev.address, OFF_COMMAND);
    cfg.write_u16(dev.address, OFF_COMMAND, cmd | 0x2 | 0x4);
    let bar = dev.bars[5].ok_or(DiskError::NoBar)?;
    let abar = match bar.kind {
        BarKind::Memory { .. } => bar.address,
        BarKind::Io => return Err(DiskError::NoBar),
    };
    // One page: the ABAR is a 4 KiB register block by spec.
    crate::memory::map_mmio_page(mapper, frame_allocator, abar)
        .map_err(|_| DiskError::MapFailed)?;
    // SAFETY: the page was just mapped as MMIO above.
    let mmio = unsafe { PhysMmio::new(abar) };
    let mut hba = AhciHba::new(mmio);
    // The first active port with a SATA device — port 0 on
    // QEMU's q35, where the boot disk lives.
    let port = hba
        .active_ports()
        .into_iter()
        .find(|&p| hba.port_type(p) == rustos_storage::ahci::PortType::Sata)
        .ok_or(DiskError::NoDevice)?;
    let dma = KernelDma::new(frame_allocator, phys_mem_offset)?;
    let mut disk = AhciDisk::new(hba, dma, port)?;
    let sectors = disk.sector_count();
    // GPT: the first 34 sectors hold the protective MBR, the
    // primary header, and the entry array (128 entries x 128 B
    // = 32 sectors). Read them in 8-sector chunks through the
    // 4 KiB staging buffer (see `AhciDisk::read_sectors`).
    let mut gpt = alloc::vec![0u8; 34 * SECTOR_SIZE];
    for (i, chunk) in gpt.chunks_mut(8 * SECTOR_SIZE).enumerate() {
        disk.read_sectors((i * 8) as u64, chunk)?;
    }
    let parts = parse_gpt(&gpt)?;
    let part = find_partition(&parts, PartitionKind::RustFs).ok_or(DiskError::NoPartition)?;
    let part_sectors = part.last_lba - part.first_lba + 1;
    let mut image = alloc::vec![0u8; part_sectors as usize * SECTOR_SIZE];
    for (i, chunk) in image.chunks_mut(8 * SECTOR_SIZE).enumerate() {
        disk.read_sectors(part.first_lba + (i * 8) as u64, chunk)?;
    }
    let files = crate::fs::file_count_in(&image)?;
    let fs = rustos_fs::Filesystem::open(image)?;
    let first_lba = part.first_lba;
    crate::fs::install_disk(fs, alloc::boxed::Box::new(disk), first_lba);
    Ok(DiskMount {
        files,
        sectors,
        first_lba,
        port,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exact bytes `mount_disk` consumes on-box, minus the
    /// hardware: a GPT disk built by `rustos-image`, a RUSTFS
    /// partition appended by `rustos-image append-rustfs`, then
    /// the kernel's own parse — GPT header, entry array, RUSTFS
    /// partition, rustfs superblock, seed file — all through the
    /// same functions `mount_disk` calls. The AHCI/PCI/DMA half
    /// cannot run on the host (no ports, no mapper, no frames);
    /// its host coverage is `rustos-storage`'s `SimDisk` tests,
    /// and the live proof is the boot line (see `mount_disk`).
    #[test]
    fn gpt_rustfs_partition_parses_and_opens() {
        let dir = std::env::temp_dir();
        let kernel = dir.join("disk-test-kernel.efi");
        let disk_img = dir.join("disk-test.img");
        let rustfs_img = dir.join("disk-test-rustfs.img");
        let mut data = vec![0x7F, b'E', b'L', b'F', 2, 1, 1, 0];
        data.resize(4096, 0xAA);
        std::fs::write(&kernel, &data).unwrap();
        rustos_image::build_image(&rustos_image::ImageOptions {
            kernel_path: kernel.clone(),
            output_path: disk_img.clone(),
            size_mb: 16,
            scheme: rustos_image::PartitionScheme::Gpt,
        })
        .unwrap();
        let mut fs = rustos_fs::Filesystem::create_mb(8).unwrap();
        fs.write_file("/disk.txt", b"This file lives on the disk partition.\n")
            .unwrap();
        fs.write_file("/hello.txt", b"Hello from RustOS!\n").unwrap();
        std::fs::write(&rustfs_img, fs.into_image()).unwrap();
        let info =
            rustos_image::append_rustfs_partition(&disk_img, &rustfs_img).unwrap();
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
        let _ = std::fs::remove_file(&kernel);
        let _ = std::fs::remove_file(&disk_img);
        let _ = std::fs::remove_file(&rustfs_img);
    }
}
