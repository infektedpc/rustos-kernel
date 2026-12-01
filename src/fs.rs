//! The read-only root filesystem (Batch 14): a rustfs image the
//! bootloader hands the kernel as a ramdisk.
//!
//! The UEFI stage loads a file named `ramdisk` from the ESP into
//! memory and reports its address/length in `BootInfo`
//! (`ramdisk_addr` / `ramdisk_len`); `kernel_main` copies the
//! image into kernel-owned heap right after heap init (see
//! [`install_ramdisk`]) and this module serves `open` / `read` /
//! `close` from that copy. There is no disk driver here and no
//! write path at all: the ramdisk is read-only, the ESP is never
//! touched again after boot, and the only disk access in the whole
//! boot is the bootloader's own read of the ESP.
//!
//! Batch 15 adds the writable side: the disk driver (see
//! [`crate::disk`]) mounts the RUSTFS partition as a
//! [`Filesystem`] cached whole in heap, plus the live sector
//! device ([`install_disk`]). `open` / `read` prefer the disk
//! when it is mounted and fall back to the ramdisk; `write`
//! exists only on the disk — a write with no disk mounted is
//! `-EBADF`, and a write on the ramdisk is `-EBADF` too (the
//! ramdisk never becomes writable). A disk write mutates the
//! cached image and flushes its dirty blocks to the device
//! synchronously, before the syscall returns (see
//! [`write_installed`]) — so a `write` that returns success has
//! its bytes on the disk, not just in the cache.
//!
//! The ramdisk image is copied, not borrowed from the bootloader
//! mapping: the copy costs 1 MiB of the (now 16 MiB) kernel heap
//! and removes any doubt about the lifetime of the bootloader's
//! mapping. The bootloader does in fact reserve the region — its
//! own `construct_memory_map` carves the ramdisk slice out as
//! `MemoryRegionKind::Bootloader`, and the kernel's frame
//! allocator only hands out `Usable` regions — but the copy is
//! one line and the proof is not needed at runtime.
//!
//! All reads are pure over `&[u8]`: [`open_in`] / [`read_in`] take
//! the image as a parameter, so host tests drive them against an
//! image built by `rustos-fs` with no kernel state. The installed
//! image lives behind [`ROOT_FS`]; [`open_installed`] /
//! [`read_installed`] are the thin wrappers the syscall handlers
//! use, and answer `-ENOENT` when no ramdisk was installed.
//!
//! ## Semantics (pinned here, tested below)
//!
//! * Paths are absolute in the image; a relative path is resolved
//!   against `/` (RustOS has no cwd yet), `"."` segments are
//!   skipped, `".."` is `-EINVAL`. An empty path is `-ENOENT`.
//! * `open` with `O_DIRECTORY` requires a directory (`-ENOTDIR`
//!   otherwise); without it, a directory is `-EISDIR`. A trailing
//!   `/` on a file is `-ENOTDIR`. Unknown paths are `-ENOENT`.
//! * The ramdisk is read-only: any access mode but `O_RDONLY` is
//!   `-EINVAL` on it, and `write` on any ramdisk fd is `-EBADF`.
//! * `read` on a file fd streams bytes from the fd's offset and
//!   advances it; 0 is EOF. `read` on a directory fd returns one
//!   entry per call — `"name\n"` for a file, `"name/\n"` for a
//!   directory — and 0 at EOF; a buffer too small for one line is
//!   `-EINVAL` and the entry stays queued.
//! * Batch 15 (disk only): `open` with `O_WRONLY`/`O_RDWR` +
//!   `O_CREAT` creates a missing file (parents auto-created),
//!   `O_TRUNC` empties an existing one, `O_APPEND` starts the
//!   offset at the file's size. `write` splices bytes at the
//!   fd's offset and advances it; a write that would push a
//!   file past rustfs's 48 KiB cap is `-EFBIG` (nothing written),
//!   a full partition is `-ENOSPC`. A write is atomic per
//!   syscall: the cached image is mutated and its dirty blocks
//!   flushed to disk before the syscall returns.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use rustos_fs::reader::{
    block_range, find_inode, read_inode, DirEntry, FsError, Superblock, BLOCK_SIZE,
    ENTRIES_PER_DIR_BLOCK, FILE_TYPE_DIR, FILE_TYPE_FILE,
};
use rustos_fs::Filesystem;
use rustos_scheduler::OpenFile;
use rustos_storage::block::{BlockDevice, BlockError};
use rustos_syscall::{
    ERR_BADF, ERR_FBIG, ERR_INVAL, ERR_IO, ERR_ISDIR, ERR_NOENT, ERR_NOSPC, ERR_NOTDIR,
    O_APPEND, O_CREAT, O_DIRECTORY, O_TRUNC,
};
use spin::Mutex;

lazy_static::lazy_static! {
    /// The installed root image, if the bootloader handed us a
    /// ramdisk: `None` until [`install_ramdisk`] runs, and forever
    /// after on a boot with no `ramdisk` file on the ESP.
    static ref ROOT_FS: Mutex<Option<Vec<u8>>> = Mutex::new(None);
}

/// Install a ramdisk image as the read-only root fs: parse the
/// superblock, count the files, and copy the image into
/// kernel-owned heap. Returns the file count (for the boot line).
/// A bad image (bad magic, too small) is rejected and nothing is
/// installed — `open` then answers `-ENOENT`.
pub fn install_ramdisk(src: &[u8]) -> Result<usize, FsError> {
    let files = file_count_in(src)?;
    let mut guard = ROOT_FS.lock();
    *guard = Some(src.to_vec());
    Ok(files)
}

/// Count the regular files in an image: every inode whose type is
/// `FILE_TYPE_FILE`. The superblock is parsed first, so a bad image
/// errors here, before anything is installed.
pub fn file_count_in(image: &[u8]) -> Result<usize, FsError> {
    let sb = Superblock::parse(image)?;
    let mut n = 0;
    for id in 0..sb.inode_count {
        if read_inode(image, &sb, id)?.file_type == FILE_TYPE_FILE {
            n += 1;
        }
    }
    Ok(n)
}

/// Map a reader error onto the syscall errno the `open`/`read`/
/// `write` handlers return. Only the errors a caller can act on
/// keep their own number; a corrupt image is `-EINVAL` (install
/// already validated the image, so these are unreachable in
/// practice).
fn fs_err(e: FsError) -> i64 {
    match e {
        FsError::NotFound => ERR_NOENT,
        FsError::NotADirectory => ERR_NOTDIR,
        FsError::IsADirectory => ERR_ISDIR,
        FsError::NoSpace => ERR_NOSPC,
        FsError::FileTooLarge => ERR_FBIG,
        FsError::Io => ERR_IO,
        _ => ERR_INVAL,
    }
}

/// Map a block-device error onto the syscall errno a `write`
/// returns. A failed transfer is `-EIO`; an out-of-range write
/// (a bug, not a user error — the fs only writes its own blocks)
/// is `-EINVAL`.
fn block_err(e: BlockError) -> i64 {
    match e {
        BlockError::OutOfRange => ERR_INVAL,
        _ => ERR_IO,
    }
}

/// The mounted disk fs (Batch 15): the whole 8 MiB partition
/// cached in heap as a [`Filesystem`], plus the live sector
/// device its dirty blocks are flushed to, and the partition's
/// first LBA on that device. One installed fs per boot — the
/// disk is the root fs when mounted, the ramdisk is the fallback
/// — so [`OpenFile`] needs no backend tag: the fd table holds
/// inode numbers, and the installed fs answers them.
pub struct DiskFs {
    fs: Filesystem,
    dev: Box<dyn BlockDevice + Send>,
    first_lba: u64,
}

impl DiskFs {
    /// Bundle an open [`Filesystem`] with its live device and
    /// partition start: what [`crate::disk::mount_disk`] hands
    /// [`install_disk`], and what the syscall test fake builds
    /// directly (see `syscall.rs::TestDevices`).
    pub fn new(fs: Filesystem, dev: Box<dyn BlockDevice + Send>, first_lba: u64) -> Self {
        Self { fs, dev, first_lba }
    }

    /// The cached image, for the syscall handlers' `open`/`read`
    /// (the fake drives the same pure functions the installed
    /// wrappers use). Test-only: the production handlers use the
    /// installed wrappers, not these.
    #[cfg(test)]
    pub(crate) fn fs(&self) -> &Filesystem {
        &self.fs
    }

    /// The cached image, mutably, for the syscall handlers'
    /// `open` (create/truncate mutate it). Test-only, as above.
    #[cfg(test)]
    pub(crate) fn fs_mut(&mut self) -> &mut Filesystem {
        &mut self.fs
    }
}

lazy_static::lazy_static! {
    /// The installed disk fs, if [`crate::disk::mount_disk`]
    /// mounted one: `None` until then, and forever after on a
    /// boot with no controller, no device, or no RUSTFS
    /// partition. `open`/`read` fall back to the ramdisk then;
    /// `write` answers `-EBADF`.
    static ref DISK_FS: Mutex<Option<DiskFs>> = Mutex::new(None);
}

/// Install a mounted disk fs as the writable root fs. The
/// `Filesystem` is already open (its image parsed) and the
/// device already brought up — this only stores them.
pub fn install_disk(fs: Filesystem, dev: Box<dyn BlockDevice + Send>, first_lba: u64) {
    *DISK_FS.lock() = Some(DiskFs { fs, dev, first_lba });
}

/// True when a disk fs is mounted (the boot line and the
/// self-test use this, not the `Option` directly).
pub fn disk_mounted() -> bool {
    DISK_FS.lock().is_some()
}

/// Open `path` in `image` with `flags`, returning the fd-table
/// entry for the calling task (see [`rustos_scheduler::OpenFile`]).
/// Pure over the image — no installed state.
pub fn open_in(image: &[u8], path: &str, flags: u64) -> Result<OpenFile, i64> {
    if path.is_empty() {
        return Err(ERR_NOENT);
    }
    // Read-only fs: only O_RDONLY access is accepted.
    if flags & 0b11 != 0 {
        return Err(ERR_INVAL);
    }
    let want_dir = flags & O_DIRECTORY as u64 != 0;
    // No cwd yet: a relative path resolves against `/`.
    let owned: String;
    let norm: &str = if path.starts_with('/') {
        path
    } else {
        owned = format!("/{}", path);
        &owned
    };
    let trailing_slash = norm.len() > 1 && norm.ends_with('/');
    let sb = Superblock::parse(image).map_err(fs_err)?;
    let id = find_inode(image, &sb, norm).map_err(fs_err)?;
    let inode = read_inode(image, &sb, id).map_err(fs_err)?;
    match inode.file_type {
        FILE_TYPE_DIR => {
            if want_dir {
                Ok(OpenFile::Dir { inode: id, next_entry: 0 })
            } else {
                Err(ERR_ISDIR)
            }
        }
        FILE_TYPE_FILE => {
            if trailing_slash || want_dir {
                Err(ERR_NOTDIR)
            } else {
                Ok(OpenFile::File { inode: id, offset: 0 })
            }
        }
        _ => Err(ERR_NOENT),
    }
}

/// Read from an open file or directory: up to `buf.len()` bytes
/// into `buf`, plus the updated entry (advanced offset / cursor).
/// Pure over the image — no installed state.
///
/// * File: bytes at the entry's offset, 0 at EOF.
/// * Directory: one entry line per call (`"name\n"` / `"name/\n"`),
///   0 at EOF, `-EINVAL` when the buffer cannot hold one line (the
///   entry stays queued for a bigger buffer).
pub fn read_in(
    image: &[u8],
    entry: OpenFile,
    buf: &mut [u8],
) -> Result<(usize, OpenFile), i64> {
    let sb = Superblock::parse(image).map_err(fs_err)?;
    match entry {
        OpenFile::File { inode, offset } => {
            let node = read_inode(image, &sb, inode).map_err(fs_err)?;
            if node.file_type != FILE_TYPE_FILE {
                return Err(ERR_ISDIR);
            }
            let size = node.size as usize;
            let offset = offset as usize;
            if offset >= size {
                return Ok((0, entry));
            }
            let n = (size - offset).min(buf.len());
            let mut copied = 0usize;
            while copied < n {
                let pos = offset + copied;
                let block_idx = pos / BLOCK_SIZE;
                let block_off = pos % BLOCK_SIZE;
                let block = block_range(image, node.direct[block_idx]).map_err(fs_err)?;
                let take = (n - copied).min(BLOCK_SIZE - block_off);
                buf[copied..copied + take]
                    .copy_from_slice(&block[block_off..block_off + take]);
                copied += take;
            }
            Ok((
                n,
                OpenFile::File {
                    inode,
                    offset: (offset + n) as u64,
                },
            ))
        }
        OpenFile::Dir { inode, next_entry } => {
            let mut entries = [DirEntry {
                inode: 0,
                file_type: 0,
                name: [0; rustos_fs::reader::MAX_NAME_LEN],
                name_len: 0,
            }; ENTRIES_PER_DIR_BLOCK];
            // By inode, not by path: the fd table holds inode
            // numbers, and re-resolving a path would need the path
            // back (see `list_dir_inode_into`).
            let count =
                rustos_fs::reader::list_dir_inode_into(image, &sb, inode, &mut entries)
                    .map_err(fs_err)?;
            if next_entry >= count {
                return Ok((0, entry));
            }
            let e = entries[next_entry];
            let name = e.name_str();
            let mut line = [0u8; rustos_fs::reader::MAX_NAME_LEN + 2];
            let mut len = name.len();
            line[..len].copy_from_slice(name.as_bytes());
            if e.file_type == FILE_TYPE_DIR {
                line[len] = b'/';
                len += 1;
            }
            line[len] = b'\n';
            len += 1;
            if len > buf.len() {
                return Err(ERR_INVAL);
            }
            buf[..len].copy_from_slice(&line[..len]);
            Ok((
                len,
                OpenFile::Dir {
                    inode,
                    next_entry: next_entry + 1,
                },
            ))
        }
    }
}

/// Open `path` in the installed root fs, or `-ENOENT` when no
/// ramdisk was installed. The disk wins when mounted (Batch 15);
/// the ramdisk is the fallback.
pub fn open_installed(path: &str, flags: u64) -> Result<OpenFile, i64> {
    {
        let mut guard = DISK_FS.lock();
        if let Some(disk) = guard.as_mut() {
            return open_in_disk(&mut disk.fs, path, flags);
        }
    }
    let guard = ROOT_FS.lock();
    match guard.as_deref() {
        Some(image) => open_in(image, path, flags),
        None => Err(ERR_NOENT),
    }
}

/// Read from an open entry in the installed root fs, or `-ENOENT`
/// when no ramdisk was installed. The disk wins when mounted
/// (Batch 15): its cached image is read through the same pure
/// [`read_in`] as the ramdisk's, so directory and file reads are
/// identical on both backends.
pub fn read_installed(
    entry: OpenFile,
    buf: &mut [u8],
) -> Result<(usize, OpenFile), i64> {
    {
        let guard = DISK_FS.lock();
        if let Some(disk) = guard.as_ref() {
            return read_in(disk.fs.image(), entry, buf);
        }
    }
    let guard = ROOT_FS.lock();
    match guard.as_deref() {
        Some(image) => read_in(image, entry, buf),
        None => Err(ERR_NOENT),
    }
}

/// Write `data` at an open entry's offset in the installed disk
/// fs, and flush the dirty blocks to the device before
/// returning — so a `write` that returns success has its bytes
/// on the disk, not just in the cache. Returns the bytes written
/// plus the advanced entry.
///
/// No disk mounted is `-EBADF` (the ramdisk is never writable).
/// A directory entry is `-EISDIR`. A write that would push the
/// file past rustfs's 48 KiB cap is `-EFBIG` and writes nothing;
/// a full partition is `-ENOSPC`. A flush failure is `-EIO` —
/// the bytes are in the cached image but not on the disk, and
/// the fd's offset is NOT advanced, so a retry re-writes the
/// same bytes at the same offset.
pub fn write_installed(
    entry: OpenFile,
    data: &[u8],
) -> Result<(usize, OpenFile), i64> {
    let mut guard = DISK_FS.lock();
    let Some(disk) = guard.as_mut() else {
        return Err(ERR_BADF);
    };
    write_to_disk(disk, entry, data)
}

/// Write `data` at an open entry's offset in a mounted
/// [`DiskFs`], and flush the dirty blocks to its device before
/// returning (the per-disk half of [`write_installed`], split
/// out so the syscall test fake can drive the same code over
/// its own `DiskFs` without the installed static).
pub(crate) fn write_to_disk(
    disk: &mut DiskFs,
    entry: OpenFile,
    data: &[u8],
) -> Result<(usize, OpenFile), i64> {
    let (n, entry) = write_in_disk(&mut disk.fs, entry, data)?;
    flush_disk(disk)?;
    Ok((n, entry))
}

/// Flush every dirty block of the cached disk image to the
/// device, then flush the device itself (see
/// [`BlockDevice::flush`]: the AHCI FLUSH CACHE). Takes the
/// dirty list out of the fs first, so a failed block does not
/// leave it queued for a second, duplicate write.
fn flush_disk(disk: &mut DiskFs) -> Result<(), i64> {
    let dirty = disk.fs.take_dirty_blocks();
    for block in dirty {
        let start = block as usize * BLOCK_SIZE;
        let bytes = &disk.fs.image()[start..start + BLOCK_SIZE];
        disk.dev
            .write_sectors(disk.first_lba + block as u64 * (BLOCK_SIZE / 512) as u64, bytes)
            .map_err(block_err)?;
    }
    disk.dev.flush().map_err(block_err)?;
    Ok(())
}

/// Open `path` in a disk `Filesystem` with `flags` (Batch 15):
/// the write half of [`open_in`], pure over the fs — no
/// installed state, so host tests drive it directly.
///
/// Read access (`O_RDONLY`) is exactly [`open_in`] over the
/// fs's image. Write access (`O_WRONLY`/`O_RDWR`):
///
/// * a directory is `-EISDIR`, with or without `O_DIRECTORY`;
/// * a missing file is `-ENOENT` without `O_CREAT`, created
///   (parents auto-created) with it;
/// * an existing file is truncated with `O_TRUNC`, and starts
///   at its size with `O_APPEND`, at 0 otherwise;
/// * `O_DIRECTORY` with write access is `-EINVAL` (directories
///   are created by the fs's `mkdir`, not by `open`).
pub fn open_in_disk(fs: &mut Filesystem, path: &str, flags: u64) -> Result<OpenFile, i64> {
    if path.is_empty() {
        return Err(ERR_NOENT);
    }
    let access = flags & 0b11;
    if access == 0 {
        return open_in(fs.image(), path, flags);
    }
    let want_dir = flags & O_DIRECTORY as u64 != 0;
    if want_dir {
        return Err(ERR_INVAL);
    }
    // No cwd yet: a relative path resolves against `/`.
    let owned: String;
    let norm: &str = if path.starts_with('/') {
        path
    } else {
        owned = format!("/{}", path);
        &owned
    };
    let trailing_slash = norm.len() > 1 && norm.ends_with('/');
    if trailing_slash {
        return Err(ERR_NOTDIR);
    }
    let image = fs.image();
    let sb = Superblock::parse(image).map_err(fs_err)?;
    match find_inode(image, &sb, norm) {
        Ok(id) => {
            let inode = read_inode(image, &sb, id).map_err(fs_err)?;
            if inode.file_type == FILE_TYPE_DIR {
                return Err(ERR_ISDIR);
            }
            if inode.file_type != FILE_TYPE_FILE {
                return Err(ERR_NOENT);
            }
            if flags & O_TRUNC as u64 != 0 {
                fs.write_file_inode(id, &[]).map_err(fs_err)?;
            }
            let offset = if flags & O_APPEND as u64 != 0 {
                // Size after a truncate is 0; otherwise the
                // file's current size.
                if flags & O_TRUNC as u64 != 0 {
                    0
                } else {
                    read_inode(fs.image(), &sb, id).map_err(fs_err)?.size
                }
            } else {
                0
            };
            Ok(OpenFile::File { inode: id, offset })
        }
        Err(FsError::NotFound) => {
            if flags & O_CREAT as u64 == 0 {
                return Err(ERR_NOENT);
            }
            let id = fs.create_file(norm).map_err(fs_err)?;
            Ok(OpenFile::File { inode: id, offset: 0 })
        }
        Err(e) => Err(fs_err(e)),
    }
}

/// Write `data` at an open entry's offset in a disk
/// `Filesystem` (Batch 15): read the file's current contents,
/// splice the new bytes in at the offset (zero-filling a gap
/// when the offset is past EOF), and write the whole file back.
/// Pure over the fs — no installed state, no device: the caller
/// ([`write_installed`]) flushes the dirty blocks after.
///
/// A directory entry is `-EISDIR`; a write past the 48 KiB cap
/// is `-EFBIG` and writes nothing.
pub fn write_in_disk(
    fs: &mut Filesystem,
    entry: OpenFile,
    data: &[u8],
) -> Result<(usize, OpenFile), i64> {
    let OpenFile::File { inode, offset } = entry else {
        return Err(ERR_ISDIR);
    };
    let offset = offset as usize;
    let current = fs.read_file_inode(inode).map_err(fs_err)?;
    let end = offset.checked_add(data.len()).ok_or(ERR_FBIG)?;
    if end > rustos_fs::MAX_FILE_SIZE {
        return Err(ERR_FBIG);
    }
    let mut new = current;
    if new.len() < end {
        new.resize(end, 0);
    }
    new[offset..end].copy_from_slice(data);
    fs.write_file_inode(inode, &new).map_err(fs_err)?;
    Ok((
        data.len(),
        OpenFile::File {
            inode,
            offset: end as u64,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustos_fs::Filesystem;
    use rustos_syscall::O_WRONLY;

    /// The Batch 14 seed image: the same four files
    /// `rustos-build` writes into `ramdisk.img`.
    fn seed_image() -> Vec<u8> {
        let mut fs = Filesystem::create_mb(1).unwrap();
        fs.write_file("/hello.txt", b"Hello from RustOS!\n").unwrap();
        fs.write_file(
            "/README.txt",
            b"RustOS 0.1.0\nA tiny operating system written in Rust.\nTry: help, ls, cat /hello.txt, uname\n",
        )
        .unwrap();
        fs.write_file("/etc/motd", b"Welcome to RustOS.\n").unwrap();
        fs.write_file("/etc/hostname", b"rustos\n").unwrap();
        fs.into_image()
    }

    #[test]
    fn seed_image_counts_four_files() {
        let image = seed_image();
        assert_eq!(file_count_in(&image).unwrap(), 4);
        // A bad image is rejected before install, not installed.
        let mut bad = image.clone();
        bad[0] = b'X';
        assert!(matches!(
            file_count_in(&bad),
            Err(FsError::InvalidMagic)
        ));
        // The ramdisk image is exactly the 1 MiB the build writes.
        assert_eq!(image.len(), 1024 * 1024);
    }

    #[test]
    fn open_resolves_files_dirs_and_relative_paths() {
        let image = seed_image();
        assert_eq!(
            open_in(&image, "/hello.txt", 0),
            Ok(OpenFile::File { inode: 1, offset: 0 })
        );
        assert_eq!(
            open_in(&image, "/etc", O_DIRECTORY as u64),
            Ok(OpenFile::Dir { inode: 3, next_entry: 0 })
        );
        assert_eq!(
            open_in(&image, "/", O_DIRECTORY as u64),
            Ok(OpenFile::Dir { inode: 0, next_entry: 0 })
        );
        // No cwd yet: relative paths resolve against `/`.
        assert_eq!(
            open_in(&image, "hello.txt", 0),
            Ok(OpenFile::File { inode: 1, offset: 0 })
        );
        assert_eq!(
            open_in(&image, "/etc/", O_DIRECTORY as u64),
            Ok(OpenFile::Dir { inode: 3, next_entry: 0 })
        );
        // `.` segments are skipped by the reader.
        assert_eq!(
            open_in(&image, "/./hello.txt", 0),
            Ok(OpenFile::File { inode: 1, offset: 0 })
        );
    }

    #[test]
    fn open_reports_the_right_errno_for_each_mistake() {
        let image = seed_image();
        assert_eq!(open_in(&image, "/nope.txt", 0), Err(ERR_NOENT));
        assert_eq!(open_in(&image, "", 0), Err(ERR_NOENT));
        // A directory without O_DIRECTORY is -EISDIR; a file with
        // it (or a trailing slash) is -ENOTDIR.
        assert_eq!(open_in(&image, "/etc", 0), Err(ERR_ISDIR));
        assert_eq!(open_in(&image, "/", 0), Err(ERR_ISDIR));
        assert_eq!(
            open_in(&image, "/hello.txt", O_DIRECTORY as u64),
            Err(ERR_NOTDIR)
        );
        assert_eq!(open_in(&image, "/hello.txt/", 0), Err(ERR_NOTDIR));
        // `..` escapes are rejected; write access is rejected on a
        // read-only fs.
        assert_eq!(open_in(&image, "/etc/../hello.txt", 0), Err(ERR_INVAL));
        assert_eq!(open_in(&image, "/hello.txt", 1), Err(ERR_INVAL));
        assert_eq!(open_in(&image, "/hello.txt", 2), Err(ERR_INVAL));
    }

    #[test]
    fn file_read_streams_in_chunks_and_hits_eof() {
        let image = seed_image();
        let entry = open_in(&image, "/hello.txt", 0).unwrap();
        // "Hello from RustOS!\n" is 19 bytes: 8 + 8 + 3, then EOF.
        let mut buf = [0u8; 8];
        let (n, entry) = read_in(&image, entry, &mut buf).unwrap();
        assert_eq!(n, 8);
        assert_eq!(&buf, b"Hello fr");
        let (n, entry) = read_in(&image, entry, &mut buf).unwrap();
        assert_eq!(n, 8);
        assert_eq!(&buf, b"om RustO");
        let (n, entry) = read_in(&image, entry, &mut buf).unwrap();
        assert_eq!(n, 3);
        assert_eq!(&buf[..3], b"S!\n");
        let (n, entry) = read_in(&image, entry, &mut buf).unwrap();
        assert_eq!(n, 0);
        assert_eq!(entry, OpenFile::File { inode: 1, offset: 19 });
        // A read past EOF stays at EOF; a zero-length read is 0.
        let (n, _) = read_in(&image, entry, &mut buf).unwrap();
        assert_eq!(n, 0);
        let (n, _) = read_in(&image, entry, &mut []).unwrap();
        assert_eq!(n, 0);
    }

    #[test]
    fn dir_read_yields_one_line_per_call_then_eof() {
        let image = seed_image();
        let entry = open_in(&image, "/etc", O_DIRECTORY as u64).unwrap();
        let mut buf = [0u8; 64];
        // Creation order inside /etc: motd, then hostname.
        let (n, entry) = read_in(&image, entry, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"motd\n");
        let (n, entry) = read_in(&image, entry, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"hostname\n");
        let (n, _) = read_in(&image, entry, &mut buf).unwrap();
        assert_eq!(n, 0);
        // A buffer too small for one line is -EINVAL and the entry
        // stays queued: the next read with a real buffer gets it.
        let entry = open_in(&image, "/", O_DIRECTORY as u64).unwrap();
        let mut tiny = [0u8; 4];
        assert_eq!(read_in(&image, entry, &mut tiny), Err(ERR_INVAL));
        let (n, _) = read_in(&image, entry, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"hello.txt\n");
    }

    #[test]
    fn install_then_open_installed() {
        // The only test that touches the installed static: install
        // the seed image and prove the installed wrappers see it.
        let image = seed_image();
        assert_eq!(install_ramdisk(&image).unwrap(), 4);
        assert_eq!(
            open_installed("/hello.txt", 0),
            Ok(OpenFile::File { inode: 1, offset: 0 })
        );
        let entry = open_installed("/etc", O_DIRECTORY as u64).unwrap();
        let mut buf = [0u8; 64];
        let (n, _) = read_installed(entry, &mut buf).unwrap();
        assert_eq!(&buf[..n], b"motd\n");
    }

    /// The Batch 15 disk seed: an 8 MiB partition image, the same
    /// five files `rustos-build` writes into `rustfs.img`.
    fn seed_disk() -> Filesystem {
        let mut fs = Filesystem::create_mb(8).unwrap();
        fs.write_file("/hello.txt", b"Hello from RustOS!\n").unwrap();
        fs.write_file(
            "/README.txt",
            b"RustOS 0.1.0\nA tiny operating system written in Rust.\nTry: help, ls, cat /hello.txt, uname\n",
        )
        .unwrap();
        fs.write_file("/etc/motd", b"Welcome to RustOS.\n").unwrap();
        fs.write_file("/etc/hostname", b"rustos\n").unwrap();
        fs.write_file(
            "/disk.txt",
            b"This file lives on the disk partition.\nWrites here persist across reboots.\n",
        )
        .unwrap();
        fs
    }

    /// A sector device whose backing store the test keeps a handle
    /// to: the `DiskFs` owns the boxed device, the test owns the
    /// `Arc`, so the flush can be asserted byte-for-byte after.
    struct SharedDevice {
        backing: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
        sectors: u64,
    }

    impl BlockDevice for SharedDevice {
        fn sector_size(&self) -> usize {
            512
        }

        fn read_sectors(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), BlockError> {
            let data = self.backing.lock().unwrap();
            let start = lba as usize * 512;
            buf.copy_from_slice(&data[start..start + buf.len()]);
            Ok(())
        }

        fn write_sectors(&mut self, lba: u64, buf: &[u8]) -> Result<(), BlockError> {
            let mut data = self.backing.lock().unwrap();
            let start = lba as usize * 512;
            data[start..start + buf.len()].copy_from_slice(buf);
            Ok(())
        }

        fn flush(&mut self) -> Result<(), BlockError> {
            Ok(())
        }

        fn sector_count(&self) -> u64 {
            self.sectors
        }
    }

    fn disk_with_device(first_lba: u64) -> (DiskFs, std::sync::Arc<std::sync::Mutex<Vec<u8>>>) {
        let backing = std::sync::Arc::new(std::sync::Mutex::new(vec![
            0u8;
            16384 * 512
        ]));
        let dev = SharedDevice {
            backing: backing.clone(),
            sectors: 16384,
        };
        let disk = DiskFs {
            fs: seed_disk(),
            dev: Box::new(dev),
            first_lba,
        };
        (disk, backing)
    }

    #[test]
    fn disk_open_creat_trunc_append() {
        // Batch 15: O_CREAT makes a missing file (parents
        // auto-created), O_TRUNC empties an existing one,
        // O_APPEND starts at the file's size.
        let mut fs = seed_disk();
        let entry =
            open_in_disk(&mut fs, "/new.txt", (O_WRONLY | O_CREAT) as u64).unwrap();
        assert!(matches!(entry, OpenFile::File { offset: 0, .. }));
        let (n, _) = write_in_disk(&mut fs, entry, b"hello").unwrap();
        assert_eq!(n, 5);
        assert_eq!(fs.read_file("/new.txt").unwrap(), b"hello");
        // Nested parents are created by the open.
        let entry =
            open_in_disk(&mut fs, "/a/b/c.txt", (O_WRONLY | O_CREAT) as u64).unwrap();
        let (_, _) = write_in_disk(&mut fs, entry, b"deep").unwrap();
        assert_eq!(fs.read_file("/a/b/c.txt").unwrap(), b"deep");
        // O_TRUNC empties, then a plain write starts at 0.
        let entry = open_in_disk(&mut fs, "/new.txt", (O_WRONLY | O_TRUNC) as u64).unwrap();
        assert_eq!(fs.read_file("/new.txt").unwrap(), b"");
        let (_, entry) = write_in_disk(&mut fs, entry, b"ab").unwrap();
        assert_eq!(entry, OpenFile::File { inode: 7, offset: 2 });
        // O_APPEND starts at the size (2) and appends.
        let entry = open_in_disk(&mut fs, "/new.txt", (O_WRONLY | O_APPEND) as u64).unwrap();
        assert_eq!(entry, OpenFile::File { inode: 7, offset: 2 });
        let (_, _) = write_in_disk(&mut fs, entry, b"cd").unwrap();
        assert_eq!(fs.read_file("/new.txt").unwrap(), b"abcd");
        // Read access on the disk is the same open as the ramdisk.
        assert_eq!(
            open_in_disk(&mut fs, "/hello.txt", 0),
            Ok(OpenFile::File { inode: 1, offset: 0 })
        );
        // A read after the writes still sees the seed file, in
        // full (66 bytes — a 128-byte buffer streams it in one
        // call).
        let entry = open_in_disk(&mut fs, "/disk.txt", 0).unwrap();
        let mut buf = [0u8; 128];
        let (n, _) = read_in(fs.image(), entry, &mut buf).unwrap();
        assert_eq!(
            &buf[..n],
            b"This file lives on the disk partition.\nWrites here persist across reboots.\n"
        );
    }

    #[test]
    fn disk_open_and_write_errors() {
        let mut fs = seed_disk();
        // Missing without O_CREAT is -ENOENT; write access on a
        // directory is -EISDIR; O_DIRECTORY with write access is
        // -EINVAL.
        assert_eq!(
            open_in_disk(&mut fs, "/nope.txt", O_WRONLY as u64),
            Err(ERR_NOENT)
        );
        assert_eq!(
            open_in_disk(&mut fs, "/etc", O_WRONLY as u64),
            Err(ERR_ISDIR)
        );
        assert_eq!(
            open_in_disk(&mut fs, "/etc", (O_WRONLY | O_DIRECTORY) as u64),
            Err(ERR_INVAL)
        );
        assert_eq!(
            open_in_disk(&mut fs, "/hello.txt/", O_WRONLY as u64),
            Err(ERR_NOTDIR)
        );
        // A directory entry cannot be written.
        let dir = open_in_disk(&mut fs, "/etc", O_DIRECTORY as u64).unwrap();
        assert_eq!(write_in_disk(&mut fs, dir, b"x"), Err(ERR_ISDIR));
        // Past the 48 KiB cap is -EFBIG and writes nothing.
        let entry =
            open_in_disk(&mut fs, "/big.txt", (O_WRONLY | O_CREAT) as u64).unwrap();
        let big = vec![b'x'; rustos_fs::MAX_FILE_SIZE + 1];
        assert_eq!(write_in_disk(&mut fs, entry, &big), Err(ERR_FBIG));
        assert_eq!(fs.read_file("/big.txt").unwrap(), b"");
        // Exactly at the cap writes fine.
        let entry =
            open_in_disk(&mut fs, "/big.txt", (O_WRONLY | O_CREAT) as u64).unwrap();
        let big = vec![b'x'; rustos_fs::MAX_FILE_SIZE];
        let (n, _) = write_in_disk(&mut fs, entry, &big).unwrap();
        assert_eq!(n, rustos_fs::MAX_FILE_SIZE);
        // One more byte past the cap is -EFBIG.
        let entry = open_in_disk(&mut fs, "/big.txt", (O_WRONLY | O_APPEND) as u64).unwrap();
        assert_eq!(write_in_disk(&mut fs, entry, b"y"), Err(ERR_FBIG));
        assert_eq!(fs.read_file("/big.txt").unwrap().len(), rustos_fs::MAX_FILE_SIZE);
    }

    #[test]
    fn disk_write_flushes_dirty_blocks_to_the_device() {
        // Batch 15: a write mutates the cached image AND lands
        // its dirty blocks on the device, at first_lba + block*8
        // — so a reboot reads the new bytes back. The device is
        // the shared store: the test reads it after the flush.
        let (mut disk, backing) = disk_with_device(100);
        let entry =
            open_in_disk(&mut disk.fs, "/note.txt", (O_WRONLY | O_CREAT | O_TRUNC) as u64)
                .unwrap();
        let (n, entry) = write_in_disk(&mut disk.fs, entry, b"hello rustos").unwrap();
        assert_eq!(n, 12);
        assert_eq!(entry, OpenFile::File { inode: 7, offset: 12 });
        flush_disk(&mut disk).unwrap();
        // The file is readable back through the fs...
        assert_eq!(disk.fs.read_file("/note.txt").unwrap(), b"hello rustos");
        // ...and its bytes are on the device, in the partition at
        // LBA 100: find the data block by reading the file's
        // inode through the reader, then check that block's
        // sector range in the backing store.
        let image = disk.fs.image().to_vec();
        let sb = Superblock::parse(&image).unwrap();
        let id = find_inode(&image, &sb, "/note.txt").unwrap();
        let inode = read_inode(&image, &sb, id).unwrap();
        let block = inode.direct[0] as usize;
        let dev = backing.lock().unwrap();
        let at = 100 * 512 + block * BLOCK_SIZE;
        assert_eq!(&dev[at..at + 12], b"hello rustos");
        // No dirty blocks remain after the flush.
        assert!(disk.fs.dirty_blocks().is_empty());
    }

    #[test]
    fn write_without_a_disk_is_ebadf() {
        // No test installs a disk (the disk tests drive a local
        // `DiskFs`), so the installed write path has no backend:
        // -EBADF, the ramdisk-is-read-only answer.
        let entry = OpenFile::File { inode: 1, offset: 0 };
        assert_eq!(write_installed(entry, b"x"), Err(ERR_BADF));
    }
}
