//! Syscalls into the kernel: vector `0x80`, the `rustos-libc` convention.
//!
//! ## Numbers and registers
//!
//! The syscall numbers are **not** defined here: they are re-exported
//! from `rustos-syscall`, the single source of truth shared with
//! `rustos-libc` and `rustos-process` (Batch 12). Before Batch 12
//! they lived in `rustos-process` and were re-exported from there;
//! the values are unchanged (`read` 0, `write` 1, `open` 2, `close` 3,
//! `yield` 24, `getpid` 39, `spawn` 57, `exit` 60, `wait` 61,
//! `uptime` 1000 — the last is RustOS-private, added in Batch 9
//! for the shell — plus the IPC calls `msg_send` 1001, `msg_recv`
//! 1002, `msg_try_recv` 1003, added in Batch 12, `ping` 1004
//! (Phase 7), and `input_poll` 1005 (Desktop Phase 1). The kernel
//! therefore cannot drift from libc — the numbers come from the
//! same constants the userspace wrappers use.
//!
//! The register convention is libc's, not Linux's `int 0x80` one:
//! `rax` = number, `rdi` = a0, `rsi` = a1, `rdx` = a2, result in `rax`,
//! negative errno on error. (libc's `RealBackend` issues the `syscall`
//! *instruction* with the same registers — the fast entry is
//! [`crate::fast_syscall`]; this module is the `int 0x80` gate
//! into the same dispatcher.)
//!
//! ## The dispatch table (Batch 12)
//!
//! Dispatch is a static table, not a `match`: one row per syscall
//! — `(number, name, handler)` — sorted by number, looked up with
//! [`rustos_syscall::lookup`] (binary search). The table shape and
//! the lookup live in `rustos-syscall`; the handlers live here.
//! A new syscall slots in by adding one row and one handler
//! function; the table's sortedness and its agreement with
//! [`rustos_syscall::ALL_SYSCALLS`] are pinned by tests below, so
//! the kernel cannot drift from the ABI. Both entry paths
//! (`int 0x80` and the `syscall` instruction) call the same
//! [`dispatch`] through [`rustos_syscall_entry`], so a program
//! behaves identically whichever trap it issues.
//!
//! ## The entry path
//!
//! `int 0x80` lands in the [`syscall_entry`] assembly stub (registered
//! as the IDT gate for vector `0x80` in `crate::interrupts`). The stub
//! saves all general-purpose registers, moves the trap's register
//! arguments into the C ABI order, calls [`rustos_syscall_entry`]
//! (the Rust dispatcher below), writes the return value into the
//! saved `rax` slot, restores the registers, and `iretq`s. The stub
//! works for callers in any ring: from ring 0 the CPU pushes only
//! `RFLAGS`/`CS`/`RIP`; from ring 3 it also switches stacks and
//! pushes `SS`/`RSP` — the stub only touches the registers above
//! whatever the CPU pushed.
//!
//! The gate is an **interrupt gate** (interrupts cleared on entry),
//! not a trap gate, even though the task asked for a trap gate: the
//! `yield` path locks the same `SCHEDULER` mutex the timer IRQ takes,
//! and a trap gate would let a timer IRQ land mid-`yield` and spin
//! forever on that lock. With an interrupt gate the syscall runs
//! atomically against IRQs and `iretq` restores `IF` on the way out.
//! Linux's own `int 0x80` gate is an interrupt gate for the same
//! reason. DPL is 3, so userspace can invoke it directly once it
//! exists — but see the ring-3 note below.
//!
//! ## What is implemented (Batch 6)
//!
//! * `write` (1): fd 1 -> serial + VGA, fd 2 -> serial only.
//!   Other fds are `-EBADF`. The whole buffer is written (no short
//!   writes yet); the return is the byte count.
//! * `read` (0): fd 0 -> stdin: serial input (COM1) first, then
//!   the PS/2 key ring (see [`fill_stdin_buffer`]). **Non-blocking**:
//!   it returns the bytes already waiting (up to `len`), or
//!   `-EAGAIN` when both sources are empty — it never blocks, because
//!   there are no tasks to sleep yet. A file fd streams file bytes
//!   (Batch 14 — see the `open` bullet below); any other fd is
//!   `-EBADF`. This deliberately differs from `rustos-process`'s
//!   model dispatch, which returns 0 (EOF) for stdin: the real
//!   kernel has live serial input, so EOF would be a lie.
//! * `uptime` (1000): milliseconds since boot (PIT ticks * 10 at
//!   100 Hz). RustOS-private number — Linux has no uptime syscall
//!   (see `rustos-process`). Added in Batch 9 for the shell's
//!   `uptime` builtin.
//! * `exit` (60): terminates the *current task* with the given
//!   code: the task is marked `Terminated` (never scheduled again)
//!   and the kernel switches to the next Ready task. With no tasks
//!   yet the exiting context *is* the kernel, so there is nowhere
//!   to switch to; the halt is the honest behaviour, not a stub —
//!   and exiting pid 0 (the kernel itself) always halts, even once
//!   tasks exist.
//! * `getpid` (39): returns the running task's real pid — 0 for the
//!   idle task (the kernel itself), 1 for the worker, and so on.
//!   Before any task exists it is 0, as before.
//! * `yield` (24): switches to the next Ready task now (a real
//!   context switch, not just a tick). With no tasks the tick just
//!   counts and returns `Continue`, as before; with nothing else
//!   Ready the caller keeps the CPU with a fresh quantum.
//! * `spawn` (57, Batch 13): starts a program by name — `hello`
//!   or `sh`, resolved against the embedded-program table (see
//!   [`crate::userspace::spawn_program`]) — and returns the new
//!   task's pid. The name is a NUL-terminated user string, read
//!   byte-at-a-time against the mapped user regions (see
//!   [`read_user_cstr`]); `argv` is ignored in v1. Unknown name
//!   is `-ESRCH`; a spawn before the kernel installed its spawn
//!   context is `-ENOSYS`.
//!
//! * `open` (2, Batch 14): `path` (NUL-terminated user string,
//!   up to 256 bytes — see [`read_user_cstr`]) and `flags` —
//!   `O_RDONLY` (0) for a file, `O_DIRECTORY` for a directory.
//!   Resolves the path in the installed ramdisk root fs (see
//!   [`crate::fs`]): unknown path is `-ENOENT`, a directory
//!   opened without `O_DIRECTORY` is `-EISDIR`, a file opened
//!   with it is `-ENOTDIR`, write access is `-EINVAL` (the fs is
//!   read-only), and a full fd table is `-EMFILE`. Returns the new
//!   fd (>= 3; 0/1/2 stay stdio). No ramdisk installed is
//!   `-ENOENT`.
//! * `read` (0, Batch 14): fd 0 is stdin as before; a file fd
//!   streams bytes from the fd's offset (advancing it, 0 at EOF),
//!   and a directory fd returns one entry line per call
//!   (`"name\n"` / `"name/\n"`, 0 at EOF, `-EINVAL` when the
//!   buffer cannot hold one line). Any other fd is `-EBADF`.
//! * `close` (3, Batch 14): frees the fd in the calling task's
//!   table. Closing stdio or an unopened fd is `-EBADF`.
//! * `wait` (61) returns `-ENOSYS`: no process reaping — init
//!   supervises through the mailbox instead (see
//!   [`crate::interrupts::notify_init_of_exit`]).
//!
//! ## IPC (Batch 12)
//!
//! * `msg_send` (1001): `dst_pid`, `buf`, `len` — copy a message
//!   into another task's mailbox ([`crate::ipc`]). Unknown/dead pid
//!   is `-ESRCH`, a full mailbox is `-EAGAIN`, an empty or over-long
//!   message is `-EINVAL` (checked before the buffer is read). A
//!   successful send wakes a receiver blocked on IPC for that pid.
//! * `msg_recv` (1002): `buf`, `len` — block until a message
//!   arrives in the caller's mailbox, then copy it out whole.
//!   The handler loops: `try_recv`, and on empty it parks the
//!   task (`Blocked` on IPC, reason 3) and switches away; the
//!   sender's wake reschedules it and the loop re-checks. A buffer
//!   smaller than the queued message is `-EINVAL` and the message
//!   stays queued — the handler never blocks on that error.
//! * `msg_try_recv` (1003): like `msg_recv`, but returns `-EAGAIN`
//!   at once when the mailbox is empty instead of blocking.
//!
//! * `input_poll` (1005, Desktop Phase 1): `buf`, `len` — copy one
//!   queued input event into `buf` (at least one [`InputEvent`],
//!   12 bytes) and return 1, or `-EAGAIN` when the queue is empty.
//!   Non-blocking, like `msg_try_recv`: the consumer polls and
//!   yields on empty. A buffer shorter than one event is `-EINVAL`,
//!   a bad pointer `-EFAULT`. Desktop Phase 3 routes the queue:
//!   keyboard events go only to the focused pid (or any poller
//!   while no focus is set, never to the compositor), mouse
//!   events only to the takeover pid once one exists — a caller
//!   whose pid does not match the head event's destination gets
//!   `-EAGAIN` without consuming it (see
//!   [`crate::arch::riscv64::virtio_input::is_deliverable`]).
//!
//! * `focus_set` (1011, Desktop Phase 3): `pid` — set the
//!   keyboard-focus pid (see [`SyscallDevices::focus_set`]): 0 on
//!   success, `-ESRCH` for an unknown pid. `pid == 0` clears the
//!   focus (back to legacy any-poller keyboard delivery).
//!
//! * `task_list` (1012, Desktop Phase 3): `buf`, `len` — fill
//!   `buf` with [`TaskInfo`] entries (one per live userspace
//!   task, pid order, up to `len / TASK_INFO_LEN` entries) and
//!   return how many were written. A buffer holding no whole
//!   entry returns 0, never an error (see
//!   [`SyscallDevices::task_list`]).
//!
//! * `fb_takeover` (1006, Desktop Phase 2): no args — register the
//!   caller as the compositor (see [`SyscallDevices::fb_takeover`]).
//!   Only one compositor at a time (`-EBUSY` for a second caller);
//!   after takeover the kernel stops mirroring prints to the
//!   display and only the compositor may `fb_blit` /
//!   `surface_read`.
//! * `fb_blit` (1007, Desktop Phase 2): `buf`, `len`,
//!   `packed_rect` — copy a Bgr rect into the kernel framebuffer
//!   and flush it (see [`SyscallDevices::fb_blit`]). Compositor-
//!   only (`-EPERM`); a short buffer, an out-of-screen rect, or
//!   an oversize rect is `-EINVAL`.
//! * `surface_submit` (1008, Desktop Phase 2): `id`,
//!   `packed_geom`, `buf` — submit pixels into the kernel surface
//!   relay pool (see [`SyscallDevices::surface_submit`]). `id == 0`
//!   allocates and returns the new id; `id != 0` updates the
//!   caller's own surface. Oversize is `-EFBIG`, a full pool is
//!   `-ENOSPC`.
//! * `surface_destroy` (1009, Desktop Phase 2): `id` — destroy the
//!   caller's own surface (`-ESRCH` unknown, `-EPERM` not yours).
//! * `surface_read` (1010, Desktop Phase 2): `id`, `buf`, `len` —
//!   compositor-only read of one surface's header plus pixels
//!   (see [`SyscallDevices::surface_read`]). A zero-length call
//!   probes for the total size; a short buffer is `-EINVAL`.
//!
//! Pointer validation: a null buffer is `-EFAULT`, a length over 1
//! MiB is `-EINVAL`, and — since Batch 8 — a buffer from a ring-3
//! caller is checked against the mapped user regions (see
//! [`crate::userspace::is_user_buffer`]): a userspace program that
//! passes an address outside its own mapped segments, stack, or
//! heap gets `-EFAULT`, not a kernel `#PF` (the dispatcher would
//! fault in ring 0 dereferencing it, and a ring-0 fault halts the
//! whole kernel). Kernel callers (the self-test, the worker) pass
//! kernel pointers, which are never checked this way.
//!
//! ## Ring 3 (Batch 8 — done)
//!
//! The gate's DPL is 3, and a `int 0x80` from ring 3 now works: the
//! CPU switches to the kernel stack from `TSS.rsp[0]` on a
//! privilege change, and `rsp[0]` is set to the running task's
//! kernel stack top on every switch (see
//! `crate::interrupts::set_kernel_stack_for`). The stub works for
//! callers in any ring (see the entry-path note above), and the
//! dispatcher validates user buffers as described above.
//!
//! The `syscall` instruction is wired since Batch 11 (see
//! [`crate::fast_syscall`]): the MSR entry (`EFER.SCE`, `LSTAR`,
//! `STAR`, `SFMASK`) plus a `swapgs` stack switch is programmed
//! at boot, and `rustos-libc`'s `RealBackend` is the default
//! backend now. `int 0x80` stays as the fallback: the gate is
//! still DPL 3, the dispatcher is shared, and the boot self-test
//! exercises both paths (the `int 0x80` results directly, the
//! fast path by reading its MSRs back — a `syscall` issued from
//! ring 0 would `sysret` back into ring 3, so kernel code must
//! never issue it).

use rustos_syscall::lookup;
/// The x86 page-table address type — the shared dispatcher core
/// above never touches it; only the x86 entry tail below
/// (`syscall_entry_addr`) does.
#[cfg(target_arch = "x86_64")]
use x86_64::VirtAddr;

/// The syscall trap vector: `int 0x80` (x86_64 only — riscv64
/// traps with `ecall` instead).
#[cfg(target_arch = "x86_64")]
pub const SYSCALL_VECTOR: u8 = 0x80;

/// Syscall numbers, errnos, and names, re-exported from
/// `rustos-syscall` (the single source of truth, Batch 12) so
/// they can never drift from `rustos-libc`.
pub use rustos_syscall::{
    syscall_name, unpack_blit_rect, unpack_surface_geom, InputEvent, ERR_AGAIN, ERR_BADF,
    ERR_BUSY, ERR_FAULT, ERR_FBIG, ERR_HOSTUNREACH, ERR_INVAL, ERR_IO, ERR_ISDIR, ERR_MFILE,
    ERR_NOENT, ERR_NOMEM, ERR_NOSPC, ERR_NOSYS, ERR_NOTDIR, ERR_PERM, ERR_SRCH, ERR_TIMEDOUT, FB_BLIT_MAX_PIXELS,
    FD_STDERR, FD_STDIN, FD_STDOUT, INPUT_EVENT_LEN, MAX_SURFACE_H, MAX_SURFACE_W, O_CREAT,
    O_DIRECTORY, O_TRUNC, O_WRONLY, SYS_CLOSE, SYS_EXIT, SYS_FB_BLIT, SYS_FB_TAKEOVER, SYS_FOCUS_SET, SYS_GETPID,
    SYS_INPUT_POLL, SYS_MSG_RECV, SYS_MSG_SEND, SYS_MSG_TRY_RECV, SYS_OPEN, SYS_PING, SYS_READ,
    SYS_SPAWN, SYS_SURFACE_DESTROY, SYS_SURFACE_READ, SYS_SURFACE_SUBMIT, SYS_TASK_LIST, SYS_UPTIME, SYS_WAIT,
    SYS_WRITE, SYS_YIELD, SURFACE_HEADER_LEN, TASK_INFO_LEN, TaskInfo,
};
/// What a syscall did, re-exported from `rustos-syscall`:
/// `Returned` carries the value that goes back in the caller's
/// `rax`, `Exited` means the calling context is finished and must
/// never be returned to, `Blocked` means the caller must sleep
/// until the waited-on event happens. No kernel handler returns
/// `Blocked` — `msg_recv` blocks inside its handler (see
/// [`handle_msg_recv`]) and never surfaces it — but the outcome
/// type is shared with the process model, which returns it for
/// `wait` on a live child. The entry treats it as impossible.
pub use rustos_syscall::SyscallOutcome;

/// Maximum buffer length for `read`/`write`. Larger is `-EINVAL`
/// (same 1 MiB cap as `rustos-process`'s model dispatch).
pub const MAX_SYSCALL_LEN: usize = 1 << 20;

/// Pid of the kernel itself (the idle process in the process table).
/// `getpid` returns this until the first user process exists.
pub const KERNEL_PID: u32 = 0;

/// The devices a syscall touches, behind a trait so the dispatcher
/// is host-testable: the real kernel uses [`KernelDevices`], the
/// tests use a fake.
pub trait SyscallDevices {
    /// Write `bytes` to stdout (fd 1); returns bytes written.
    fn write_stdout(&mut self, bytes: &[u8]) -> usize;
    /// Write `bytes` to stderr (fd 2); returns bytes written.
    fn write_stderr(&mut self, bytes: &[u8]) -> usize;
    /// Read up to `buf.len()` bytes from stdin (fd 0), non-blocking:
    /// `Ok(n)` with `n` bytes read, or `Err(-EAGAIN)` when nothing is
    /// waiting. Never blocks.
    fn read_stdin(&mut self, buf: &mut [u8]) -> Result<usize, i64>;
    /// Milliseconds since boot (PIT ticks * 10 at 100 Hz).
    fn uptime_ms(&self) -> u64;
    /// Pid of the calling context.
    fn current_pid(&self) -> u32;
    /// True when the calling context is a ring-3 (userspace) task:
    /// its buffers are user pointers and must be validated against
    /// the mapped user regions (see [`checked_buf`]). False for
    /// kernel callers, whose buffers are kernel pointers.
    fn is_user_caller(&self) -> bool;
    /// Voluntary yield: switch to the next Ready task now. May not
    /// return until the task is scheduled again (the switch jumps
    /// away and the caller resumes later, in the new task's wake).
    /// With no tasks, or nothing else Ready, just returns.
    fn yield_now(&mut self);
    /// Send `msg` to `dst_pid`'s mailbox. `Ok(n)` is the bytes
    /// queued; `Err(-ESRCH)` unknown/dead pid, `Err(-EAGAIN)`
    /// full mailbox, `Err(-EINVAL)` empty or over-long message.
    /// A successful send wakes a receiver blocked on IPC for
    /// that pid ([`crate::ipc::send`]).
    fn ipc_send(&mut self, dst_pid: u32, msg: &[u8]) -> Result<usize, i64>;
    /// Copy the oldest message out of the caller's mailbox into
    /// `buf`. `Ok(n)` is the byte count; `Err(-EAGAIN)` empty
    /// mailbox, `Err(-EINVAL)` buffer too small (the message
    /// stays queued), `Err(-ESRCH)` no mailbox.
    fn ipc_try_recv(&mut self, buf: &mut [u8]) -> Result<usize, i64>;
    /// Park the current task on IPC and switch away; returns when
    /// the task is woken and rescheduled (a message is then
    /// queued, or the handler must check again). With no tasks,
    /// or nothing else Ready, just returns.
    fn ipc_block_and_switch(&mut self);
    /// Spawn a program by name (`hello` or `sh`, Batch 13):
    /// `Ok(pid)` is the new task's pid; `Err(-ESRCH)` unknown
    /// name, `Err(-ENOSYS)` spawn context not installed,
    /// `Err(-EINVAL)` bad ELF, `Err(-ENOMEM)` map/frame failure.
    /// `argv` is ignored in v1 — programs receive no arguments.
    fn spawn(&mut self, name: &str) -> Result<u32, i64>;
    /// Open `path` in the installed root fs (Batch 14, Batch 15):
    /// the disk when mounted, the ramdisk otherwise. `Ok(fd)` is
    /// the new fd (>= 3) in the calling task's table;
    /// `Err(-ENOENT)` unknown path or no fs installed,
    /// `Err(-EISDIR)` a directory opened without `O_DIRECTORY`,
    /// `Err(-ENOTDIR)` a file opened with it, `Err(-EINVAL)`
    /// a bad path (or a directory opened for writing on the
    /// disk), `Err(-EMFILE)` the task's fd table is full. On the
    /// disk, `O_CREAT` creates a missing file, `O_TRUNC`
    /// empties an existing one, `O_APPEND` starts at its size.
    fn fs_open(&mut self, path: &str, flags: u64) -> Result<u64, i64>;
    /// Read up to `buf.len()` bytes from the calling task's fd
    /// `fd` (Batch 14): file bytes at the fd's offset (advancing
    /// it), or one directory entry line per call. `Ok(n)` is the
    /// byte count, 0 at EOF; `Err(-EBADF)` unknown fd,
    /// `Err(-EINVAL)` a directory line bigger than the buffer.
    /// Never blocks — the reads are memory copies.
    fn fs_read(&mut self, fd: u64, buf: &mut [u8]) -> Result<usize, i64>;
    /// Write `buf.len()` bytes at the calling task's fd `fd`'s
    /// offset (Batch 15): disk fds only — the ramdisk is
    /// read-only. `Ok(n)` is the bytes written and the fd's
    /// offset advances; the bytes are flushed to the disk before
    /// this returns. `Err(-EBADF)` unknown fd, or no disk
    /// mounted (a ramdisk fd, or any fd on a ramdisk-only boot),
    /// `Err(-EISDIR)` a directory fd, `Err(-EFBIG)` the write
    /// would push the file past rustfs's 48 KiB cap,
    /// `Err(-ENOSPC)` the partition is full, `Err(-EIO)` the
    /// flush failed. Never blocks — the write is a memory splice
    /// plus a synchronous flush.
    fn fs_write(&mut self, fd: u64, buf: &[u8]) -> Result<usize, i64>;
    /// Close `fd` in the calling task's table (Batch 14): `Ok(())`
    /// frees the slot; `Err(-EBADF)` stdio or an unopened fd.
    fn fs_close(&mut self, fd: u64) -> Result<(), i64>;
    /// Ping `target` (four octets packed big-endian, Phase 7):
    /// `Ok(ms)` is the ICMP echo round-trip in milliseconds;
    /// `Err(-ENOSYS)` no network device (the default — x86 has
    /// none, and riscv before `init_net` runs), `Err(-EHOSTUNREACH)`
    /// the ARP request was never answered, `Err(-ETIMEDOUT)` the
    /// echo request was never answered, `Err(-EIO)` a transmit
    /// failure. The default body is `-ENOSYS`, so backends
    /// without a network compile unchanged.
    fn ping(&mut self, target_ip: u32) -> Result<u64, i64> {
        let _ = target_ip;
        Err(ERR_NOSYS)
    }
    /// Poll one queued input event (Desktop Phase 1): copy the
    /// oldest queued event into the first [`INPUT_EVENT_LEN`]
    /// bytes of `buf` and return `Ok(1)` (one event delivered —
    /// the return counts events, not bytes, so the caller knows
    /// exactly one event landed); `Err(-EAGAIN)` when the queue
    /// is empty. The default body is `-ENOSYS`, so backends
    /// without input devices (x86, which has no virtio-input)
    /// compile unchanged. `buf` is at least [`INPUT_EVENT_LEN`]
    /// bytes — the handler checks that before calling.
    fn input_try_poll(&mut self, buf: &mut [u8]) -> Result<usize, i64> {
        let _ = buf;
        Err(ERR_NOSYS)
    }
    /// Register the caller as the compositor (Desktop Phase 2):
    /// after this the kernel stops mirroring console prints to
    /// the display, and only this task may `fb_blit` /
    /// `surface_read`. `Ok(0)` on success (including an
    /// idempotent re-takeover); `Err(-EBUSY)` when another task
    /// already holds it. The default body is `-ENOSYS`, so
    /// backends without a display (x86, which has no virtio-gpu
    /// takeover) compile unchanged.
    fn fb_takeover(&mut self) -> Result<u64, i64> {
        Err(ERR_NOSYS)
    }
    /// Copy `pixels` (exactly `w*h*4` Bgr bytes, row-major,
    /// caller stride == `w`) into the kernel framebuffer at
    /// (`x`, `y`) and flush that rect (Desktop Phase 2).
    /// `Ok(0)` on success; `Err(-EPERM)` when the caller is not
    /// the registered compositor, `Err(-EINVAL)` for an
    /// out-of-screen rect, `Err(-ENOSYS)` with no display. The
    /// default body is `-ENOSYS`, so backends without a display
    /// compile unchanged. The handler validated the buffer and
    /// the geometry before calling.
    fn fb_blit(&mut self, pixels: &[u8], x: u32, y: u32, w: u32, h: u32) -> Result<u64, i64> {
        let _ = (pixels, x, y, w, h);
        Err(ERR_NOSYS)
    }
    /// Submit pixels into the kernel surface relay pool
    /// (Desktop Phase 2): `id == 0` allocates a new surface and
    /// returns its id; `id != 0` updates the caller's OWN
    /// surface. `pixels` is exactly `w*h*4` Bgr bytes (the
    /// handler validated the length). `Err(-EFBIG)` for oversize
    /// geometry, `Err(-ENOSPC)` for a full pool, `Err(-EPERM)`
    /// for another task's id, `Err(-ESRCH)` for an unknown id.
    /// The default body is `-ENOSYS`, so backends without a pool
    /// compile unchanged.
    fn surface_submit(
        &mut self,
        id: u64,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        z: u32,
        pixels: &[u8],
    ) -> Result<u64, i64> {
        let _ = (id, x, y, w, h, z, pixels);
        Err(ERR_NOSYS)
    }
    /// Destroy the caller's own surface (Desktop Phase 2):
    /// `Ok(0)` on success; `Err(-ESRCH)` unknown id,
    /// `Err(-EPERM)` not yours. The default body is `-ENOSYS`,
    /// so backends without a pool compile unchanged.
    fn surface_destroy(&mut self, id: u64) -> Result<u64, i64> {
        let _ = id;
        Err(ERR_NOSYS)
    }
    /// Copy one surface's header plus pixels into `buf`
    /// (Desktop Phase 2): `Ok(n)` is the bytes written, or —
    /// when `buf` is empty (the probe) — the total bytes the
    /// surface needs. Compositor-only: `Err(-EPERM)` otherwise.
    /// `Err(-ESRCH)` unknown id, `Err(-EINVAL)` short buffer.
    /// The default body is `-ENOSYS`, so backends without a pool
    /// compile unchanged.
    fn surface_read(&mut self, id: u64, buf: &mut [u8]) -> Result<usize, i64> {
        let _ = (id, buf);
        Err(ERR_NOSYS)
    }
    /// Set the keyboard-focus pid (Desktop Phase 3): after this,
    /// keyboard events from `input_poll` go ONLY to `pid` — any
    /// other caller gets `-EAGAIN` without consuming the event
    /// (the ring supports peek/conditional-consume). `pid == 0`
    /// clears the focus (back to the legacy Phase 1 behaviour:
    /// any poller gets keyboard events). `Ok(())` on success;
    /// `Err(-ESRCH)` for an unknown (or dead) pid. The default
    /// body is `-ENOSYS`, so backends without input routing
    /// (x86, which has no virtio-input) compile unchanged.
    fn focus_set(&mut self, pid: u64) -> Result<(), i64> {
        let _ = pid;
        Err(ERR_NOSYS)
    }
    /// Fill `buf` with [`TaskInfo`] entries (Desktop Phase 3):
    /// one per live userspace task, in pid order, up to
    /// `buf.len() / TASK_INFO_LEN` entries. `Ok(n)` is how many
    /// entries were written; a buffer holding no whole entry
    /// returns `Ok(0)`, never an error. Kernel tasks (idle,
    /// workers) are not listed. The default body is `-ENOSYS`,
    /// so backends without a task table (x86) compile unchanged.
    fn task_list(&mut self, buf: &mut [u8]) -> Result<usize, i64> {
        let _ = buf;
        Err(ERR_NOSYS)
    }
}

/// Fill `buf` from the two stdin sources, in order: serial bytes
/// first (the live path — QEMU `-serial stdio` delivers keystrokes
/// to COM1), then decoded PS/2 key-ring characters (the path when
/// the machine has a display). Pure over its sources, so host tests
/// can drive it with a fake serial closure and a peekable char
/// iterator; the real kernel passes `try_read_byte` and the key
/// ring's [`crate::interrupts::KeyCharIter`].
///
/// Returns `Ok(n)` with `n` bytes filled (at least 1), or
/// `Err(-EAGAIN)` when both sources are empty. Never blocks. A
/// multi-byte PS/2 character is only taken when its whole UTF-8
/// encoding fits — the key source is peeked, never consumed
/// speculatively, so a character that does not fit stays queued for
/// the next call instead of being dropped half-written.
pub fn fill_stdin_buffer<I>(
    buf: &mut [u8],
    mut serial_byte: impl FnMut() -> Option<u8>,
    key_chars: &mut core::iter::Peekable<I>,
) -> Result<usize, i64>
where
    I: Iterator<Item = char>,
{
    let mut n = 0;
    for slot in buf.iter_mut() {
        match serial_byte() {
            Some(b) => {
                *slot = b;
                n += 1;
            }
            None => break,
        }
    }
    // Serial empty (or the buffer full): top up from the key ring.
    while n < buf.len() {
        let Some(&ch) = key_chars.peek() else { break };
        let mut tmp = [0u8; 4];
        let encoded = ch.encode_utf8(&mut tmp);
        if n + encoded.len() > buf.len() {
            break;
        }
        key_chars.next();
        buf[n..n + encoded.len()].copy_from_slice(encoded.as_bytes());
        n += encoded.len();
    }
    if n == 0 {
        Err(ERR_AGAIN)
    } else {
        Ok(n)
    }
}

/// Validate a syscall length: over the cap is `-EINVAL`.
fn checked_len(len: u64) -> Result<usize, i64> {
    if len > MAX_SYSCALL_LEN as u64 {
        Err(ERR_INVAL)
    } else {
        Ok(len as usize)
    }
}

/// Validate a syscall input pointer: null is `-EFAULT`; for a
/// ring-3 caller (`user` is true) the buffer must also lie wholly
/// inside one mapped user region (see
/// [`crate::userspace::is_user_buffer`]) — otherwise `-EFAULT`,
/// before anything is dereferenced. Kernel callers pass kernel
/// pointers, which are never region-checked.
fn checked_buf(ptr: u64, len: usize, user: bool) -> Result<&'static [u8], i64> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr == 0 {
        return Err(ERR_FAULT);
    }
    if user && !crate::userspace::is_user_buffer(ptr, len) {
        return Err(ERR_FAULT);
    }
    Ok(unsafe { core::slice::from_raw_parts(ptr as *const u8, len) })
}

/// Validate a syscall output pointer: null is `-EFAULT`; for a
/// ring-3 caller the buffer must also lie inside a mapped user
/// region (same rule as [`checked_buf`]).
fn checked_buf_mut(ptr: u64, len: usize, user: bool) -> Result<&'static mut [u8], i64> {
    if len == 0 {
        return Ok(&mut []);
    }
    if ptr == 0 {
        return Err(ERR_FAULT);
    }
    if user && !crate::userspace::is_user_buffer(ptr, len) {
        return Err(ERR_FAULT);
    }
    Ok(unsafe { core::slice::from_raw_parts_mut(ptr as *mut u8, len) })
}

/// Dispatch one syscall: `number` with register arguments `a0`, `a1`,
/// `a2`, all effects through `devices`. Pure except for the device
/// calls, so host tests drive it with a fake device set.
///
/// The lookup is [`rustos_syscall::lookup`] over
/// [`DISPATCH_TABLE`]: an unknown number is `-ENOSYS`, never a
/// fault. `devices` is a trait object (`&mut dyn`) so the table
/// holds one handler type for the real kernel and the host fakes.
///
/// Return-value convention: `Returned(n)` with `n >= 0` on success,
/// `Returned(-errno)` on error, `Exited(code)` for `exit`.
pub fn dispatch(
    number: u64,
    a0: u64,
    a1: u64,
    a2: u64,
    devices: &mut dyn SyscallDevices,
) -> SyscallOutcome {
    match lookup(DISPATCH_TABLE, number) {
        Some(handler) => handler(a0, a1, a2, devices),
        None => SyscallOutcome::Returned(ERR_NOSYS),
    }
}

/// One handler in the dispatch table: the syscall's register
/// arguments (`a0`, `a1`, `a2`) plus the devices it acts through.
/// Written as a higher-ranked fn pointer (see the table doc below)
/// rather than `SyscallHandler<dyn SyscallDevices>`: a bare `dyn`
/// in a fn pointer defaults to `+ 'static`, but a handler fn's
/// `&mut dyn SyscallDevices` argument carries the reference's own
/// lifetime, and the two do not coerce.
pub type DispatchHandler =
    for<'a> fn(u64, u64, u64, &'a mut (dyn SyscallDevices + 'a)) -> SyscallOutcome;

/// The dispatch table: one row per syscall — `(number, name,
/// handler)` — sorted by number for [`rustos_syscall::lookup`]'s
/// binary search. A new syscall slots in as one row here and one
/// handler below; the tests pin that the rows agree with
/// [`rustos_syscall::ALL_SYSCALLS`] (same numbers, same names, same
/// order), so the kernel cannot drift from the ABI.
pub static DISPATCH_TABLE: &[(u64, &str, DispatchHandler)] = &[
    (SYS_READ, "read", handle_read),
    (SYS_WRITE, "write", handle_write),
    (SYS_OPEN, "open", handle_open),
    (SYS_CLOSE, "close", handle_close),
    (SYS_YIELD, "yield", handle_yield),
    (SYS_GETPID, "getpid", handle_getpid),
    (SYS_SPAWN, "spawn", handle_spawn),
    (SYS_EXIT, "exit", handle_exit),
    (SYS_WAIT, "wait", handle_unimplemented),
    (SYS_UPTIME, "uptime", handle_uptime),
    (SYS_MSG_SEND, "msg_send", handle_msg_send),
    (SYS_MSG_RECV, "msg_recv", handle_msg_recv),
    (SYS_MSG_TRY_RECV, "msg_try_recv", handle_msg_try_recv),
    (SYS_PING, "ping", handle_ping),
    (SYS_INPUT_POLL, "input_poll", handle_input_poll),
    (SYS_FB_TAKEOVER, "fb_takeover", handle_fb_takeover),
    (SYS_FB_BLIT, "fb_blit", handle_fb_blit),
    (SYS_SURFACE_SUBMIT, "surface_submit", handle_surface_submit),
    (SYS_SURFACE_DESTROY, "surface_destroy", handle_surface_destroy),
    (SYS_SURFACE_READ, "surface_read", handle_surface_read),
    (SYS_FOCUS_SET, "focus_set", handle_focus_set),
    (SYS_TASK_LIST, "task_list", handle_task_list),
];

fn handle_read(a0: u64, a1: u64, a2: u64, devices: &mut dyn SyscallDevices) -> SyscallOutcome {
    use SyscallOutcome::*;
    let user = devices.is_user_caller();
    let len = match checked_len(a2) {
        Ok(l) => l,
        Err(e) => return Returned(e),
    };
    if len == 0 {
        return Returned(0);
    }
    let buf = match checked_buf_mut(a1, len, user) {
        Ok(b) => b,
        Err(e) => return Returned(e),
    };
    if a0 == FD_STDIN {
        return match devices.read_stdin(buf) {
            Ok(n) => Returned(n as i64),
            Err(e) => Returned(e),
        };
    }
    // Batch 14: a file or directory fd — the fd table owns the
    // offset/cursor, the fs owns the bytes. Any other fd is -EBADF.
    match devices.fs_read(a0, buf) {
        Ok(n) => Returned(n as i64),
        Err(e) => Returned(e),
    }
}

/// `open` (2, Batch 14): `a0` is the path pointer (NUL-terminated
/// user string, up to 256 bytes — the shell's `MAX_LINE` — not
/// `spawn`'s 32), `a1` is the flags. Returns the new fd, or the
/// negative errno from the path read / the fs open (see
/// [`SyscallDevices::fs_open`]).
fn handle_open(
    a0: u64,
    a1: u64,
    _a2: u64,
    devices: &mut dyn SyscallDevices,
) -> SyscallOutcome {
    let path = match read_user_cstr(a0, 256, devices.is_user_caller()) {
        Ok(p) => p,
        Err(e) => return SyscallOutcome::Returned(e),
    };
    match devices.fs_open(&path, a1) {
        Ok(fd) => SyscallOutcome::Returned(fd as i64),
        Err(e) => SyscallOutcome::Returned(e),
    }
}

/// `close` (3, Batch 14): `a0` is the fd. Returns 0, or `-EBADF`
/// for stdio or an unopened fd.
fn handle_close(
    a0: u64,
    _a1: u64,
    _a2: u64,
    devices: &mut dyn SyscallDevices,
) -> SyscallOutcome {
    match devices.fs_close(a0) {
        Ok(()) => SyscallOutcome::Returned(0),
        Err(e) => SyscallOutcome::Returned(e),
    }
}

fn handle_write(a0: u64, a1: u64, a2: u64, devices: &mut dyn SyscallDevices) -> SyscallOutcome {
    use SyscallOutcome::*;
    let user = devices.is_user_caller();
    let len = match checked_len(a2) {
        Ok(l) => l,
        Err(e) => return Returned(e),
    };
    if len == 0 {
        return Returned(0);
    }
    let bytes = match checked_buf(a1, len, user) {
        Ok(b) => b,
        Err(e) => return Returned(e),
    };
    match a0 {
        FD_STDOUT => Returned(devices.write_stdout(bytes) as i64),
        FD_STDERR => Returned(devices.write_stderr(bytes) as i64),
        // Batch 15: any other fd is a file fd — the disk fs owns
        // it (a ramdisk fd, or any fd with no disk mounted, is
        // -EBADF from `fs_write`, not from here).
        _ => match devices.fs_write(a0, bytes) {
            Ok(n) => Returned(n as i64),
            Err(e) => Returned(e),
        },
    }
}

fn handle_yield(_a0: u64, _a1: u64, _a2: u64, devices: &mut dyn SyscallDevices) -> SyscallOutcome {
    devices.yield_now();
    SyscallOutcome::Returned(0)
}

fn handle_getpid(_a0: u64, _a1: u64, _a2: u64, devices: &mut dyn SyscallDevices) -> SyscallOutcome {
    SyscallOutcome::Returned(devices.current_pid() as i64)
}

fn handle_uptime(_a0: u64, _a1: u64, _a2: u64, devices: &mut dyn SyscallDevices) -> SyscallOutcome {
    SyscallOutcome::Returned(devices.uptime_ms() as i64)
}

fn handle_exit(a0: u64, _a1: u64, _a2: u64, _devices: &mut dyn SyscallDevices) -> SyscallOutcome {
    SyscallOutcome::Exited(a0 as i32)
}

/// A defined syscall the kernel does not implement yet: `wait`
/// (no process reaping — init supervises through the mailbox).
/// `-ENOSYS`, never fake success. (`open` and `close` used to
/// live here too; Batch 14 implemented them against the ramdisk.)
fn handle_unimplemented(
    _a0: u64,
    _a1: u64,
    _a2: u64,
    _devices: &mut dyn SyscallDevices,
) -> SyscallOutcome {
    SyscallOutcome::Returned(ERR_NOSYS)
}

fn handle_msg_send(
    a0: u64,
    a1: u64,
    a2: u64,
    devices: &mut dyn SyscallDevices,
) -> SyscallOutcome {
    use SyscallOutcome::*;
    let user = devices.is_user_caller();
    // The IPC cap is checked before the buffer is read: a
    // message the kernel would reject as too long is `-EINVAL`
    // without dereferencing anything.
    let len = match checked_len(a2) {
        Ok(l) => l,
        Err(e) => return Returned(e),
    };
    if len == 0 || len > rustos_ipc::MAX_MSG_LEN {
        return Returned(ERR_INVAL);
    }
    let bytes = match checked_buf(a1, len, user) {
        Ok(b) => b,
        Err(e) => return Returned(e),
    };
    match devices.ipc_send(a0 as u32, bytes) {
        Ok(n) => Returned(n as i64),
        Err(e) => Returned(e),
    }
}

fn handle_msg_try_recv(
    a0: u64,
    a1: u64,
    _a2: u64,
    devices: &mut dyn SyscallDevices,
) -> SyscallOutcome {
    use SyscallOutcome::*;
    let user = devices.is_user_caller();
    let len = match checked_len(a1) {
        Ok(l) => l,
        Err(e) => return Returned(e),
    };
    let buf = match checked_buf_mut(a0, len, user) {
        Ok(b) => b,
        Err(e) => return Returned(e),
    };
    match devices.ipc_try_recv(buf) {
        Ok(n) => Returned(n as i64),
        Err(e) => Returned(e),
    }
}

/// `ping` (1004, Phase 7): `a0` is the target IP, four octets
/// packed big-endian (the way `rustos-libc` passes it). Returns
/// the ICMP echo round-trip in milliseconds, or the negative
/// errno from the devices (`-ENOSYS` with no network — the
/// default on x86, which has no net device — `-EHOSTUNREACH`
/// on an ARP timeout, `-ETIMEDOUT` on an ICMP timeout,
/// `-EIO` on a transmit failure). No buffer to validate: the
/// whole exchange happens in the kernel.
fn handle_ping(
    a0: u64,
    _a1: u64,
    _a2: u64,
    devices: &mut dyn SyscallDevices,
) -> SyscallOutcome {
    match devices.ping(a0 as u32) {
        Ok(ms) => SyscallOutcome::Returned(ms as i64),
        Err(e) => SyscallOutcome::Returned(e),
    }
}

/// `input_poll` (1005, Desktop Phase 1): `a0` is the output
/// buffer pointer, `a1` is its length in bytes. Copies one
/// queued input event ([`InputEvent`], [`INPUT_EVENT_LEN`]
/// bytes) into the buffer and returns 1 (one event delivered),
/// or `-EAGAIN` when the queue is empty. A buffer shorter than
/// one event is `-EINVAL` (checked before the pointer is read,
/// so a short buffer never dereferences anything), a null or
/// unmapped buffer is `-EFAULT` (same rule as the other
/// copy-out syscalls — [`checked_buf_mut`]). Non-blocking, like
/// `msg_try_recv`: the shell polls and yields on empty, so it
/// never spins and never blocks the other tasks. The return
/// counts events, not bytes — one event is the whole delivery,
/// so 1 is the only success value.
fn handle_input_poll(
    a0: u64,
    a1: u64,
    _a2: u64,
    devices: &mut dyn SyscallDevices,
) -> SyscallOutcome {
    use SyscallOutcome::*;
    let user = devices.is_user_caller();
    let len = match checked_len(a1) {
        Ok(l) => l,
        Err(e) => return Returned(e),
    };
    if len < INPUT_EVENT_LEN {
        return Returned(ERR_INVAL);
    }
    let buf = match checked_buf_mut(a0, len, user) {
        Ok(b) => b,
        Err(e) => return Returned(e),
    };
    match devices.input_try_poll(buf) {
        Ok(n) => Returned(n as i64),
        Err(e) => Returned(e),
    }
}

/// `fb_takeover` (1006, Desktop Phase 2): no arguments.
/// Registers the caller as the compositor (see
/// [`SyscallDevices::fb_takeover`]): 0 on success (including an
/// idempotent re-takeover), `-EBUSY` for a second compositor,
/// `-ENOSYS` with no display. No buffer to validate.
fn handle_fb_takeover(
    _a0: u64,
    _a1: u64,
    _a2: u64,
    devices: &mut dyn SyscallDevices,
) -> SyscallOutcome {
    match devices.fb_takeover() {
        Ok(v) => SyscallOutcome::Returned(v as i64),
        Err(e) => SyscallOutcome::Returned(e),
    }
}

/// `fb_blit` (1007, Desktop Phase 2): `a0` is the pixel buffer
/// pointer, `a1` is its length in bytes, `a2` is the rect packed
/// by [`rustos_syscall::pack_blit_rect`] (`x`/`y`/`w`/`h` in
/// 12-bit fields — the dispatcher carries three register
/// arguments, and a blit needs six values, so the rect travels
/// packed; see `rustos-syscall` for why the packing, not a wider
/// dispatcher, is the shape). Copies the rect into the kernel
/// framebuffer at (`x`, `y`) and flushes it, or the negative
/// errno from the devices (`-EPERM` for a non-compositor,
/// `-EINVAL` for an out-of-screen rect, `-ENOSYS` with no
/// display). The geometry cap is checked before the pointer is
/// read, so an oversize rect never dereferences anything — and
/// the 1 MiB `checked_len` cap is deliberately NOT applied here:
/// a full-screen blit is 3 MiB of pixels, and the geometry cap
/// ([`FB_BLIT_MAX_PIXELS`], the screen itself) bounds the copy
/// instead. A buffer shorter than `w*h*4` is `-EINVAL`, a null
/// or unmapped buffer is `-EFAULT` (same rule as the other
/// copy-in syscalls — [`checked_buf`]).
fn handle_fb_blit(
    a0: u64,
    a1: u64,
    a2: u64,
    devices: &mut dyn SyscallDevices,
) -> SyscallOutcome {
    use SyscallOutcome::*;
    let user = devices.is_user_caller();
    let (x, y, w, h) = unpack_blit_rect(a2);
    if w == 0 || h == 0 {
        return Returned(ERR_INVAL);
    }
    if (w as u64) * (h as u64) > FB_BLIT_MAX_PIXELS {
        return Returned(ERR_INVAL);
    }
    let need = (w as usize) * (h as usize) * 4;
    if (a1 as usize) < need {
        return Returned(ERR_INVAL);
    }
    let bytes = match checked_buf(a0, a1 as usize, user) {
        Ok(b) => b,
        Err(e) => return Returned(e),
    };
    match devices.fb_blit(&bytes[..need], x, y, w, h) {
        Ok(v) => Returned(v as i64),
        Err(e) => Returned(e),
    }
}

/// `surface_submit` (1008, Desktop Phase 2): `a0` is the surface
/// id (0 allocates), `a1` is the geometry packed by
/// [`rustos_syscall::pack_surface_geom`] (`x`/`y`/`w`/`h` in
/// 12-bit fields, `z` in 8 — the dispatcher carries three
/// register arguments, and a submit needs eight values, so the
/// geometry travels packed and the pixel length is implicit in
/// it: `w*h*4`), `a2` is the pixel buffer pointer. Returns the
/// surface id, or the negative errno (`-EFBIG` oversize,
/// `-ENOSPC` full pool, `-EPERM` another task's id, `-ESRCH`
/// unknown id, `-EFAULT` bad pointer). The geometry is checked
/// before the pointer is read, so an oversize submit never
/// dereferences anything; the pixel length needs no
/// `checked_len` cap (at most 256x256x4 = 256 KiB).
fn handle_surface_submit(
    a0: u64,
    a1: u64,
    a2: u64,
    devices: &mut dyn SyscallDevices,
) -> SyscallOutcome {
    use SyscallOutcome::*;
    let user = devices.is_user_caller();
    let (x, y, w, h, z) = unpack_surface_geom(a1);
    if w == 0 || h == 0 {
        return Returned(ERR_INVAL);
    }
    if w > MAX_SURFACE_W || h > MAX_SURFACE_H {
        return Returned(ERR_FBIG);
    }
    let need = (w as usize) * (h as usize) * 4;
    let bytes = match checked_buf(a2, need, user) {
        Ok(b) => b,
        Err(e) => return Returned(e),
    };
    match devices.surface_submit(a0, x, y, w, h, z, bytes) {
        Ok(id) => Returned(id as i64),
        Err(e) => Returned(e),
    }
}

/// `surface_destroy` (1009, Desktop Phase 2): `a0` is the
/// surface id. Returns 0, or `-ESRCH` for an unknown id,
/// `-EPERM` for another task's surface. No buffer to validate.
fn handle_surface_destroy(
    a0: u64,
    _a1: u64,
    _a2: u64,
    devices: &mut dyn SyscallDevices,
) -> SyscallOutcome {
    match devices.surface_destroy(a0) {
        Ok(v) => SyscallOutcome::Returned(v as i64),
        Err(e) => SyscallOutcome::Returned(e),
    }
}

/// `surface_read` (1010, Desktop Phase 2): `a0` is the surface
/// id, `a1` is the output buffer pointer, `a2` is its length.
/// Compositor-only: copies one surface's header plus pixels and
/// returns the bytes written — or, for a zero-length buffer
/// (the probe), the total bytes the surface needs without
/// copying. A buffer shorter than the surface is `-EINVAL` (the
/// surface stays for a bigger buffer, like a too-small
/// `msg_recv`), an unknown id is `-ESRCH`, a non-compositor is
/// `-EPERM`. The length cap applies here (a surface needs at
/// most 32 + 256 KiB, under 1 MiB); the pointer is validated
/// before the devices are called.
fn handle_surface_read(
    a0: u64,
    a1: u64,
    a2: u64,
    devices: &mut dyn SyscallDevices,
) -> SyscallOutcome {
    use SyscallOutcome::*;
    let user = devices.is_user_caller();
    let len = match checked_len(a2) {
        Ok(l) => l,
        Err(e) => return Returned(e),
    };
    let buf = match checked_buf_mut(a1, len, user) {
        Ok(b) => b,
        Err(e) => return Returned(e),
    };
    match devices.surface_read(a0, buf) {
        Ok(n) => Returned(n as i64),
        Err(e) => Returned(e),
    }
}

/// `focus_set` (1011, Desktop Phase 3): `a0` is the pid to
/// focus (0 clears the focus). Returns 0, or `-ESRCH` for an
/// unknown pid, `-ENOSYS` with no input routing (the trait
/// default — x86). No buffer to validate.
fn handle_focus_set(
    a0: u64,
    _a1: u64,
    _a2: u64,
    devices: &mut dyn SyscallDevices,
) -> SyscallOutcome {
    match devices.focus_set(a0) {
        Ok(()) => SyscallOutcome::Returned(0),
        Err(e) => SyscallOutcome::Returned(e),
    }
}

/// `task_list` (1012, Desktop Phase 3): `a0` is the output
/// buffer pointer, `a1` is its length in bytes. Fills the buffer
/// with [`TaskInfo`] entries (one per live userspace task, pid
/// order) and returns how many entries were written — a buffer
/// holding no whole entry returns 0, never an error. A null or
/// unmapped buffer is `-EFAULT` (same rule as the other copy-out
/// syscalls — [`checked_buf_mut`]); the 1 MiB `checked_len` cap
/// applies (a task list never needs more). `-ENOSYS` with no
/// task table (the trait default — x86).
fn handle_task_list(
    a0: u64,
    a1: u64,
    _a2: u64,
    devices: &mut dyn SyscallDevices,
) -> SyscallOutcome {
    use SyscallOutcome::*;
    let user = devices.is_user_caller();
    let len = match checked_len(a1) {
        Ok(l) => l,
        Err(e) => return Returned(e),
    };
    let buf = match checked_buf_mut(a0, len, user) {
        Ok(b) => b,
        Err(e) => return Returned(e),
    };
    match devices.task_list(buf) {
        Ok(n) => Returned(n as i64),
        Err(e) => Returned(e),
    }
}

/// `msg_recv`: block until a message arrives, then copy it out
/// whole. The handler loops: `try_recv`, and on empty it parks
/// the task and switches away; the sender's wake reschedules it
/// and the loop re-checks — the send enqueues before waking, so
/// the message is there on resume. Any error other than empty
/// (too-small buffer, no mailbox) returns at once, without
/// blocking: a too-small buffer is a caller bug, not a wait.
fn handle_msg_recv(
    a0: u64,
    a1: u64,
    _a2: u64,
    devices: &mut dyn SyscallDevices,
) -> SyscallOutcome {
    use SyscallOutcome::*;
    let user = devices.is_user_caller();
    let len = match checked_len(a1) {
        Ok(l) => l,
        Err(e) => return Returned(e),
    };
    let buf = match checked_buf_mut(a0, len, user) {
        Ok(b) => b,
        Err(e) => return Returned(e),
    };
    loop {
        match devices.ipc_try_recv(buf) {
            Ok(n) => return Returned(n as i64),
            Err(e) if e == ERR_AGAIN => devices.ipc_block_and_switch(),
            Err(e) => return Returned(e),
        }
    }
}

/// Read a NUL-terminated string from the caller at `ptr`, at most
/// `max` bytes (including the NUL). The string is validated
/// byte-at-a-time against the mapped user regions (see
/// [`checked_buf`]): a bad address is `-EFAULT`, no NUL within
/// `max` bytes is `-EINVAL`. For a kernel caller the pointer is
/// trusted (the kernel's own buffers are not user regions).
/// Pure in the validation sense — the read itself dereferences
/// the pointer, so only call it with a pointer the caller has
/// already proven (or that `is_user_caller` says is trusted).
///
/// `spawn` is the only caller (Batch 13): the program name is a
/// user pointer, and reading it as a slice would need its length
/// up front — which is exactly what this function discovers.
fn read_user_cstr(ptr: u64, max: usize, user: bool) -> Result<alloc::string::String, i64> {
    let mut s = alloc::string::String::new();
    for i in 0..max {
        let byte_ptr = ptr.checked_add(i as u64).ok_or(ERR_FAULT)?;
        let b = checked_buf(byte_ptr, 1, user)?[0];
        if b == 0 {
            return Ok(s);
        }
        s.push(b as char);
    }
    Err(ERR_INVAL)
}

/// `spawn` (57, Batch 13): `a0` is the program-name pointer
/// (NUL-terminated user string), `a1`/`a2` are the ignored `argv`
/// pointer/count. Returns the new task's pid, or the negative
/// errno from the name read / the spawn (see
/// [`SyscallDevices::spawn`]).
fn handle_spawn(
    a0: u64,
    _a1: u64,
    _a2: u64,
    devices: &mut dyn SyscallDevices,
) -> SyscallOutcome {
    let name = match read_user_cstr(a0, 32, devices.is_user_caller()) {
        Ok(n) => n,
        Err(e) => return SyscallOutcome::Returned(e),
    };
    match devices.spawn(&name) {
        Ok(pid) => SyscallOutcome::Returned(pid as i64),
        Err(e) => SyscallOutcome::Returned(e),
    }
}

/// The real device set: COM1 serial, the VGA text buffer, and the
/// scheduler. Unit struct — all state lives in the crate's statics.
///
/// x86_64-only: the riscv64 backend provides its own
/// [`RiscvDevices`](crate::arch::riscv64::syscall::RiscvDevices)
/// (SBI/UART console, the riscv task state) — the dispatcher core
/// above is backend-agnostic, and this is the x86 half of the
/// `SyscallDevices` trait.
#[cfg(target_arch = "x86_64")]
pub struct KernelDevices;

#[cfg(target_arch = "x86_64")]
impl KernelDevices {
    /// Write `bytes` to serial, and to VGA as well when `to_vga`.
    /// Lock order is serial first, then VGA, then the framebuffer
    /// TTY — no other path in the kernel nests the locks the other
    /// way round. Each lock is taken under
    /// [`crate::interrupts::IrqGuard`]: the syscall handler runs
    /// with interrupts off (interrupt gate), so no IRQ can
    /// interleave between the two locks — but the hazard is the
    /// other direction. A ring-0 task printing with interrupts on
    /// can be preempted mid-print holding a console lock, and the
    /// ring-3 task the tick switches to then spins on that lock
    /// with interrupts off, forever (Batch 8 wedge). The guard
    /// makes every console-lock holder non-preemptible, so a
    /// syscall handler can never find a console lock held by a
    /// suspended task.
    fn write_console(bytes: &[u8], to_vga: bool) -> usize {
        {
            let _irq = crate::interrupts::IrqGuard::hold();
            let mut port = crate::serial::SERIAL1.lock();
            for &b in bytes {
                port.send(b);
            }
        }
        if to_vga {
            let _irq = crate::interrupts::IrqGuard::hold();
            if crate::vga::vga_available() {
                let mut writer = crate::vga::WRITER.lock();
                for &b in bytes {
                    writer.write_byte(b);
                }
            }
            // Framebuffer console mirrors stdout (Batch 10): the
            // shell's and hello's output renders through the TTY
            // layer too, so a display boot shows it. (fd 2/stderr
            // stays serial-only, as before.) The TTY interprets
            // escape sequences; VGA just draws them as blocks.
            crate::fbcon::write_bytes(bytes);
        }
        bytes.len()
    }
}

#[cfg(target_arch = "x86_64")]
impl SyscallDevices for KernelDevices {
    fn write_stdout(&mut self, bytes: &[u8]) -> usize {
        Self::write_console(bytes, true)
    }

    fn write_stderr(&mut self, bytes: &[u8]) -> usize {
        Self::write_console(bytes, false)
    }

    fn read_stdin(&mut self, buf: &mut [u8]) -> Result<usize, i64> {
        // Non-blocking: serial bytes first, then PS/2 key-ring
        // characters (see `fill_stdin_buffer`). The idle loop stops
        // draining both once a userspace task exists (see
        // `has_live_user_task`), so this is the only consumer — a
        // byte is read once, never echoed twice.
        let mut keys = crate::interrupts::KeyCharIter.peekable();
        fill_stdin_buffer(buf, crate::serial::try_read_byte, &mut keys)
    }

    fn uptime_ms(&self) -> u64 {
        crate::interrupts::timer_ticks() * 10
    }

    fn current_pid(&self) -> u32 {
        crate::interrupts::current_task_id()
            .map(|id| id.0 as u32)
            .unwrap_or(KERNEL_PID)
    }

    fn is_user_caller(&self) -> bool {
        crate::interrupts::current_task_is_user()
    }

    fn yield_now(&mut self) {
        crate::interrupts::scheduler_yield();
    }

    fn ipc_send(&mut self, dst_pid: u32, msg: &[u8]) -> Result<usize, i64> {
        crate::ipc::send(dst_pid, msg)
    }

    fn ipc_try_recv(&mut self, buf: &mut [u8]) -> Result<usize, i64> {
        crate::ipc::try_recv(self.current_pid(), buf)
    }

    fn ipc_block_and_switch(&mut self) {
        crate::interrupts::scheduler_block_ipc();
    }

    fn spawn(&mut self, name: &str) -> Result<u32, i64> {
        use crate::userspace::SpawnError;
        use crate::userspace::LoadError;
        match crate::userspace::spawn_program(name) {
            Ok(id) => Ok(id.0 as u32),
            Err(SpawnError::UnknownProgram) => Err(ERR_SRCH),
            Err(SpawnError::NotReady) => Err(ERR_NOSYS),
            Err(SpawnError::Load(LoadError::MissingElf)) => Err(ERR_SRCH),
            Err(SpawnError::Load(LoadError::Elf(_)))
            | Err(SpawnError::Load(LoadError::SegmentOutsideUserRange)) => Err(ERR_INVAL),
            Err(SpawnError::Load(LoadError::MapFailed))
            | Err(SpawnError::Load(LoadError::FrameAllocationFailed)) => Err(ERR_NOMEM),
        }
    }

    fn fs_open(&mut self, path: &str, flags: u64) -> Result<u64, i64> {
        // Resolve first (no fs, no fd), then allocate the slot:
        // a failed open must not consume an fd.
        let entry = crate::fs::open_installed(path, flags)?;
        crate::interrupts::current_task_alloc_fd(entry).ok_or(ERR_MFILE)
    }

    fn fs_read(&mut self, fd: u64, buf: &mut [u8]) -> Result<usize, i64> {
        // Take the entry out of the table, read through the fs,
        // and put the advanced entry back. The two scheduler
        // locks are separate, short, and never nested under the
        // fs lock (or each other): the fs read runs between them.
        let entry = crate::interrupts::current_task_fd(fd).ok_or(ERR_BADF)?;
        let (n, entry) = crate::fs::read_installed(entry, buf)?;
        if !crate::interrupts::current_task_set_fd(fd, entry) {
            // The fd vanished mid-read (it cannot — the caller
            // owns it and the syscall runs atomically against
            // IRQs — but never silently drop the advance).
            return Err(ERR_BADF);
        }
        Ok(n)
    }

    fn fs_write(&mut self, fd: u64, buf: &[u8]) -> Result<usize, i64> {
        // The same take-write-put-back shape as `fs_read`: the
        // entry leaves the table, the fs writes + flushes to the
        // disk, and the advanced entry goes back. A failed write
        // (or flush) leaves the entry un-advanced in the table —
        // the table still holds the original entry, so a retry
        // re-writes the same bytes at the same offset.
        let entry = crate::interrupts::current_task_fd(fd).ok_or(ERR_BADF)?;
        let (n, entry) = crate::fs::write_installed(entry, buf)?;
        if !crate::interrupts::current_task_set_fd(fd, entry) {
            return Err(ERR_BADF);
        }
        Ok(n)
    }

    fn fs_close(&mut self, fd: u64) -> Result<(), i64> {
        // Stdio (0/1/2) is never in the table, so it fails here
        // exactly like an unopened fd.
        if crate::interrupts::current_task_close_fd(fd) {
            Ok(())
        } else {
            Err(ERR_BADF)
        }
    }
}

/// The Rust half of the vector-0x80 handler, called from the
/// [`syscall_entry`] assembly stub with the trap's register arguments.
/// Returns the value that goes back in the caller's `rax`.
///
/// Never returns for `exit`: the calling task is terminated and the
/// kernel switches to the next Ready task (which never returns here
/// either — see `exit_current_task`). Exiting pid 0 (the kernel
/// itself, or no task at all) has nowhere to switch to, so it prints
/// the exit and halts, as in Batch 6.
///
/// x86_64-only: the riscv64 entry is
/// [`riscv_syscall_entry`](crate::arch::riscv64::syscall::riscv_syscall_entry),
/// same shape over `RiscvDevices`.
#[cfg(target_arch = "x86_64")]
#[no_mangle]
pub extern "C" fn rustos_syscall_entry(number: u64, a0: u64, a1: u64, a2: u64) -> i64 {
    let mut devices = KernelDevices;
    match dispatch(number, a0, a1, a2, &mut devices) {
        SyscallOutcome::Returned(ret) => ret,
        SyscallOutcome::Exited(code) => {
            let pid = KernelDevices.current_pid();
            crate::serial_println!("syscall: pid {} exited with code {}", pid, code);
            crate::println!("syscall: pid {} exited with code {}", pid, code);
            if pid == KERNEL_PID {
                crate::hlt_loop();
            }
            crate::interrupts::exit_current_task(code);
            // exit_current_task only returns when no task is left to
            // run (it switches away otherwise, never returning).
            crate::hlt_loop();
        }
        SyscallOutcome::Blocked => {
            // No kernel handler returns Blocked (`msg_recv`
            // blocks inside its handler); reaching here is a
            // kernel bug, not a caller error. Halt loudly rather
            // than returning a bogus value to userspace.
            crate::serial_println!("syscall: Blocked reached the entry — impossible");
            crate::println!("syscall: Blocked reached the entry — impossible");
            crate::hlt_loop();
        }
    }
}

// The vector-0x80 entry stub: save every general-purpose register,
// call [`rustos_syscall_entry`] with the trap's arguments, put the
// return value in the saved `rax` slot, restore the registers, `iretq`.
//
// Saved-register offsets from `rbp` (which points at the saved
// `r15` after the pushes): r15 0, r14 8, r13 16, r12 24, r11 32,
// r10 40, r9 48, r8 56, rbp 64, rbx 72, rdi 80, rsi 88, rdx 96,
// rcx 104, rax 112.
//
// The stack is forced 16-byte aligned before the `call` (`and rsp,
// -16`): the stub cannot know the caller's alignment, and the Rust
// dispatcher may use SSE. The saved registers sit above `rbp` and
// are untouched by the alignment or the call's return address.
#[cfg(target_arch = "x86_64")]
core::arch::global_asm!(
    ".text",
    ".globl syscall_entry",
    "syscall_entry:",
    "push rax",
    "push rcx",
    "push rdx",
    "push rsi",
    "push rdi",
    "push rbx",
    "push rbp",
    "push r8",
    "push r9",
    "push r10",
    "push r11",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "mov rbp, rsp",
    // Syscall args, per the libc convention (rax = number, rdi = a0,
    // rsi = a1, rdx = a2), into C ABI order for the Rust dispatcher
    // (rdi = number, rsi = a0, rdx = a1, rcx = a2).
    "mov rdi, [rbp + 112]",
    "mov rsi, [rbp + 80]",
    "mov rdx, [rbp + 88]",
    "mov rcx, [rbp + 96]",
    "and rsp, -16",
    "call rustos_syscall_entry",
    // Return value back into the saved rax slot.
    "mov [rbp + 112], rax",
    "mov rsp, rbp",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop r11",
    "pop r10",
    "pop r9",
    "pop r8",
    "pop rbp",
    "pop rbx",
    "pop rdi",
    "pop rsi",
    "pop rdx",
    "pop rcx",
    "pop rax",
    "iretq",
);

#[cfg(target_arch = "x86_64")]
extern "C" {
    fn syscall_entry();
}

/// Address of the vector-0x80 assembly stub, for the IDT gate.
#[cfg(target_arch = "x86_64")]
pub fn syscall_entry_addr() -> VirtAddr {
    VirtAddr::new(syscall_entry as *const () as u64)
}

/// Issue a real `int 0x80` syscall from kernel code, with libc's
/// register convention (`rax` = number, `rdi`/`rsi`/`rdx` = args,
/// result in `rax`). Only compiled into the kernel binary, never
/// into host tests: on the host an `int 0x80` would hit the Linux
/// 32-bit compat entry instead of this kernel.
#[cfg(all(not(test), target_arch = "x86_64"))]
pub fn invoke_syscall(number: u64, a0: u64, a1: u64, a2: u64) -> i64 {
    let ret: i64;
    unsafe {
        core::arch::asm!(
            "int 0x80",
            inlateout("rax") number as i64 => ret,
            in("rdi") a0,
            in("rsi") a1,
            in("rdx") a2,
            options(nostack, preserves_flags),
        );
    }
    ret
}

/// Boot self-test: issue real `int 0x80` syscalls from kernel code
/// and print what came back, on serial and VGA. This is the on-box
/// proof that the syscall path works. Runs after interrupts are up;
/// it must not break the boot — a fault here would land in the
/// kernel's own exception handlers, not a triple fault.
///
/// Expected output on a working boot:
/// ```text
/// syscall test: write ok
/// syscall self-test: write(fd=1, 23 bytes) -> 23
/// syscall self-test: getpid() -> 0
/// syscall self-test: yield() -> 0
/// syscall self-test: read(fd=0, 16) -> -11 (EAGAIN=-11 when idle)
/// syscall self-test: ipc send to self -> 13
/// syscall self-test: ipc try_recv -> 13 ("ipc self-test")
/// syscall self-test: fast MSRs: SCE=1 LSTAR=0x... STAR=0x... SFMASK=0x47700
/// syscall self-test: fast MSRs ok
/// syscall self-test: done
/// ```
///
/// The `syscall`-instruction entry itself is NOT executed here:
/// this runs in ring 0, and `sysret` always returns to ring 3 —
/// a `syscall` from kernel code would return into ring 3 with the
/// kernel still executing. Kernel code must never issue it. What
/// the self-test checks instead is the MSR programming: the
/// registers are read back and compared against the values
/// [`crate::fast_syscall::init`] programmed. The live proof of the
/// fast path is the userspace programs: they run on `RealBackend`
/// now, so hello's first line only prints if the `syscall`
/// instruction works, and the first fast trap prints
/// `syscall: fast entry live` on serial.
#[cfg(all(not(test), target_arch = "x86_64"))]
pub fn self_test() {
    let msg = b"syscall test: write ok\n";
    let ret = invoke_syscall(SYS_WRITE, FD_STDOUT, msg.as_ptr() as u64, msg.len() as u64);
    crate::serial_println!(
        "syscall self-test: write(fd=1, {} bytes) -> {}",
        msg.len(),
        ret
    );
    crate::println!(
        "syscall self-test: write(fd=1, {} bytes) -> {}",
        msg.len(),
        ret
    );
    let pid = invoke_syscall(SYS_GETPID, 0, 0, 0);
    crate::serial_println!("syscall self-test: getpid() -> {}", pid);
    crate::println!("syscall self-test: getpid() -> {}", pid);
    let y = invoke_syscall(SYS_YIELD, 0, 0, 0);
    crate::serial_println!("syscall self-test: yield() -> {}", y);
    crate::println!("syscall self-test: yield() -> {}", y);
    let mut buf = [0u8; 16];
    let r = invoke_syscall(SYS_READ, FD_STDIN, buf.as_mut_ptr() as u64, buf.len() as u64);
    crate::serial_println!(
        "syscall self-test: read(fd=0, 16) -> {} (EAGAIN=-11 when idle)",
        r
    );
    crate::println!(
        "syscall self-test: read(fd=0, 16) -> {} (EAGAIN=-11 when idle)",
        r
    );
    // IPC round-trip to self (pid 0): send then try_recv, through
    // the real dispatcher. The mailbox for pid 0 is created here
    // (idempotent — init_tasks creates it again) because the
    // self-test runs before init_tasks. A blocking `msg_recv`
    // is deliberately NOT used here: with no other task running
    // there would be nobody to send, and the self-test must not
    // park pid 0.
    crate::ipc::create(KERNEL_PID);
    let ipc_msg = b"ipc self-test";
    let sent = invoke_syscall(
        SYS_MSG_SEND,
        KERNEL_PID as u64,
        ipc_msg.as_ptr() as u64,
        ipc_msg.len() as u64,
    );
    crate::serial_println!("syscall self-test: ipc send to self -> {}", sent);
    crate::println!("syscall self-test: ipc send to self -> {}", sent);
    let mut ibuf = [0u8; 32];
    let recvd = invoke_syscall(
        SYS_MSG_TRY_RECV,
        ibuf.as_mut_ptr() as u64,
        ibuf.len() as u64,
        0,
    );
    let got = if recvd > 0 {
        core::str::from_utf8(&ibuf[..recvd as usize]).unwrap_or("<non-utf8>")
    } else {
        "<none>"
    };
    crate::serial_println!(
        "syscall self-test: ipc try_recv -> {} (\"{}\")",
        recvd,
        got
    );
    crate::println!(
        "syscall self-test: ipc try_recv -> {} (\"{}\")",
        recvd,
        got
    );
    // Fast-path MSRs, read back and checked (see the doc comment
    // above): SCE must be set, LSTAR must be the fast stub, STAR
    // must be the value the GDT encodes, SFMASK must be the Linux
    // mask, and the GS bases must be live 0 / kernel struct.
    let msrs = crate::fast_syscall::read_back();
    let lstar_ok = msrs.lstar == crate::fast_syscall::syscall_entry_fast_addr();
    let star_ok = msrs.star_raw
        == crate::fast_syscall::star_value(
            crate::gdt::user_data_selector().0 - 8,
            crate::gdt::code_selector().0,
        );
    let mask_ok = msrs.sfmask_raw == crate::fast_syscall::SFMASK_VALUE;
    let gs_ok = msrs.gs_base.as_u64() == 0
        && msrs.kernel_gs_base == crate::fast_syscall::syscall_gs_addr();
    let ok = msrs.sce_enabled() && lstar_ok && star_ok && mask_ok && gs_ok;
    crate::serial_println!(
        "syscall self-test: fast MSRs: SCE={} LSTAR={:#x} STAR={:#x} SFMASK={:#x}",
        msrs.sce_enabled() as u8,
        msrs.lstar,
        msrs.star_raw,
        msrs.sfmask_raw
    );
    crate::println!(
        "syscall self-test: fast MSRs: SCE={} LSTAR={:#x} STAR={:#x} SFMASK={:#x}",
        msrs.sce_enabled() as u8,
        msrs.lstar,
        msrs.star_raw,
        msrs.sfmask_raw
    );
    crate::serial_println!(
        "syscall self-test: fast MSRs {}",
        if ok { "ok" } else { "MISMATCH" }
    );
    crate::println!(
        "syscall self-test: fast MSRs {}",
        if ok { "ok" } else { "MISMATCH" }
    );
    crate::serial_println!("syscall self-test: done");
    crate::println!("syscall self-test: done");
}

/// Filesystem self-test (Batch 14): open the seed file through
/// the real dispatcher, read it back, and close it. Runs in
/// `kernel_main` after `init_tasks` (the idle task exists by then,
/// so the fd table has an owner) and before init loads.
///
/// Expected output on a working boot:
/// ```text
/// fs self-test: open(/hello.txt) -> 3
/// fs self-test: read -> 19 ("Hello from RustOS!")
/// fs self-test: close -> 0
/// ```
/// A missing ramdisk prints `open -> -2` instead — the boot
/// continues, and `ls` / `cat` answer the same `-ENOENT` from the
/// shell.
#[cfg(all(not(test), target_arch = "x86_64"))]
pub fn fs_self_test() {
    let path = b"/hello.txt\0";
    let fd = invoke_syscall(SYS_OPEN, path.as_ptr() as u64, 0, 0);
    crate::serial_println!("fs self-test: open(/hello.txt) -> {}", fd);
    crate::println!("fs self-test: open(/hello.txt) -> {}", fd);
    if fd < 0 {
        crate::serial_println!("fs self-test: no ramdisk installed (open -> {})", fd);
        crate::println!("fs self-test: no ramdisk installed (open -> {})", fd);
        return;
    }
    let mut buf = [0u8; 32];
    let n = invoke_syscall(SYS_READ, fd as u64, buf.as_mut_ptr() as u64, buf.len() as u64);
    let got = if n > 0 {
        core::str::from_utf8(&buf[..n as usize]).unwrap_or("<non-utf8>")
    } else {
        "<none>"
    };
    crate::serial_println!("fs self-test: read -> {} (\"{}\")", n, got);
    crate::println!("fs self-test: read -> {} (\"{}\")", n, got);
    let c = invoke_syscall(SYS_CLOSE, fd as u64, 0, 0);
    crate::serial_println!("fs self-test: close -> {}", c);
    crate::println!("fs self-test: close -> {}", c);

    // Batch 15: when the disk is mounted, prove the write path
    // through the real dispatcher — create /selftest.txt, write,
    // close, re-open read-only, read back. On a ramdisk-only
    // boot there is no disk, so the write would be -EBADF and
    // the line says so instead of failing the boot.
    if crate::fs::disk_mounted() {
        let path = b"/selftest.txt\0";
        let fd = invoke_syscall(
            SYS_OPEN,
            path.as_ptr() as u64,
            (O_WRONLY | O_CREAT | O_TRUNC) as u64,
            0,
        );
        crate::serial_println!("fs self-test: open(/selftest.txt, O_WRONLY|O_CREAT|O_TRUNC) -> {}", fd);
        crate::println!(
            "fs self-test: open(/selftest.txt, O_WRONLY|O_CREAT|O_TRUNC) -> {}",
            fd
        );
        if fd >= 0 {
            let msg = b"selftest\n";
            let n = invoke_syscall(SYS_WRITE, fd as u64, msg.as_ptr() as u64, msg.len() as u64);
            crate::serial_println!("fs self-test: write -> {} (\"selftest\\n\")", n);
            crate::println!("fs self-test: write -> {} (\"selftest\\n\")", n);
            let c = invoke_syscall(SYS_CLOSE, fd as u64, 0, 0);
            crate::serial_println!("fs self-test: close -> {}", c);
            crate::println!("fs self-test: close -> {}", c);
            let fd = invoke_syscall(SYS_OPEN, path.as_ptr() as u64, 0, 0);
            crate::serial_println!("fs self-test: reopen(/selftest.txt) -> {}", fd);
            crate::println!("fs self-test: reopen(/selftest.txt) -> {}", fd);
            if fd >= 0 {
                let mut buf = [0u8; 32];
                let n =
                    invoke_syscall(SYS_READ, fd as u64, buf.as_mut_ptr() as u64, buf.len() as u64);
                let got = if n > 0 {
                    core::str::from_utf8(&buf[..n as usize]).unwrap_or("<non-utf8>")
                } else {
                    "<none>"
                };
                crate::serial_println!("fs self-test: read -> {} (\"{}\")", n, got);
                crate::println!("fs self-test: read -> {} (\"{}\")", n, got);
                let c = invoke_syscall(SYS_CLOSE, fd as u64, 0, 0);
                crate::serial_println!("fs self-test: close -> {}", c);
                crate::println!("fs self-test: close -> {}", c);
            }
        }
    } else {
        crate::serial_println!("fs self-test: no disk mounted (write would be -EBADF)");
        crate::println!("fs self-test: no disk mounted (write would be -EBADF)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustos_syscall::ALL_SYSCALLS;

    /// Fake devices for host tests: buffers instead of hardware.
    struct TestDevices {
        stdout: Vec<u8>,
        stderr: Vec<u8>,
        stdin: Vec<u8>,
        pid: u32,
        yielded: bool,
        /// True when this fake stands in for a ring-3 (userspace)
        /// caller: its buffers must lie in a registered user region.
        user: bool,
        /// Milliseconds since boot, for `SYS_UPTIME`.
        uptime_ms: u64,
        /// Real mailboxes ([`rustos_ipc::Mailboxes`]), so IPC
        /// tests drive the real queue model through the real
        /// dispatcher — only the scheduler is faked.
        ipc: rustos_ipc::Mailboxes,
        /// Staged by the test: run while this task "sleeps" in
        /// `ipc_block_and_switch`, simulating the sender running
        /// on another task's quantum. Taken out before the call
        /// and put back after, so the hook can borrow `self`
        /// again (it dispatches the sender's `msg_send` through
        /// the same devices and the same mailboxes).
        block_hook: Option<BlockHook>,
        /// Spawned program names, in call order (Batch 13):
        /// the fake answers the table — `hello` -> pid 4,
        /// `sh` -> pid 3 — and `-ESRCH` for anything else.
        spawns: Vec<String>,
        /// Ramdisk image for the Batch 14 file syscalls: the
        /// fake drives the REAL `crate::fs` functions over it,
        /// so open/read/close semantics are tested, not mocked.
        /// Empty means no ramdisk installed (`-ENOENT`).
        fs_image: Vec<u8>,
        /// Mounted disk fs for the Batch 15 file syscalls: the
        /// fake drives the REAL `crate::fs::DiskFs` over a
        /// `MockBlockDevice`, so the write path — open with
        /// `O_CREAT`, splice, dirty-block flush — is tested, not
        /// mocked. `None` means no disk mounted: `open` falls
        /// back to the ramdisk and `write` is `-EBADF`, exactly
        /// like the kernel's installed wrappers.
        disk: Option<crate::fs::DiskFs>,
        /// This task's fd table (Batch 14): the same shape as
        /// the scheduler's per-task table, kept local because
        /// the host has no scheduler running.
        fds: [Option<rustos_scheduler::OpenFile>; rustos_scheduler::MAX_OPEN_FILES],
        /// Staged input events (Desktop Phase 1): the fake's
        /// half of the kernel's input ring — tests stage events
        /// here (the trap handler's push side) and the
        /// dispatcher pops them through `input_try_poll` (the
        /// syscall's pop side). FIFO, oldest first.
        input: alloc::collections::VecDeque<InputEvent>,
        /// Fake framebuffer for the Desktop Phase 2 blit tests:
        /// `fb_width` x `fb_height` Bgr pixels. The fake's
        /// `fb_blit` copies into it (bounds-checked against its
        /// own geometry, like the real GPU — the copy math is
        /// the real `gpu::copy_rect_into`); `compositor_pid`
        /// records the takeover (0 = none).
        fb: Vec<u32>,
        fb_width: u32,
        fb_height: u32,
        compositor_pid: u32,
        /// The fake's half of the kernel surface relay pool: the
        /// real [`crate::surfaces::SurfaceStore`], so the
        /// dispatcher tests drive the real pool logic through the
        /// real handlers.
        surfaces: crate::surfaces::SurfaceStore,
    }

    /// A staged sender, run while the receiver "sleeps" in
    /// `ipc_block_and_switch` (see [`TestDevices::block_hook`]).
    type BlockHook = Box<dyn FnMut(&mut TestDevices)>;

    impl TestDevices {
        fn new(pid: u32) -> Self {
            Self::with_user(pid, false)
        }

        /// A ring-3 caller: buffers are validated against the
        /// mapped user regions.
        fn new_user(pid: u32) -> Self {
            Self::with_user(pid, true)
        }

        fn with_user(pid: u32, user: bool) -> Self {
            Self {
                stdout: Vec::new(),
                stderr: Vec::new(),
                stdin: Vec::new(),
                pid,
                yielded: false,
                user,
                uptime_ms: 12340,
                ipc: rustos_ipc::Mailboxes::new(),
                block_hook: None,
                spawns: Vec::new(),
                fs_image: Vec::new(),
                disk: None,
                fds: [None; rustos_scheduler::MAX_OPEN_FILES],
                input: alloc::collections::VecDeque::new(),
                fb: alloc::vec![0u32; 64 * 48],
                fb_width: 64,
                fb_height: 48,
                compositor_pid: 0,
                surfaces: crate::surfaces::SurfaceStore::new(),
            }
        }

        /// Stage one input event for the `input_poll` tests
        /// (the trap handler's push side, faked).
        fn stage_input_event(&mut self, ev: InputEvent) {
            self.input.push_back(ev);
        }

        /// Install a ramdisk image for the file-syscall tests.
        fn with_fs_image(mut self, image: Vec<u8>) -> Self {
            self.fs_image = image;
            self
        }

        /// Mount a disk fs for the write-path tests: the image
        /// becomes a `Filesystem` plus a `MockBlockDevice` sized
        /// to it, at first LBA 0 — the same `DiskFs` the kernel
        /// installs, driven through the same `write_to_disk`.
        fn with_disk(mut self, image: Vec<u8>) -> Self {
            let sectors = (image.len() / 512) as u64;
            let fs = rustos_fs::Filesystem::open(image).unwrap();
            let dev = rustos_storage::block::MockBlockDevice::new(sectors);
            self.disk = Some(crate::fs::DiskFs::new(fs, Box::new(dev), 0));
            self
        }
    }

    impl SyscallDevices for TestDevices {
        fn write_stdout(&mut self, bytes: &[u8]) -> usize {
            self.stdout.extend_from_slice(bytes);
            bytes.len()
        }

        fn write_stderr(&mut self, bytes: &[u8]) -> usize {
            self.stderr.extend_from_slice(bytes);
            bytes.len()
        }

        fn read_stdin(&mut self, buf: &mut [u8]) -> Result<usize, i64> {
            if self.stdin.is_empty() {
                return Err(ERR_AGAIN);
            }
            let n = buf.len().min(self.stdin.len());
            buf[..n].copy_from_slice(&self.stdin[..n]);
            self.stdin.drain(..n);
            Ok(n)
        }

        fn uptime_ms(&self) -> u64 {
            self.uptime_ms
        }

        fn current_pid(&self) -> u32 {
            self.pid
        }

        fn is_user_caller(&self) -> bool {
            self.user
        }

        fn yield_now(&mut self) {
            self.yielded = true;
        }

        fn ipc_send(&mut self, dst_pid: u32, msg: &[u8]) -> Result<usize, i64> {
            crate::ipc::send_to(&mut self.ipc, dst_pid, msg)
        }

        fn ipc_try_recv(&mut self, buf: &mut [u8]) -> Result<usize, i64> {
            crate::ipc::try_recv_from(&mut self.ipc, self.pid, buf)
        }

        fn input_try_poll(&mut self, buf: &mut [u8]) -> Result<usize, i64> {
            // Desktop Phase 1: the fake's half of the kernel's
            // input ring — pop the oldest staged event into the
            // first INPUT_EVENT_LEN bytes and return 1 (one
            // event delivered), or -EAGAIN when the queue is
            // empty. A buffer shorter than one event is -EINVAL
            // (the handler checks first, so this is
            // belt-and-braces for a direct trait caller).
            let Some(ev) = self.input.pop_front() else {
                return Err(ERR_AGAIN);
            };
            let Some(slot) = buf.get_mut(..INPUT_EVENT_LEN) else {
                self.input.push_front(ev);
                return Err(ERR_INVAL);
            };
            slot.copy_from_slice(&ev.to_bytes());
            Ok(1)
        }

        fn fb_takeover(&mut self) -> Result<u64, i64> {
            // Desktop Phase 2: the fake's half of the takeover —
            // one compositor at a time, idempotent for the owner
            // (the same rule as `gpu::take_over`, over the fake's
            // pid instead of the GPU static).
            if self.compositor_pid != 0 && self.compositor_pid != self.pid {
                return Err(ERR_BUSY);
            }
            self.compositor_pid = self.pid;
            Ok(0)
        }

        fn fb_blit(&mut self, pixels: &[u8], x: u32, y: u32, w: u32, h: u32) -> Result<u64, i64> {
            // Desktop Phase 2: only the registered compositor
            // blits; the copy itself is the real
            // `gpu::copy_rect_into` over the fake's framebuffer
            // (its own 64x48 geometry — the bounds check is the
            // same rule as the live `gpu::blit`).
            if self.compositor_pid != self.pid {
                return Err(ERR_PERM);
            }
            crate::arch::riscv64_gpu::copy_rect_into(
                &mut self.fb,
                self.fb_width as usize,
                pixels,
                x as usize,
                y as usize,
                w as usize,
                h as usize,
            )?;
            Ok(0)
        }

        fn surface_submit(
            &mut self,
            id: u64,
            x: u32,
            y: u32,
            w: u32,
            h: u32,
            z: u32,
            pixels: &[u8],
        ) -> Result<u64, i64> {
            // Desktop Phase 2: the id travels as u64 (the
            // register), the pool holds u32s — an id past u32 is
            // no surface at all (-ESRCH, never a truncation).
            let id = u32::try_from(id).map_err(|_| ERR_SRCH)?;
            Ok(self.surfaces.submit(self.pid, id, x, y, w, h, z, pixels)? as u64)
        }

        fn surface_destroy(&mut self, id: u64) -> Result<u64, i64> {
            let id = u32::try_from(id).map_err(|_| ERR_SRCH)?;
            self.surfaces.destroy(self.pid, id)?;
            Ok(0)
        }

        fn surface_read(&mut self, id: u64, buf: &mut [u8]) -> Result<usize, i64> {
            // Desktop Phase 2: compositor-only, like the live
            // devices — the pool itself does not know who the
            // compositor is, so the gate lives here.
            if self.compositor_pid != self.pid {
                return Err(ERR_PERM);
            }
            let id = u32::try_from(id).map_err(|_| ERR_SRCH)?;
            self.surfaces.read(id, buf)
        }

        fn ipc_block_and_switch(&mut self) {
            // No real scheduler on the host: run the staged
            // sender (if any) inline, then return — the handler
            // loop re-checks the mailbox, exactly as it would
            // after a real wake.
            if let Some(mut hook) = self.block_hook.take() {
                hook(self);
                self.block_hook = Some(hook);
            }
        }

        fn spawn(&mut self, name: &str) -> Result<u32, i64> {
            self.spawns.push(name.to_string());
            match name {
                "hello" => Ok(4),
                "sh" => Ok(3),
                _ => Err(ERR_SRCH),
            }
        }

        fn fs_open(&mut self, path: &str, flags: u64) -> Result<u64, i64> {
            // The disk wins when mounted (Batch 15) — the real
            // `open_in_disk` over the fake's `DiskFs`; otherwise
            // the real fs functions over the fake's image. No
            // ramdisk installed is -ENOENT, exactly like the
            // kernel's `open_installed`.
            let entry = if let Some(disk) = self.disk.as_mut() {
                crate::fs::open_in_disk(disk.fs_mut(), path, flags)?
            } else {
                if self.fs_image.is_empty() {
                    return Err(ERR_NOENT);
                }
                crate::fs::open_in(&self.fs_image, path, flags)?
            };
            // Allocate the lowest free slot, like the scheduler's
            // per-task table (see `rustos_scheduler::Task`).
            for (i, slot) in self.fds.iter_mut().enumerate() {
                if slot.is_none() {
                    *slot = Some(entry);
                    return Ok(rustos_scheduler::FIRST_FD + i as u64);
                }
            }
            Err(ERR_MFILE)
        }

        fn fs_read(&mut self, fd: u64, buf: &mut [u8]) -> Result<usize, i64> {
            let slot = match fd.checked_sub(rustos_scheduler::FIRST_FD) {
                Some(s) if (s as usize) < rustos_scheduler::MAX_OPEN_FILES => s as usize,
                _ => return Err(ERR_BADF),
            };
            let Some(entry) = self.fds[slot] else {
                return Err(ERR_BADF);
            };
            let (n, entry) = if let Some(disk) = self.disk.as_ref() {
                crate::fs::read_in(disk.fs().image(), entry, buf)?
            } else {
                if self.fs_image.is_empty() {
                    return Err(ERR_NOENT);
                }
                crate::fs::read_in(&self.fs_image, entry, buf)?
            };
            self.fds[slot] = Some(entry);
            Ok(n)
        }

        fn fs_write(&mut self, fd: u64, buf: &[u8]) -> Result<usize, i64> {
            let slot = match fd.checked_sub(rustos_scheduler::FIRST_FD) {
                Some(s) if (s as usize) < rustos_scheduler::MAX_OPEN_FILES => s as usize,
                _ => return Err(ERR_BADF),
            };
            let Some(entry) = self.fds[slot] else {
                return Err(ERR_BADF);
            };
            // No disk mounted is -EBADF — a ramdisk fd, or any fd
            // on a ramdisk-only boot (Batch 15).
            let Some(disk) = self.disk.as_mut() else {
                return Err(ERR_BADF);
            };
            let (n, entry) = crate::fs::write_to_disk(disk, entry, buf)?;
            self.fds[slot] = Some(entry);
            Ok(n)
        }

        fn fs_close(&mut self, fd: u64) -> Result<(), i64> {
            let slot = fd.checked_sub(rustos_scheduler::FIRST_FD).unwrap_or(u64::MAX) as usize;
            if slot >= rustos_scheduler::MAX_OPEN_FILES || self.fds[slot].is_none() {
                return Err(ERR_BADF);
            }
            self.fds[slot] = None;
            Ok(())
        }
    }

    #[test]
    fn numbers_match_libc_and_process_exactly() {
        // The values rustos-libc documents and rustos-process
        // dispatches on. If any of these change, every userspace
        // program breaks silently — pin them here.
        assert_eq!(SYS_READ, 0);
        assert_eq!(SYS_WRITE, 1);
        assert_eq!(SYS_OPEN, 2);
        assert_eq!(SYS_CLOSE, 3);
        assert_eq!(SYS_YIELD, 24);
        assert_eq!(SYS_GETPID, 39);
        assert_eq!(SYS_SPAWN, 57);
        assert_eq!(SYS_EXIT, 60);
        assert_eq!(SYS_WAIT, 61);
        // RustOS-private: uptime is the first slot in the 1000 range.
        assert_eq!(SYS_UPTIME, 1000);
        // Batch 12: IPC takes the next three private slots.
        assert_eq!(SYS_MSG_SEND, 1001);
        assert_eq!(SYS_MSG_RECV, 1002);
        assert_eq!(SYS_MSG_TRY_RECV, 1003);
        // Phase 7 (RISC-V port): ping takes the next slot.
        assert_eq!(SYS_PING, 1004);
        // Desktop Phase 1: input_poll takes the next slot.
        assert_eq!(SYS_INPUT_POLL, 1005);
        // Desktop Phase 2: the compositor calls take the next
        // five slots.
        assert_eq!(SYS_FB_TAKEOVER, 1006);
        assert_eq!(SYS_FB_BLIT, 1007);
        assert_eq!(SYS_SURFACE_SUBMIT, 1008);
        assert_eq!(SYS_SURFACE_DESTROY, 1009);
        assert_eq!(SYS_SURFACE_READ, 1010);
        // Desktop Phase 3: focus + task list take the next two
        // slots.
        assert_eq!(SYS_FOCUS_SET, 1011);
        assert_eq!(SYS_TASK_LIST, 1012);
        assert_eq!(TASK_INFO_LEN, 24);
        assert_eq!(INPUT_EVENT_LEN, 12);
        assert_eq!(FD_STDIN, 0);
        assert_eq!(FD_STDOUT, 1);
        assert_eq!(FD_STDERR, 2);
        // And they are the same constants rustos-process exports
        // (this crate re-exports them, so this is belt-and-braces).
        assert_eq!(SYS_WRITE, rustos_process::syscall::SYS_WRITE);
        assert_eq!(SYS_EXIT, rustos_process::syscall::SYS_EXIT);
        // Errnos are the negative values the kernel returns.
        assert_eq!(ERR_NOENT, -2);
        assert_eq!(ERR_SRCH, -3);
        assert_eq!(ERR_BADF, -9);
        assert_eq!(ERR_AGAIN, -11);
        assert_eq!(ERR_INVAL, -22);
        assert_eq!(ERR_NOTDIR, -20);
        assert_eq!(ERR_ISDIR, -21);
        assert_eq!(ERR_MFILE, -24);
        assert_eq!(ERR_NOSYS, -38);
        assert_eq!(ERR_FAULT, -14);
        assert_eq!(ERR_IO, -5);
        assert_eq!(ERR_TIMEDOUT, -110);
        assert_eq!(ERR_HOSTUNREACH, -113);
    }

    #[test]
    fn dispatch_table_matches_the_abi_and_is_sorted() {
        // The table is the ABI, in kernel form: same numbers,
        // same names, same order as rustos-syscall's
        // ALL_SYSCALLS — a row added to one and not the other is
        // a drift that breaks every program using the new call.
        assert_eq!(DISPATCH_TABLE.len(), ALL_SYSCALLS.len());
        for (i, (n, name)) in ALL_SYSCALLS.iter().enumerate() {
            assert_eq!(DISPATCH_TABLE[i].0, *n);
            assert_eq!(DISPATCH_TABLE[i].1, *name);
            assert_eq!(syscall_name(*n), *name);
        }
        // Sorted (binary search needs it) and complete: every
        // defined number resolves to a handler, every unknown
        // number misses.
        let mut prev = 0u64;
        for (i, (n, _, _)) in DISPATCH_TABLE.iter().enumerate() {
            if i > 0 {
                assert!(*n > prev);
            }
            prev = *n;
            assert!(lookup(DISPATCH_TABLE, *n).is_some());
        }
        assert!(lookup(DISPATCH_TABLE, 4).is_none());
        assert!(lookup(DISPATCH_TABLE, 999).is_none());
        // 1012 was the unknown probe here until Desktop Phase 3
        // defined focus_set (1011) and task_list (1012); the next
        // free slot is 1013.
        assert!(lookup(DISPATCH_TABLE, 1005).is_some());
        assert!(lookup(DISPATCH_TABLE, 1006).is_some());
        assert!(lookup(DISPATCH_TABLE, 1007).is_some());
        assert!(lookup(DISPATCH_TABLE, 1008).is_some());
        assert!(lookup(DISPATCH_TABLE, 1009).is_some());
        assert!(lookup(DISPATCH_TABLE, 1010).is_some());
        assert!(lookup(DISPATCH_TABLE, 1011).is_some());
        assert!(lookup(DISPATCH_TABLE, 1012).is_some());
        assert!(lookup(DISPATCH_TABLE, 1013).is_none());
    }

    #[test]
    fn dispatch_ping_reports_no_network_on_the_default_devices() {
        // The host fake devices do not override `ping`, so the
        // trait default answers -ENOSYS — the x86 kernel's
        // behaviour too (it has no net device).
        let mut dev = TestDevices::new(2);
        let target = u32::from_be_bytes([10, 0, 2, 2]) as u64;
        assert_eq!(
            dispatch(SYS_PING, target, 0, 0, &mut dev),
            SyscallOutcome::Returned(ERR_NOSYS)
        );
    }

    #[test]
    fn dispatch_fb_takeover_is_single_owner_and_idempotent() {
        // Desktop Phase 2: the first caller registers (0), the
        // same caller re-taking over is success (idempotent —
        // the init-restart path), and a second caller is -EBUSY.
        // The fake's pid is the caller, so a second devices
        // object stands in for the second task — but the
        // takeover state lives in the devices, so the two tasks
        // need one shared fake: the test switches `dev.pid`
        // instead (the pid is just the current-pid source).
        let mut dev = TestDevices::new(6);
        assert_eq!(
            dispatch(SYS_FB_TAKEOVER, 0, 0, 0, &mut dev),
            SyscallOutcome::Returned(0)
        );
        assert_eq!(
            dispatch(SYS_FB_TAKEOVER, 0, 0, 0, &mut dev),
            SyscallOutcome::Returned(0)
        );
        dev.pid = 4;
        assert_eq!(
            dispatch(SYS_FB_TAKEOVER, 0, 0, 0, &mut dev),
            SyscallOutcome::Returned(ERR_BUSY)
        );
        dev.pid = 6;
        assert_eq!(
            dispatch(SYS_FB_TAKEOVER, 0, 0, 0, &mut dev),
            SyscallOutcome::Returned(0)
        );
    }

    #[test]
    fn dispatch_fb_blit_copies_pixels_and_rejects_bad_calls() {
        // Desktop Phase 2: a 2x2 Bgr rect at (1, 1) lands in the
        // fake's framebuffer, pixel-exact — and only for the
        // registered compositor.
        let mut dev = TestDevices::new(6);
        let px: Vec<u8> = [0x11u32, 0x22, 0x33, 0x44]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let packed = rustos_syscall::pack_blit_rect(1, 1, 2, 2);
        // Not the compositor yet: -EPERM, nothing written.
        assert_eq!(
            dispatch(
                SYS_FB_BLIT,
                px.as_ptr() as u64,
                px.len() as u64,
                packed,
                &mut dev
            ),
            SyscallOutcome::Returned(ERR_PERM)
        );
        assert_eq!(dev.fb, vec![0u32; 64 * 48]);
        // Take over, then the same blit lands.
        assert_eq!(
            dispatch(SYS_FB_TAKEOVER, 0, 0, 0, &mut dev),
            SyscallOutcome::Returned(0)
        );
        assert_eq!(
            dispatch(
                SYS_FB_BLIT,
                px.as_ptr() as u64,
                px.len() as u64,
                packed,
                &mut dev
            ),
            SyscallOutcome::Returned(0)
        );
        // The fake framebuffer is 64 wide: row 1 starts at 64.
        assert_eq!(dev.fb[64 + 1], 0x11);
        assert_eq!(dev.fb[64 + 2], 0x22);
        assert_eq!(dev.fb[128 + 1], 0x33);
        assert_eq!(dev.fb[128 + 2], 0x44);
        assert_eq!(dev.fb[0], 0);
        // A short buffer is -EINVAL (checked before the copy).
        assert_eq!(
            dispatch(
                SYS_FB_BLIT,
                px.as_ptr() as u64,
                8,
                packed,
                &mut dev
            ),
            SyscallOutcome::Returned(ERR_INVAL)
        );
        // An out-of-screen rect is -EINVAL.
        let off = rustos_syscall::pack_blit_rect(63, 0, 2, 2);
        assert_eq!(
            dispatch(
                SYS_FB_BLIT,
                px.as_ptr() as u64,
                px.len() as u64,
                off,
                &mut dev
            ),
            SyscallOutcome::Returned(ERR_INVAL)
        );
        // An oversize rect (over the screen's pixels) is -EINVAL
        // before any dereference — a null pointer with an
        // oversize rect is still -EINVAL, not -EFAULT.
        let big = rustos_syscall::pack_blit_rect(0, 0, 1024, 769);
        assert_eq!(
            dispatch(SYS_FB_BLIT, 0, 1 << 20, big, &mut dev),
            SyscallOutcome::Returned(ERR_INVAL)
        );
        // A zero-sized rect is -EINVAL; a null buffer with a good
        // rect is -EFAULT.
        let zero = rustos_syscall::pack_blit_rect(0, 0, 0, 2);
        assert_eq!(
            dispatch(
                SYS_FB_BLIT,
                px.as_ptr() as u64,
                px.len() as u64,
                zero,
                &mut dev
            ),
            SyscallOutcome::Returned(ERR_INVAL)
        );
        assert_eq!(
            dispatch(SYS_FB_BLIT, 0, px.len() as u64, packed, &mut dev),
            SyscallOutcome::Returned(ERR_FAULT)
        );
    }

    #[test]
    fn dispatch_fb_blit_user_buffer_must_be_mapped() {
        // A ring-3 caller whose pixel buffer lies in a registered
        // user region blits fine; one whose buffer lies nowhere
        // mapped gets -EFAULT and nothing is written.
        let px: Vec<u8> = [0x55u32; 4]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let packed = rustos_syscall::pack_blit_rect(0, 0, 2, 2);
        let mut dev = TestDevices::new_user(6);
        crate::userspace::register_user_region(
            px.as_ptr() as u64,
            px.as_ptr() as u64 + px.len() as u64,
        );
        assert_eq!(
            dispatch(SYS_FB_TAKEOVER, 0, 0, 0, &mut dev),
            SyscallOutcome::Returned(0)
        );
        assert_eq!(
            dispatch(
                SYS_FB_BLIT,
                px.as_ptr() as u64,
                px.len() as u64,
                packed,
                &mut dev
            ),
            SyscallOutcome::Returned(0)
        );
        assert_eq!(dev.fb[0], 0x55);
        // Same bytes, unmapped address: -EFAULT.
        let mut dev = TestDevices::new_user(6);
        assert_eq!(
            dispatch(SYS_FB_TAKEOVER, 0, 0, 0, &mut dev),
            SyscallOutcome::Returned(0)
        );
        assert_eq!(
            dispatch(SYS_FB_BLIT, 0x1234, px.len() as u64, packed, &mut dev),
            SyscallOutcome::Returned(ERR_FAULT)
        );
    }

    #[test]
    fn dispatch_surface_submit_allocate_update_and_errors() {
        // Desktop Phase 2: allocate (id 0 -> 1), update the
        // caller's own surface, and every error the pool can give.
        let mut dev = TestDevices::new(4);
        let px: Vec<u8> = [0xAABBCCDDu32; 4]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let geom = rustos_syscall::pack_surface_geom(10, 20, 2, 2, 3);
        // Allocate: the return is the new id.
        assert_eq!(
            dispatch(SYS_SURFACE_SUBMIT, 0, geom, px.as_ptr() as u64, &mut dev),
            SyscallOutcome::Returned(1)
        );
        // Update the same surface (same owner): the id comes back.
        let px2: Vec<u8> = [0x11223344u32; 4]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        assert_eq!(
            dispatch(SYS_SURFACE_SUBMIT, 1, geom, px2.as_ptr() as u64, &mut dev),
            SyscallOutcome::Returned(1)
        );
        assert_eq!(dev.surfaces.get(1).unwrap().pixels, vec![0x11223344; 4]);
        // Another task's id is -EPERM.
        dev.pid = 5;
        assert_eq!(
            dispatch(SYS_SURFACE_SUBMIT, 1, geom, px.as_ptr() as u64, &mut dev),
            SyscallOutcome::Returned(ERR_PERM)
        );
        // An unknown id is -ESRCH.
        assert_eq!(
            dispatch(SYS_SURFACE_SUBMIT, 99, geom, px.as_ptr() as u64, &mut dev),
            SyscallOutcome::Returned(ERR_SRCH)
        );
        // Oversize geometry is -EFBIG before any dereference (a
        // null pointer with an oversize rect is still -EFBIG).
        let big = rustos_syscall::pack_surface_geom(0, 0, 257, 1, 0);
        assert_eq!(
            dispatch(SYS_SURFACE_SUBMIT, 0, big, 0, &mut dev),
            SyscallOutcome::Returned(ERR_FBIG)
        );
        // A zero-sized surface is -EINVAL; a null buffer with
        // good geometry is -EFAULT.
        let zero = rustos_syscall::pack_surface_geom(0, 0, 0, 1, 0);
        assert_eq!(
            dispatch(SYS_SURFACE_SUBMIT, 0, zero, px.as_ptr() as u64, &mut dev),
            SyscallOutcome::Returned(ERR_INVAL)
        );
        assert_eq!(
            dispatch(SYS_SURFACE_SUBMIT, 0, geom, 0, &mut dev),
            SyscallOutcome::Returned(ERR_FAULT)
        );
    }

    #[test]
    fn dispatch_surface_pool_full_is_enospc() {
        // Eight surfaces fill the pool; the ninth allocate is
        // -ENOSPC — but updating an existing one still works.
        let mut dev = TestDevices::new(4);
        let px: Vec<u8> = [0u8; 4].to_vec();
        let geom = rustos_syscall::pack_surface_geom(0, 0, 1, 1, 0);
        for expect in 1..=8 {
            assert_eq!(
                dispatch(SYS_SURFACE_SUBMIT, 0, geom, px.as_ptr() as u64, &mut dev),
                SyscallOutcome::Returned(expect)
            );
        }
        assert_eq!(
            dispatch(SYS_SURFACE_SUBMIT, 0, geom, px.as_ptr() as u64, &mut dev),
            SyscallOutcome::Returned(ERR_NOSPC)
        );
        assert_eq!(
            dispatch(SYS_SURFACE_SUBMIT, 1, geom, px.as_ptr() as u64, &mut dev),
            SyscallOutcome::Returned(1)
        );
    }

    #[test]
    fn dispatch_surface_destroy_enforces_ownership() {
        let mut dev = TestDevices::new(4);
        let px: Vec<u8> = [0u8; 4].to_vec();
        let geom = rustos_syscall::pack_surface_geom(0, 0, 1, 1, 0);
        assert_eq!(
            dispatch(SYS_SURFACE_SUBMIT, 0, geom, px.as_ptr() as u64, &mut dev),
            SyscallOutcome::Returned(1)
        );
        // Another task's surface is -EPERM; unknown is -ESRCH.
        dev.pid = 5;
        assert_eq!(
            dispatch(SYS_SURFACE_DESTROY, 1, 0, 0, &mut dev),
            SyscallOutcome::Returned(ERR_PERM)
        );
        assert_eq!(
            dispatch(SYS_SURFACE_DESTROY, 99, 0, 0, &mut dev),
            SyscallOutcome::Returned(ERR_SRCH)
        );
        // The owner destroys it; a second destroy is -ESRCH.
        dev.pid = 4;
        assert_eq!(
            dispatch(SYS_SURFACE_DESTROY, 1, 0, 0, &mut dev),
            SyscallOutcome::Returned(0)
        );
        assert_eq!(
            dispatch(SYS_SURFACE_DESTROY, 1, 0, 0, &mut dev),
            SyscallOutcome::Returned(ERR_SRCH)
        );
    }

    #[test]
    fn dispatch_surface_read_probes_reads_and_gates_on_compositor() {
        // Desktop Phase 2: the compositor reads a surface the
        // shell submitted — header + pixels, exact — and the
        // probe, the short-buffer error, and the gates around it.
        let mut dev = TestDevices::new(4);
        let px: Vec<u8> = [0x01020304u32, 0x05060708]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let geom = rustos_syscall::pack_surface_geom(10, 20, 2, 1, 7);
        assert_eq!(
            dispatch(SYS_SURFACE_SUBMIT, 0, geom, px.as_ptr() as u64, &mut dev),
            SyscallOutcome::Returned(1)
        );
        // Not the compositor: -EPERM, even for a probe.
        let mut probe = [0u8; 0];
        assert_eq!(
            dispatch(
                SYS_SURFACE_READ,
                1,
                probe.as_mut_ptr() as u64,
                0,
                &mut dev
            ),
            SyscallOutcome::Returned(ERR_PERM)
        );
        // Become the compositor (pid 6) and probe: the total size.
        dev.pid = 6;
        assert_eq!(
            dispatch(SYS_FB_TAKEOVER, 0, 0, 0, &mut dev),
            SyscallOutcome::Returned(0)
        );
        assert_eq!(
            dispatch(
                SYS_SURFACE_READ,
                1,
                probe.as_mut_ptr() as u64,
                0,
                &mut dev
            ),
            SyscallOutcome::Returned(SURFACE_HEADER_LEN as i64 + 8)
        );
        // A short buffer is -EINVAL, and the surface stays.
        let mut short = [0u8; 10];
        assert_eq!(
            dispatch(
                SYS_SURFACE_READ,
                1,
                short.as_mut_ptr() as u64,
                short.len() as u64,
                &mut dev
            ),
            SyscallOutcome::Returned(ERR_INVAL)
        );
        // A full buffer: header + pixels, exact.
        let mut buf = [0u8; SURFACE_HEADER_LEN + 8];
        assert_eq!(
            dispatch(
                SYS_SURFACE_READ,
                1,
                buf.as_mut_ptr() as u64,
                buf.len() as u64,
                &mut dev
            ),
            SyscallOutcome::Returned(SURFACE_HEADER_LEN as i64 + 8)
        );
        let header = rustos_syscall::SurfaceHeader::from_bytes(
            buf[..SURFACE_HEADER_LEN].try_into().unwrap(),
        );
        assert_eq!(
            header,
            // The header carries the submitting pid (4) as its
            // owner (Desktop Phase 3 — the click-to-focus target).
            rustos_syscall::SurfaceHeader::new(1, 10, 20, 2, 1, 7, 4)
        );
        assert_eq!(&buf[SURFACE_HEADER_LEN..], &px[..]);
        // An unknown id is -ESRCH; a null buffer is -EFAULT.
        assert_eq!(
            dispatch(
                SYS_SURFACE_READ,
                99,
                buf.as_mut_ptr() as u64,
                buf.len() as u64,
                &mut dev
            ),
            SyscallOutcome::Returned(ERR_SRCH)
        );
        assert_eq!(
            dispatch(SYS_SURFACE_READ, 1, 0, 4, &mut dev),
            SyscallOutcome::Returned(ERR_FAULT)
        );
    }

    #[test]
    fn dispatch_compositor_flow_end_to_end_across_tasks() {
        // Desktop Phase 2, the whole relay through the REAL
        // dispatcher and the REAL pool: the shell (pid 4)
        // submits a 2x1 surface, the compositor (pid 6) takes
        // over, reads it, and blits it to the framebuffer — the
        // cross-task path the `rect` builtin + compositor loop
        // run on the box, with the pid switch standing in for
        // the task switch.
        let mut dev = TestDevices::new(4);
        let px: Vec<u8> = [0x00FF0000u32, 0x0000FF00]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let geom = rustos_syscall::pack_surface_geom(2, 3, 2, 1, 0);
        assert_eq!(
            dispatch(SYS_SURFACE_SUBMIT, 0, geom, px.as_ptr() as u64, &mut dev),
            SyscallOutcome::Returned(1)
        );
        // The compositor takes over and reads the surface.
        dev.pid = 6;
        assert_eq!(
            dispatch(SYS_FB_TAKEOVER, 0, 0, 0, &mut dev),
            SyscallOutcome::Returned(0)
        );
        let mut buf = [0u8; SURFACE_HEADER_LEN + 8];
        assert_eq!(
            dispatch(
                SYS_SURFACE_READ,
                1,
                buf.as_mut_ptr() as u64,
                buf.len() as u64,
                &mut dev
            ),
            SyscallOutcome::Returned(SURFACE_HEADER_LEN as i64 + 8)
        );
        // Blit the pixels (past the header) at the surface's
        // geometry: they land in the fake framebuffer.
        let packed = rustos_syscall::pack_blit_rect(2, 3, 2, 1);
        assert_eq!(
            dispatch(
                SYS_FB_BLIT,
                buf.as_ptr() as u64 + SURFACE_HEADER_LEN as u64,
                8,
                packed,
                &mut dev
            ),
            SyscallOutcome::Returned(0)
        );
        assert_eq!(dev.fb[3 * 64 + 2], 0x00FF0000);
        assert_eq!(dev.fb[3 * 64 + 3], 0x0000FF00);
        // The shell can no longer blit (it is not the
        // compositor) — but it can still submit.
        dev.pid = 4;
        assert_eq!(
            dispatch(
                SYS_FB_BLIT,
                px.as_ptr() as u64,
                px.len() as u64,
                packed,
                &mut dev
            ),
            SyscallOutcome::Returned(ERR_PERM)
        );
        assert_eq!(
            dispatch(SYS_SURFACE_SUBMIT, 0, geom, px.as_ptr() as u64, &mut dev),
            SyscallOutcome::Returned(2)
        );
    }

    #[test]
    fn dispatch_msg_send_routes_and_reports_errors() {
        let mut dev = TestDevices::new(2);
        dev.ipc.create(2);
        dev.ipc.create(3);
        let msg = b"hello ipc";
        // A send to a live mailbox returns the byte count and
        // queues the message for the receiver.
        assert_eq!(
            dispatch(SYS_MSG_SEND, 3, msg.as_ptr() as u64, msg.len() as u64, &mut dev),
            SyscallOutcome::Returned(9)
        );
        assert_eq!(dev.ipc.len(3), Some(1));
        // Unknown pid: -ESRCH. Full mailbox: -EAGAIN. Empty or
        // over-long message: -EINVAL (before the buffer is read —
        // a null pointer with a bad length is still -EINVAL, not
        // -EFAULT). Null buffer with a good length: -EFAULT.
        assert_eq!(
            dispatch(SYS_MSG_SEND, 99, msg.as_ptr() as u64, msg.len() as u64, &mut dev),
            SyscallOutcome::Returned(ERR_SRCH)
        );
        assert_eq!(
            dispatch(SYS_MSG_SEND, 3, msg.as_ptr() as u64, 0, &mut dev),
            SyscallOutcome::Returned(ERR_INVAL)
        );
        assert_eq!(
            dispatch(SYS_MSG_SEND, 3, 0, 0, &mut dev),
            SyscallOutcome::Returned(ERR_INVAL)
        );
        assert_eq!(
            dispatch(SYS_MSG_SEND, 3, msg.as_ptr() as u64, 257, &mut dev),
            SyscallOutcome::Returned(ERR_INVAL)
        );
        assert_eq!(
            dispatch(SYS_MSG_SEND, 3, 0, 4, &mut dev),
            SyscallOutcome::Returned(ERR_FAULT)
        );
        // Fill the receiver's mailbox: the 9th send is -EAGAIN.
        for _ in 0..7 {
            assert_eq!(
                dispatch(SYS_MSG_SEND, 3, msg.as_ptr() as u64, msg.len() as u64, &mut dev),
                SyscallOutcome::Returned(9)
            );
        }
        assert_eq!(
            dispatch(SYS_MSG_SEND, 3, msg.as_ptr() as u64, msg.len() as u64, &mut dev),
            SyscallOutcome::Returned(ERR_AGAIN)
        );
    }

    #[test]
    fn dispatch_msg_try_recv_delivers_whole_messages_or_eagain() {
        let mut dev = TestDevices::new(3);
        dev.ipc.create(3);
        let mut buf = [0u8; 32];
        // Empty mailbox: -EAGAIN, buffer untouched.
        assert_eq!(
            dispatch(SYS_MSG_TRY_RECV, buf.as_mut_ptr() as u64, buf.len() as u64, 0, &mut dev),
            SyscallOutcome::Returned(ERR_AGAIN)
        );
        assert_eq!(buf[0], 0);
        // A queued message is delivered whole, in order.
        dev.ipc.send_to(3, b"hello").unwrap();
        dev.ipc.send_to(3, b"bye").unwrap();
        assert_eq!(
            dispatch(SYS_MSG_TRY_RECV, buf.as_mut_ptr() as u64, buf.len() as u64, 0, &mut dev),
            SyscallOutcome::Returned(5)
        );
        assert_eq!(&buf[..5], b"hello");
        // Too-small buffer: -EINVAL, and the message stays queued
        // for a bigger buffer (no half-delivery).
        let mut small = [0u8; 2];
        assert_eq!(
            dispatch(SYS_MSG_TRY_RECV, small.as_mut_ptr() as u64, small.len() as u64, 0, &mut dev),
            SyscallOutcome::Returned(ERR_INVAL)
        );
        assert_eq!(
            dispatch(SYS_MSG_TRY_RECV, buf.as_mut_ptr() as u64, buf.len() as u64, 0, &mut dev),
            SyscallOutcome::Returned(3)
        );
        assert_eq!(&buf[..3], b"bye");
        // Drained: -EAGAIN again. Null buffer: -EFAULT.
        assert_eq!(
            dispatch(SYS_MSG_TRY_RECV, buf.as_mut_ptr() as u64, buf.len() as u64, 0, &mut dev),
            SyscallOutcome::Returned(ERR_AGAIN)
        );
        assert_eq!(
            dispatch(SYS_MSG_TRY_RECV, 0, 4, 0, &mut dev),
            SyscallOutcome::Returned(ERR_FAULT)
        );
    }

    #[test]
    fn dispatch_ipc_exchange_sender_wakes_blocked_receiver() {
        // The exchange proof, through the REAL dispatcher and the
        // REAL mailbox model: the receiver (pid 2) calls the
        // blocking `msg_recv` on an empty mailbox; its block hook
        // runs the sender (pid 3) — a `msg_send` through the same
        // dispatcher, into the same mailboxes — while the
        // receiver "sleeps"; the receiver resumes and returns the
        // message. The scheduler itself is faked (no real context
        // switch on the host); the block/wake bookkeeping is the
        // scheduler crate's own tested `block`/`unblock`, and the
        // on-box boot log is the final proof.
        let mut dev = TestDevices::new(2);
        dev.ipc.create(2);
        dev.ipc.create(3);
        let msg = b"hello from pid 3";
        let ptr = msg.as_ptr() as u64;
        let len = msg.len() as u64;
        dev.block_hook = Some(Box::new(move |d: &mut TestDevices| {
            // The sender runs while the receiver sleeps: its
            // send goes through the same dispatcher and the same
            // mailbox table (the current pid is the receiver's
            // here, but `msg_send` is addressed by destination
            // pid, so that does not matter).
            let out = dispatch(SYS_MSG_SEND, 2, ptr, len, d);
            assert_eq!(out, SyscallOutcome::Returned(len as i64));
        }));
        let mut buf = [0u8; 64];
        assert_eq!(
            dispatch(SYS_MSG_RECV, buf.as_mut_ptr() as u64, buf.len() as u64, 0, &mut dev),
            SyscallOutcome::Returned(16)
        );
        assert_eq!(&buf[..16], b"hello from pid 3");
        // The mailbox is drained: a try_recv now is -EAGAIN.
        assert_eq!(
            dispatch(SYS_MSG_TRY_RECV, buf.as_mut_ptr() as u64, buf.len() as u64, 0, &mut dev),
            SyscallOutcome::Returned(ERR_AGAIN)
        );
    }

    #[test]
    fn dispatch_msg_recv_too_small_buffer_never_blocks() {
        // A queued message bigger than the buffer is -EINVAL at
        // once — the handler must not park the task on a buffer
        // that can never hold the message. The hook would panic
        // if the handler blocked (it is never installed here, so
        // a block would be a silent no-op instead — the
        // assertion below is the real check: the call returns
        // -EINVAL, not a message, and the message stays queued).
        let mut dev = TestDevices::new(3);
        dev.ipc.create(3);
        dev.ipc.send_to(3, b"hello").unwrap();
        let mut small = [0u8; 3];
        assert_eq!(
            dispatch(SYS_MSG_RECV, small.as_mut_ptr() as u64, small.len() as u64, 0, &mut dev),
            SyscallOutcome::Returned(ERR_INVAL)
        );
        assert_eq!(dev.ipc.len(3), Some(1));
        let mut buf = [0u8; 32];
        assert_eq!(
            dispatch(SYS_MSG_RECV, buf.as_mut_ptr() as u64, buf.len() as u64, 0, &mut dev),
            SyscallOutcome::Returned(5)
        );
        assert_eq!(&buf[..5], b"hello");
    }

    #[test]
    fn dispatch_write_goes_to_stdout_and_stderr() {
        let mut dev = TestDevices::new(0);
        let msg = b"hello";
        assert_eq!(
            dispatch(SYS_WRITE, FD_STDOUT, msg.as_ptr() as u64, msg.len() as u64, &mut dev),
            SyscallOutcome::Returned(5)
        );
        assert_eq!(dev.stdout, b"hello");
        assert_eq!(
            dispatch(SYS_WRITE, FD_STDERR, msg.as_ptr() as u64, msg.len() as u64, &mut dev),
            SyscallOutcome::Returned(5)
        );
        assert_eq!(dev.stderr, b"hello");
        // Zero-length write is a no-op success.
        assert_eq!(
            dispatch(SYS_WRITE, FD_STDOUT, msg.as_ptr() as u64, 0, &mut dev),
            SyscallOutcome::Returned(0)
        );
        assert_eq!(dev.stdout.len(), 5);
    }

    #[test]
    fn dispatch_write_bad_fd_null_and_oversize_are_errors() {
        let mut dev = TestDevices::new(0);
        let msg = b"hi";
        assert_eq!(
            dispatch(SYS_WRITE, 9, msg.as_ptr() as u64, msg.len() as u64, &mut dev),
            SyscallOutcome::Returned(ERR_BADF)
        );
        assert_eq!(
            dispatch(SYS_WRITE, FD_STDOUT, 0, 4, &mut dev),
            SyscallOutcome::Returned(ERR_FAULT)
        );
        assert_eq!(
            dispatch(
                SYS_WRITE,
                FD_STDOUT,
                msg.as_ptr() as u64,
                (MAX_SYSCALL_LEN + 1) as u64,
                &mut dev
            ),
            SyscallOutcome::Returned(ERR_INVAL)
        );
        assert!(dev.stdout.is_empty());
    }

    #[test]
    fn dispatch_read_is_nonblocking_and_consumes_input() {
        let mut dev = TestDevices::new(0);
        // Nothing waiting: -EAGAIN, not EOF (0) and not a block.
        let mut buf = [0u8; 16];
        assert_eq!(
            dispatch(SYS_READ, FD_STDIN, buf.as_mut_ptr() as u64, 4, &mut dev),
            SyscallOutcome::Returned(ERR_AGAIN)
        );
        // Bytes waiting: they are delivered, up to len.
        dev.stdin.extend_from_slice(b"abc");
        assert_eq!(
            dispatch(SYS_READ, FD_STDIN, buf.as_mut_ptr() as u64, 2, &mut dev),
            SyscallOutcome::Returned(2)
        );
        assert_eq!(&buf[..2], b"ab");
        assert_eq!(
            dispatch(SYS_READ, FD_STDIN, buf.as_mut_ptr() as u64, 16, &mut dev),
            SyscallOutcome::Returned(1)
        );
        assert_eq!(buf[0], b'c');
        // Drained: -EAGAIN again.
        assert_eq!(
            dispatch(SYS_READ, FD_STDIN, buf.as_mut_ptr() as u64, 16, &mut dev),
            SyscallOutcome::Returned(ERR_AGAIN)
        );
        // Other fds are -EBADF; zero-length read is a no-op success.
        assert_eq!(
            dispatch(SYS_READ, 5, buf.as_mut_ptr() as u64, 4, &mut dev),
            SyscallOutcome::Returned(ERR_BADF)
        );
        assert_eq!(
            dispatch(SYS_READ, FD_STDIN, buf.as_mut_ptr() as u64, 0, &mut dev),
            SyscallOutcome::Returned(0)
        );
        // Null buffer with a real length is -EFAULT.
        assert_eq!(
            dispatch(SYS_READ, FD_STDIN, 0, 4, &mut dev),
            SyscallOutcome::Returned(ERR_FAULT)
        );
    }

    /// A ramdisk image for the file-syscall tests, built by the
    /// real `rustos-fs` builder: two files, one nested.
    fn seed_image() -> Vec<u8> {
        let mut fs = rustos_fs::Filesystem::create_mb(1).unwrap();
        fs.write_file("/hello.txt", b"Hello from RustOS!\n").unwrap();
        fs.write_file("/etc/motd", b"Welcome to RustOS.\n").unwrap();
        fs.into_image()
    }

    /// `open` a NUL-terminated path through the dispatcher.
    fn dispatch_open(dev: &mut TestDevices, path: &[u8], flags: u64) -> SyscallOutcome {
        dispatch(SYS_OPEN, path.as_ptr() as u64, flags, 0, dev)
    }

    #[test]
    fn dispatch_open_read_close_roundtrip_through_real_fs() {
        // The full file lifecycle through the REAL dispatcher and
        // the REAL fs functions: open hands out fd 3, reads stream
        // in chunks and hit EOF, close frees the slot, and every
        // use after close is -EBADF.
        let mut dev = TestDevices::new(3).with_fs_image(seed_image());
        let path = b"/hello.txt\0";
        assert_eq!(
            dispatch_open(&mut dev, path, 0),
            SyscallOutcome::Returned(3)
        );
        let mut buf = [0u8; 8];
        assert_eq!(
            dispatch(SYS_READ, 3, buf.as_mut_ptr() as u64, buf.len() as u64, &mut dev),
            SyscallOutcome::Returned(8)
        );
        assert_eq!(&buf, b"Hello fr");
        assert_eq!(
            dispatch(SYS_READ, 3, buf.as_mut_ptr() as u64, buf.len() as u64, &mut dev),
            SyscallOutcome::Returned(8)
        );
        assert_eq!(&buf, b"om RustO");
        assert_eq!(
            dispatch(SYS_READ, 3, buf.as_mut_ptr() as u64, buf.len() as u64, &mut dev),
            SyscallOutcome::Returned(3)
        );
        assert_eq!(&buf[..3], b"S!\n");
        assert_eq!(
            dispatch(SYS_READ, 3, buf.as_mut_ptr() as u64, buf.len() as u64, &mut dev),
            SyscallOutcome::Returned(0)
        );
        assert_eq!(
            dispatch(SYS_CLOSE, 3, 0, 0, &mut dev),
            SyscallOutcome::Returned(0)
        );
        // After close: read and close are both -EBADF, and the
        // slot is free again — the next open reuses fd 3.
        assert_eq!(
            dispatch(SYS_READ, 3, buf.as_mut_ptr() as u64, buf.len() as u64, &mut dev),
            SyscallOutcome::Returned(ERR_BADF)
        );
        assert_eq!(
            dispatch(SYS_CLOSE, 3, 0, 0, &mut dev),
            SyscallOutcome::Returned(ERR_BADF)
        );
        assert_eq!(
            dispatch_open(&mut dev, path, 0),
            SyscallOutcome::Returned(3)
        );
        // Stdio is never closable; an unopened fd is not either.
        assert_eq!(
            dispatch(SYS_CLOSE, 0, 0, 0, &mut dev),
            SyscallOutcome::Returned(ERR_BADF)
        );
        assert_eq!(
            dispatch(SYS_CLOSE, 2, 0, 0, &mut dev),
            SyscallOutcome::Returned(ERR_BADF)
        );
        assert_eq!(
            dispatch(SYS_CLOSE, 9, 0, 0, &mut dev),
            SyscallOutcome::Returned(ERR_BADF)
        );
    }

    #[test]
    fn dispatch_open_errors_match_the_fs() {
        // No ramdisk installed: every open is -ENOENT.
        let mut dev = TestDevices::new(3);
        assert_eq!(
            dispatch_open(&mut dev, b"/hello.txt\0", 0),
            SyscallOutcome::Returned(ERR_NOENT)
        );
        let mut dev = TestDevices::new(3).with_fs_image(seed_image());
        assert_eq!(
            dispatch_open(&mut dev, b"/nope.txt\0", 0),
            SyscallOutcome::Returned(ERR_NOENT)
        );
        // A directory without O_DIRECTORY is -EISDIR; a file with
        // it is -ENOTDIR; write access is -EINVAL on a read-only fs.
        assert_eq!(
            dispatch_open(&mut dev, b"/etc\0", 0),
            SyscallOutcome::Returned(ERR_ISDIR)
        );
        assert_eq!(
            dispatch_open(&mut dev, b"/hello.txt\0", O_DIRECTORY as u64),
            SyscallOutcome::Returned(ERR_NOTDIR)
        );
        assert_eq!(
            dispatch_open(&mut dev, b"/hello.txt\0", 1),
            SyscallOutcome::Returned(ERR_INVAL)
        );
        // A null path pointer is -EFAULT, not a host segfault.
        assert_eq!(
            dispatch(SYS_OPEN, 0, 0, 0, &mut dev),
            SyscallOutcome::Returned(ERR_FAULT)
        );
    }

    #[test]
    fn dispatch_dir_read_lists_entries_one_line_per_call() {
        let mut dev = TestDevices::new(3).with_fs_image(seed_image());
        assert_eq!(
            dispatch_open(&mut dev, b"/etc\0", O_DIRECTORY as u64),
            SyscallOutcome::Returned(3)
        );
        let mut buf = [0u8; 64];
        assert_eq!(
            dispatch(SYS_READ, 3, buf.as_mut_ptr() as u64, buf.len() as u64, &mut dev),
            SyscallOutcome::Returned(5)
        );
        assert_eq!(&buf[..5], b"motd\n");
        assert_eq!(
            dispatch(SYS_READ, 3, buf.as_mut_ptr() as u64, buf.len() as u64, &mut dev),
            SyscallOutcome::Returned(0)
        );
        // The root lists files bare and directories with a `/`.
        assert_eq!(
            dispatch_open(&mut dev, b"/\0", O_DIRECTORY as u64),
            SyscallOutcome::Returned(4)
        );
        assert_eq!(
            dispatch(SYS_READ, 4, buf.as_mut_ptr() as u64, buf.len() as u64, &mut dev),
            SyscallOutcome::Returned(10)
        );
        assert_eq!(&buf[..10], b"hello.txt\n");
        assert_eq!(
            dispatch(SYS_READ, 4, buf.as_mut_ptr() as u64, buf.len() as u64, &mut dev),
            SyscallOutcome::Returned(5)
        );
        assert_eq!(&buf[..5], b"etc/\n");
        assert_eq!(
            dispatch(SYS_READ, 4, buf.as_mut_ptr() as u64, buf.len() as u64, &mut dev),
            SyscallOutcome::Returned(0)
        );
        // A buffer too small for one line is -EINVAL and the
        // entry stays queued for a bigger buffer.
        assert_eq!(
            dispatch_open(&mut dev, b"/\0", O_DIRECTORY as u64),
            SyscallOutcome::Returned(5)
        );
        let mut tiny = [0u8; 4];
        assert_eq!(
            dispatch(SYS_READ, 5, tiny.as_mut_ptr() as u64, tiny.len() as u64, &mut dev),
            SyscallOutcome::Returned(ERR_INVAL)
        );
        assert_eq!(
            dispatch(SYS_READ, 5, buf.as_mut_ptr() as u64, buf.len() as u64, &mut dev),
            SyscallOutcome::Returned(10)
        );
        assert_eq!(&buf[..10], b"hello.txt\n");
    }

    #[test]
    fn dispatch_open_fills_the_fd_table_then_emfile() {
        let mut dev = TestDevices::new(3).with_fs_image(seed_image());
        let path = b"/hello.txt\0";
        for expect in 3..3 + rustos_scheduler::MAX_OPEN_FILES as u64 {
            assert_eq!(
                dispatch_open(&mut dev, path, 0),
                SyscallOutcome::Returned(expect as i64)
            );
        }
        // The 17th open is -EMFILE, and closing one slot makes
        // room for exactly one more open (the lowest free fd).
        assert_eq!(
            dispatch_open(&mut dev, path, 0),
            SyscallOutcome::Returned(ERR_MFILE)
        );
        assert_eq!(
            dispatch(SYS_CLOSE, 3, 0, 0, &mut dev),
            SyscallOutcome::Returned(0)
        );
        assert_eq!(
            dispatch_open(&mut dev, path, 0),
            SyscallOutcome::Returned(3)
        );
        assert_eq!(
            dispatch_open(&mut dev, path, 0),
            SyscallOutcome::Returned(ERR_MFILE)
        );
    }

    #[test]
    fn dispatch_write_to_a_file_fd_is_ebadf() {
        // Batch 15: no disk mounted, so a write to an open file
        // fd is -EBADF — the ramdisk is read-only, and the disk
        // is what makes a file writable.
        let mut dev = TestDevices::new(3).with_fs_image(seed_image());
        assert_eq!(
            dispatch_open(&mut dev, b"/hello.txt\0", 0),
            SyscallOutcome::Returned(3)
        );
        let msg = b"hi";
        assert_eq!(
            dispatch(SYS_WRITE, 3, msg.as_ptr() as u64, msg.len() as u64, &mut dev),
            SyscallOutcome::Returned(ERR_BADF)
        );
    }

    /// The Batch 15 disk seed: an 8 MiB partition image, the same
    /// five files `rustos-build` writes into `rustfs.img`.
    fn seed_disk_image() -> Vec<u8> {
        let mut fs = rustos_fs::Filesystem::create_mb(8).unwrap();
        fs.write_file("/hello.txt", b"Hello from RustOS!\n").unwrap();
        fs.write_file(
            "/disk.txt",
            b"This file lives on the disk partition.\nWrites here persist across reboots.\n",
        )
        .unwrap();
        fs.into_image()
    }

    #[test]
    fn dispatch_write_to_a_disk_file_roundtrips() {
        // Batch 15: the full write lifecycle through the REAL
        // dispatcher — create, write, close, re-open, read back
        // — over the fake's mounted disk fs.
        let mut dev = TestDevices::new(3).with_disk(seed_disk_image());
        let path = b"/note.txt\0";
        assert_eq!(
            dispatch_open(&mut dev, path, (O_WRONLY | O_CREAT | O_TRUNC) as u64),
            SyscallOutcome::Returned(3)
        );
        let msg = b"hello rustos";
        assert_eq!(
            dispatch(SYS_WRITE, 3, msg.as_ptr() as u64, msg.len() as u64, &mut dev),
            SyscallOutcome::Returned(12)
        );
        assert_eq!(
            dispatch(SYS_CLOSE, 3, 0, 0, &mut dev),
            SyscallOutcome::Returned(0)
        );
        // Re-open read-only and read the bytes back.
        assert_eq!(
            dispatch_open(&mut dev, path, 0),
            SyscallOutcome::Returned(3)
        );
        let mut buf = [0u8; 32];
        assert_eq!(
            dispatch(SYS_READ, 3, buf.as_mut_ptr() as u64, buf.len() as u64, &mut dev),
            SyscallOutcome::Returned(12)
        );
        assert_eq!(&buf[..12], b"hello rustos");
        // A write to a directory fd is -EISDIR.
        assert_eq!(
            dispatch_open(&mut dev, b"/\0", O_DIRECTORY as u64),
            SyscallOutcome::Returned(4)
        );
        assert_eq!(
            dispatch(SYS_WRITE, 4, msg.as_ptr() as u64, msg.len() as u64, &mut dev),
            SyscallOutcome::Returned(ERR_ISDIR)
        );
    }

    #[test]
    fn dispatch_getpid_yield_and_exit() {
        let mut dev = TestDevices::new(0);
        assert_eq!(
            dispatch(SYS_GETPID, 0, 0, 0, &mut dev),
            SyscallOutcome::Returned(0)
        );
        // Yield goes through the device's yield_now (a real switch
        // on the box; here just the flag — the switch itself cannot
        // run on the host).
        assert_eq!(
            dispatch(SYS_YIELD, 0, 0, 0, &mut dev),
            SyscallOutcome::Returned(0)
        );
        assert!(dev.yielded);
        // getpid reports the device's pid: the kernel's real
        // implementation reads the running task from the scheduler.
        let mut dev = TestDevices::new(7);
        assert_eq!(
            dispatch(SYS_GETPID, 0, 0, 0, &mut dev),
            SyscallOutcome::Returned(7)
        );
        assert_eq!(
            dispatch(SYS_EXIT, 3, 0, 0, &mut dev),
            SyscallOutcome::Exited(3)
        );
    }

    #[test]
    fn dispatch_uptime_returns_milliseconds_since_boot() {
        let mut dev = TestDevices::new(0);
        dev.uptime_ms = 12340;
        assert_eq!(
            dispatch(SYS_UPTIME, 0, 0, 0, &mut dev),
            SyscallOutcome::Returned(12340)
        );
    }

    #[test]
    fn fill_stdin_buffer_merges_serial_then_key_ring() {
        // Serial bytes come first, in order; the key ring tops the
        // buffer up once serial is empty.
        let mut serial = [b'a', b'b'].into_iter();
        let mut keys = ['c', 'd'].into_iter().peekable();
        let mut buf = [0u8; 4];
        assert_eq!(
            fill_stdin_buffer(&mut buf, || serial.next(), &mut keys),
            Ok(4)
        );
        assert_eq!(&buf, b"abcd");
        // Serial only, short of the buffer: the key ring fills the
        // rest; a second call drains the remainder.
        let mut serial = [b'x'].into_iter();
        let mut keys = ['y', 'z'].into_iter().peekable();
        let mut buf = [0u8; 2];
        assert_eq!(
            fill_stdin_buffer(&mut buf, || serial.next(), &mut keys),
            Ok(2)
        );
        assert_eq!(&buf, b"xy");
        assert_eq!(
            fill_stdin_buffer(&mut buf, || serial.next(), &mut keys),
            Ok(1)
        );
        assert_eq!(buf[0], b'z');
        // Both empty: -EAGAIN, never a block, never EOF (0).
        let mut serial = [].into_iter();
        let mut keys = [].into_iter().peekable();
        assert_eq!(
            fill_stdin_buffer(&mut buf, || serial.next(), &mut keys),
            Err(ERR_AGAIN)
        );
    }

    #[test]
    fn fill_stdin_buffer_never_splits_a_key_character() {
        // A 2-byte character at the end of a 1-byte buffer is left
        // for the next call (which has room), not written half.
        let mut serial = [].into_iter();
        let mut keys = ['é'].into_iter().peekable();
        let mut buf = [0u8; 1];
        assert_eq!(
            fill_stdin_buffer(&mut buf, || serial.next(), &mut keys),
            Err(ERR_AGAIN)
        );
        // The character was not consumed: a bigger buffer gets it
        // whole on the next call.
        let mut buf = [0u8; 2];
        assert_eq!(
            fill_stdin_buffer(&mut buf, || serial.next(), &mut keys),
            Ok(2)
        );
        assert_eq!(&buf, "é".as_bytes());
    }

    #[test]
    fn dispatch_user_write_validates_buffers_against_user_regions() {
        // A ring-3 caller whose buffer lies in a registered user
        // region writes fine; one whose buffer lies nowhere mapped
        // gets -EFAULT and nothing is written (the buffer is never
        // dereferenced). A kernel caller with the same unmapped
        // pointer writes fine — it is not region-checked.
        let msg = b"hello from userspace";
        let mut dev = TestDevices::new_user(2);
        // Register the real host buffer as a user region, so the
        // positive case has somewhere mapped to point at.
        let ptr = msg.as_ptr() as u64;
        crate::userspace::register_user_region(ptr, ptr + msg.len() as u64);
        assert_eq!(
            dispatch(SYS_WRITE, FD_STDOUT, ptr, msg.len() as u64, &mut dev),
            SyscallOutcome::Returned(msg.len() as i64)
        );
        assert_eq!(dev.stdout, msg);
        // Same bytes, unmapped address: -EFAULT, nothing written.
        let mut dev = TestDevices::new_user(2);
        assert_eq!(
            dispatch(SYS_WRITE, FD_STDOUT, 0x1234, msg.len() as u64, &mut dev),
            SyscallOutcome::Returned(ERR_FAULT)
        );
        assert!(dev.stdout.is_empty());
        // A kernel caller with an unregistered (but real) buffer is
        // not region-checked: it writes fine.
        let other = b"kernel";
        let mut dev = TestDevices::new(0);
        assert_eq!(
            dispatch(SYS_WRITE, FD_STDOUT, other.as_ptr() as u64, other.len() as u64, &mut dev),
            SyscallOutcome::Returned(other.len() as i64)
        );
        assert_eq!(dev.stdout, other);
    }

    #[test]
    fn dispatch_user_read_with_unmapped_buffer_is_efault() {
        let mut dev = TestDevices::new_user(2);
        dev.stdin.extend_from_slice(b"abc");
        let mut buf = [0u8; 16];
        // Unmapped buffer: -EFAULT before any stdin is consumed.
        assert_eq!(
            dispatch(SYS_READ, FD_STDIN, 0x1234, 4, &mut dev),
            SyscallOutcome::Returned(ERR_FAULT)
        );
        assert_eq!(dev.stdin, b"abc");
        // The same buffer, registered as a user region, reads fine.
        let ptr = buf.as_mut_ptr() as u64;
        crate::userspace::register_user_region(ptr, ptr + buf.len() as u64);
        assert_eq!(
            dispatch(SYS_READ, FD_STDIN, ptr, 2, &mut dev),
            SyscallOutcome::Returned(2)
        );
        assert_eq!(&buf[..2], b"ab");
    }

    #[test]
    fn dispatch_unimplemented_and_unknown_are_enosys_never_fake_success() {
        let mut dev = TestDevices::new(0);
        // `open` and `close` left this list in Batch 14 — they are
        // implemented now (see dispatch_open_* above). `wait` is
        // still unimplemented, and unknown numbers are -ENOSYS.
        for n in [SYS_WAIT, 4, 999] {
            assert_eq!(
                dispatch(n, 0, 0, 0, &mut dev),
                SyscallOutcome::Returned(ERR_NOSYS),
                "syscall {n} must be -ENOSYS"
            );
        }
    }

    #[test]
    fn spawn_dispatch_returns_the_fake_pids_in_init_order() {
        // Init spawns sh first, hello second (Batch 13): the
        // fake answers the same table the kernel's spawn table
        // holds — sh -> 3, hello -> 4 — so the hello->sh IPC
        // exchange keeps working with hello's hardcoded pid 3.
        let mut dev = TestDevices::new_user(2);
        let sh = b"sh\0";
        let hello = b"hello\0";
        crate::userspace::register_user_region(
            sh.as_ptr() as u64,
            sh.as_ptr() as u64 + sh.len() as u64,
        );
        crate::userspace::register_user_region(
            hello.as_ptr() as u64,
            hello.as_ptr() as u64 + hello.len() as u64,
        );
        assert_eq!(
            dispatch(SYS_SPAWN, sh.as_ptr() as u64, 0, 0, &mut dev),
            SyscallOutcome::Returned(3)
        );
        assert_eq!(
            dispatch(SYS_SPAWN, hello.as_ptr() as u64, 0, 0, &mut dev),
            SyscallOutcome::Returned(4)
        );
        assert_eq!(dev.spawns, ["sh", "hello"]);
    }

    #[test]
    fn spawn_dispatch_unknown_name_is_esrch() {
        let mut dev = TestDevices::new_user(2);
        let name = b"init\0";
        crate::userspace::register_user_region(
            name.as_ptr() as u64,
            name.as_ptr() as u64 + name.len() as u64,
        );
        // Init is not spawnable (the kernel loads it at boot);
        // neither is any typo'd name.
        assert_eq!(
            dispatch(SYS_SPAWN, name.as_ptr() as u64, 0, 0, &mut dev),
            SyscallOutcome::Returned(ERR_SRCH)
        );
        assert_eq!(dev.spawns, ["init"]);
    }

    #[test]
    fn spawn_dispatch_bad_name_pointer_is_efault() {
        let mut dev = TestDevices::new_user(2);
        // Unmapped address: -EFAULT, and the spawn never runs.
        assert_eq!(
            dispatch(SYS_SPAWN, 0x1234, 0, 0, &mut dev),
            SyscallOutcome::Returned(ERR_FAULT)
        );
        assert!(dev.spawns.is_empty());
    }

    #[test]
    fn spawn_dispatch_name_without_nul_is_einval() {
        let mut dev = TestDevices::new_user(2);
        // 32 bytes, no NUL: the name read runs out of its budget
        // and the spawn never runs.
        let name = [b'x'; 32];
        crate::userspace::register_user_region(
            name.as_ptr() as u64,
            name.as_ptr() as u64 + name.len() as u64,
        );
        assert_eq!(
            dispatch(SYS_SPAWN, name.as_ptr() as u64, 0, 0, &mut dev),
            SyscallOutcome::Returned(ERR_INVAL)
        );
        assert!(dev.spawns.is_empty());
    }

    #[test]
    fn read_user_cstr_reads_up_to_the_nul() {
        let name = b"hello\0junk-after-nul";
        assert_eq!(
            read_user_cstr(name.as_ptr() as u64, 32, false),
            Ok("hello".to_string())
        );
        // Empty name: the NUL is the first byte.
        let empty = b"\0";
        assert_eq!(
            read_user_cstr(empty.as_ptr() as u64, 32, false),
            Ok(String::new())
        );
        // No NUL within the budget: -EINVAL, not a runaway read.
        let no_nul = [b'y'; 32];
        assert_eq!(
            read_user_cstr(no_nul.as_ptr() as u64, 32, false),
            Err(ERR_INVAL)
        );
        // Null pointer: -EFAULT.
        assert_eq!(read_user_cstr(0, 32, false), Err(ERR_FAULT));
    }

    #[test]
    fn riscv_ecall_round_trip_through_the_shared_dispatcher() {
        // Phase 3 of the RISC-V port, end to end over the host:
        // exactly what `trap::handle_ecall` does — read the number
        // from `a7` and the args from `a0`–`a2` through the HAL
        // `TrapFrame` trait, run the shared dispatcher, write the
        // return value back into `a0` — driven here with the
        // `TestDevices` mock, so the riscv entry's contract is
        // tested even though the entry itself only compiles for
        // riscv64. The frame comes from the host-test alias
        // (`crate::arch::riscv64_frame`), the same file the kernel
        // runs. Three syscalls, the three shapes hello makes on
        // its first boot: `write` (returns the byte count),
        // `getpid` (returns the pid), `exit` (returns `Exited`,
        // never a value — the entry terminates the task instead).
        use crate::arch::riscv64_frame::{dispatch_trap, RiscvTrapFrame, TrapOutcome};
        use rustos_hal::TrapFrame;

        let msg = b"hello from userspace (pid 3)\n";
        let mut dev = TestDevices::new_user(3);
        let ptr = msg.as_ptr() as u64;
        crate::userspace::register_user_region(ptr, ptr + msg.len() as u64);

        // write(1, buf, len): a7 = 1, a0 = fd 1, a1 = buf, a2 = len.
        let mut frame = RiscvTrapFrame::new();
        frame.sepc = 0x8100_1000;
        frame.regs[17] = SYS_WRITE as usize; // a7
        frame.regs[10] = FD_STDOUT as usize; // a0
        frame.regs[11] = ptr as usize; // a1
        frame.regs[12] = msg.len(); // a2
        assert_eq!(dispatch_trap(&mut frame, 8), TrapOutcome::Ecall);
        assert_eq!(frame.sepc, 0x8100_1004, "sepc advances past the ecall");
        let ret = match dispatch(
            frame.syscall_number() as u64,
            frame.syscall_arg(0) as u64,
            frame.syscall_arg(1) as u64,
            frame.syscall_arg(2) as u64,
            &mut dev,
        ) {
            SyscallOutcome::Returned(ret) => ret,
            other => panic!("write must return a value, got {:?}", other),
        };
        frame.set_syscall_return(ret as usize);
        assert_eq!(frame.regs[10], msg.len(), "a0 carries the byte count");
        assert_eq!(dev.stdout, msg);

        // getpid: a7 = 39, no args — returns pid 3 in a0.
        let mut frame = RiscvTrapFrame::new();
        frame.sepc = 0x8100_2000;
        frame.regs[17] = SYS_GETPID as usize;
        assert_eq!(dispatch_trap(&mut frame, 8), TrapOutcome::Ecall);
        let ret = match dispatch(
            frame.syscall_number() as u64,
            frame.syscall_arg(0) as u64,
            frame.syscall_arg(1) as u64,
            frame.syscall_arg(2) as u64,
            &mut dev,
        ) {
            SyscallOutcome::Returned(ret) => ret,
            other => panic!("getpid must return a value, got {:?}", other),
        };
        frame.set_syscall_return(ret as usize);
        assert_eq!(frame.regs[10], 3);

        // exit(0): a7 = 60, a0 = 0 — Exited, never a return value.
        let mut frame = RiscvTrapFrame::new();
        frame.sepc = 0x8100_3000;
        frame.regs[17] = SYS_EXIT as usize;
        frame.regs[10] = 0;
        assert_eq!(dispatch_trap(&mut frame, 8), TrapOutcome::Ecall);
        assert_eq!(
            dispatch(
                frame.syscall_number() as u64,
                frame.syscall_arg(0) as u64,
                frame.syscall_arg(1) as u64,
                frame.syscall_arg(2) as u64,
                &mut dev,
            ),
            SyscallOutcome::Exited(0)
        );
    }

    #[test]
    fn input_poll_dispatch_delivers_one_event_then_eagain() {
        // Desktop Phase 1: the staged events come out oldest
        // first, one per call, and the queue empties to -EAGAIN
        // (the shell's poll-then-yield loop). The return counts
        // events (1), not bytes — and the buffer holds exactly
        // one event's 12 bytes.
        use rustos_syscall::{INPUT_KIND_KEYBOARD, INPUT_KIND_MOUSE};
        let mut dev = TestDevices::new_user(3);
        let key = InputEvent::new(INPUT_KIND_KEYBOARD, 1, 30, 1);
        let rel = InputEvent::new(INPUT_KIND_MOUSE, 2, 0, -5);
        dev.stage_input_event(key);
        dev.stage_input_event(rel);
        let mut buf = [0u8; INPUT_EVENT_LEN];
        let ptr = buf.as_mut_ptr() as u64;
        crate::userspace::register_user_region(ptr, ptr + buf.len() as u64);
        assert_eq!(
            dispatch(SYS_INPUT_POLL, ptr, buf.len() as u64, 0, &mut dev),
            SyscallOutcome::Returned(1)
        );
        assert_eq!(InputEvent::from_bytes(&buf), key);
        assert_eq!(
            dispatch(SYS_INPUT_POLL, ptr, buf.len() as u64, 0, &mut dev),
            SyscallOutcome::Returned(1)
        );
        assert_eq!(InputEvent::from_bytes(&buf), rel);
        assert_eq!(
            dispatch(SYS_INPUT_POLL, ptr, buf.len() as u64, 0, &mut dev),
            SyscallOutcome::Returned(ERR_AGAIN)
        );
    }

    #[test]
    fn input_poll_dispatch_rejects_short_null_and_unmapped_buffers() {
        let mut dev = TestDevices::new_user(3);
        dev.stage_input_event(InputEvent::new(1, 1, 30, 1));
        // Shorter than one event: -EINVAL, and the event stays
        // queued for a well-sized call.
        let mut small = [0u8; 8];
        let ptr = small.as_mut_ptr() as u64;
        crate::userspace::register_user_region(ptr, ptr + small.len() as u64);
        assert_eq!(
            dispatch(SYS_INPUT_POLL, ptr, small.len() as u64, 0, &mut dev),
            SyscallOutcome::Returned(ERR_INVAL)
        );
        // Null pointer: -EFAULT.
        assert_eq!(
            dispatch(SYS_INPUT_POLL, 0, INPUT_EVENT_LEN as u64, 0, &mut dev),
            SyscallOutcome::Returned(ERR_FAULT)
        );
        // Unmapped address (a ring-3 caller): -EFAULT, and the
        // event is still queued.
        assert_eq!(
            dispatch(SYS_INPUT_POLL, 0x1234, INPUT_EVENT_LEN as u64, 0, &mut dev),
            SyscallOutcome::Returned(ERR_FAULT)
        );
        // A well-sized call after the rejections delivers it.
        let mut buf = [0u8; INPUT_EVENT_LEN];
        let ptr = buf.as_mut_ptr() as u64;
        crate::userspace::register_user_region(ptr, ptr + buf.len() as u64);
        assert_eq!(
            dispatch(SYS_INPUT_POLL, ptr, buf.len() as u64, 0, &mut dev),
            SyscallOutcome::Returned(1)
        );
    }

    #[test]
    fn input_poll_round_trip_through_the_shared_dispatcher() {
        // Desktop Phase 1, the Phase 3 shape: exactly what
        // `trap::handle_ecall` does — read the number from `a7`
        // and the args from `a0`–`a1` through the HAL `TrapFrame`
        // trait, run the shared dispatcher, write the return
        // value back into `a0` — with the `input_poll` call a
        // userspace input loop makes: a7 = 1005, a0 = buf, a1 =
        // len. `sepc` advances past the `ecall`, `a0` carries 1
        // (one event delivered), and the buffer holds the event.
        use crate::arch::riscv64_frame::{dispatch_trap, RiscvTrapFrame, TrapOutcome};
        use rustos_hal::TrapFrame;
        use rustos_syscall::INPUT_KIND_KEYBOARD;

        let mut dev = TestDevices::new_user(3);
        let ev = InputEvent::new(INPUT_KIND_KEYBOARD, 1, 30, 1);
        dev.stage_input_event(ev);
        let mut buf = [0u8; INPUT_EVENT_LEN];
        let ptr = buf.as_mut_ptr() as u64;
        crate::userspace::register_user_region(ptr, ptr + buf.len() as u64);

        let mut frame = RiscvTrapFrame::new();
        frame.sepc = 0x8100_4000;
        frame.regs[17] = SYS_INPUT_POLL as usize; // a7
        frame.regs[10] = ptr as usize; // a0
        frame.regs[11] = INPUT_EVENT_LEN; // a1
        assert_eq!(dispatch_trap(&mut frame, 8), TrapOutcome::Ecall);
        assert_eq!(frame.sepc, 0x8100_4004, "sepc advances past the ecall");
        let ret = match dispatch(
            frame.syscall_number() as u64,
            frame.syscall_arg(0) as u64,
            frame.syscall_arg(1) as u64,
            frame.syscall_arg(2) as u64,
            &mut dev,
        ) {
            SyscallOutcome::Returned(ret) => ret,
            other => panic!("input_poll must return a value, got {:?}", other),
        };
        frame.set_syscall_return(ret as usize);
        assert_eq!(frame.regs[10], 1, "a0 carries the event count");
        assert_eq!(InputEvent::from_bytes(&buf), ev);
    }

    #[test]
    fn input_poll_default_is_enosys_without_an_input_device() {
        // The trait's default body — what x86's `KernelDevices`
        // (and riscv before `init_input`) answers: `-ENOSYS`,
        // never fake success. A minimal devices impl that
        // overrides nothing but the required methods pins it,
        // so a backend without input devices compiles unchanged
        // and answers honestly.
        struct BareDevices;
        impl SyscallDevices for BareDevices {
            fn write_stdout(&mut self, bytes: &[u8]) -> usize {
                bytes.len()
            }
            fn write_stderr(&mut self, bytes: &[u8]) -> usize {
                bytes.len()
            }
            fn read_stdin(&mut self, _buf: &mut [u8]) -> Result<usize, i64> {
                Err(ERR_AGAIN)
            }
            fn uptime_ms(&self) -> u64 {
                0
            }
            fn current_pid(&self) -> u32 {
                0
            }
            fn is_user_caller(&self) -> bool {
                false
            }
            fn yield_now(&mut self) {}
            fn ipc_send(&mut self, _dst: u32, _msg: &[u8]) -> Result<usize, i64> {
                Err(ERR_NOSYS)
            }
            fn ipc_try_recv(&mut self, _buf: &mut [u8]) -> Result<usize, i64> {
                Err(ERR_AGAIN)
            }
            fn ipc_block_and_switch(&mut self) {}
            fn spawn(&mut self, _name: &str) -> Result<u32, i64> {
                Err(ERR_NOSYS)
            }
            fn fs_open(&mut self, _path: &str, _flags: u64) -> Result<u64, i64> {
                Err(ERR_NOENT)
            }
            fn fs_read(&mut self, _fd: u64, _buf: &mut [u8]) -> Result<usize, i64> {
                Err(ERR_BADF)
            }
            fn fs_write(&mut self, _fd: u64, _buf: &[u8]) -> Result<usize, i64> {
                Err(ERR_BADF)
            }
            fn fs_close(&mut self, _fd: u64) -> Result<(), i64> {
                Err(ERR_BADF)
            }
        }
        let mut dev = BareDevices;
        let mut buf = [0u8; INPUT_EVENT_LEN];
        assert_eq!(
            dispatch(
                SYS_INPUT_POLL,
                buf.as_mut_ptr() as u64,
                buf.len() as u64,
                0,
                &mut dev
            ),
            SyscallOutcome::Returned(ERR_NOSYS)
        );
    }

    #[test]
    fn focus_set_dispatch_is_enosys_without_routing() {
        // Desktop Phase 3: the shared dispatcher's row exists,
        // but the fake devices do not override the trait method
        // (no input routing on the host) — so the default body
        // answers `-ENOSYS`, never fake success. The real
        // riscv devices override it (see
        // `crate::arch::riscv64::syscall::RiscvDevices`); x86
        // keeps the default.
        let mut dev = TestDevices::new(3);
        assert_eq!(
            dispatch(SYS_FOCUS_SET, 5, 0, 0, &mut dev),
            SyscallOutcome::Returned(ERR_NOSYS)
        );
        // Clearing (pid 0) is the same default — the row does
        // not special-case it in the dispatcher.
        assert_eq!(
            dispatch(SYS_FOCUS_SET, 0, 0, 0, &mut dev),
            SyscallOutcome::Returned(ERR_NOSYS)
        );
    }

    #[test]
    fn task_list_dispatch_validates_pointer_and_is_enosys_without_a_task_table() {
        // Desktop Phase 3: the row exists, the fake devices do
        // not override the trait method — so a well-formed call
        // answers `-ENOSYS` from the default body, while the
        // handler still validates the pointer first (a null
        // buffer is `-EFAULT`, an over-long one `-EINVAL`,
        // before any device is consulted).
        let mut dev = TestDevices::new_user(3);
        let mut buf = [0u8; 2 * TASK_INFO_LEN];
        let ptr = buf.as_mut_ptr() as u64;
        crate::userspace::register_user_region(ptr, ptr + buf.len() as u64);
        assert_eq!(
            dispatch(SYS_TASK_LIST, ptr, buf.len() as u64, 0, &mut dev),
            SyscallOutcome::Returned(ERR_NOSYS)
        );
        // Null pointer: -EFAULT (the buffer is never touched).
        assert_eq!(
            dispatch(SYS_TASK_LIST, 0, buf.len() as u64, 0, &mut dev),
            SyscallOutcome::Returned(ERR_FAULT)
        );
        // Over the 1 MiB cap: -EINVAL.
        assert_eq!(
            dispatch(SYS_TASK_LIST, ptr, (MAX_SYSCALL_LEN + 1) as u64, 0, &mut dev),
            SyscallOutcome::Returned(ERR_INVAL)
        );
        // A zero-length call is well-formed (capacity 0) — it
        // reaches the devices and answers the default -ENOSYS,
        // never -EINVAL.
        assert_eq!(
            dispatch(SYS_TASK_LIST, ptr, 0, 0, &mut dev),
            SyscallOutcome::Returned(ERR_NOSYS)
        );
    }
}
