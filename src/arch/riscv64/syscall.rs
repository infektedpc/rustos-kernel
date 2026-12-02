//! The riscv64 syscall devices + entry (Phase 3 of the RISC-V
//! port): the `SyscallDevices` implementation the shared
//! dispatcher runs over, and the `ecall` entry function the trap
//! handler calls.
//!
//! This is the riscv half of `crate::syscall` — the dispatcher
//! core (`dispatch`, the table, the handlers) is shared with x86,
//! and the x86 half is `KernelDevices` in that file. The devices
//! differ the way the hardware differs: stdout/stderr go to the
//! SBI/UART console, stdin drains the UART input ring (Phase 4 —
//! non-blocking, `-EAGAIN` when empty, raw bytes; the shell owns
//! the line discipline, exactly as on x86), the fs goes through
//! the shared `crate::fs` module (Phase 5 — the VirtIO-blk disk
//! is the writable root fs, same contract as x86 Batch 15), and
//! the task operations go through the riscv task state
//! (`crate::interrupts`). The input events go through the
//! virtio-input ring (Desktop Phase 1 — `input_poll`, non-
//! blocking, `-EAGAIN` when empty, raw evdev triples with a
//! kind tag; see `super::virtio_input`).
//!
//! The entry ([`riscv_syscall_entry`]) mirrors the x86
//! `rustos_syscall_entry` exactly: `Returned` goes back in `a0`,
//! `Exited` terminates the task (or halts for pid 0), `Blocked`
//! is impossible and halts loudly. The trap handler writes the
//! return value into the frame (`a0`) after this returns — the
//! `sepc += 4` advance already happened in the dispatcher
//! (`frame::dispatch_trap`), so the program resumes after its
//! `ecall`.

use super::console;
use super::interrupts;
use crate::riscv_println;
use crate::syscall::{
    SyscallDevices, SyscallOutcome, ERR_BADF, ERR_MFILE, ERR_PERM, ERR_SRCH, KERNEL_PID,
};

/// The riscv64 device set: the SBI/UART console, the riscv task
/// state, the shared mailboxes. Unit struct — all state lives in
/// the crate's statics.
pub struct RiscvDevices;

impl RiscvDevices {
    /// Write `bytes` to the serial console (SBI DBCN, or UART0
    /// MMIO after a `ERR_NOT_SUPPORTED`). No console lock exists
    /// on riscv — the writes are lock-free — but the syscall gate
    /// runs with interrupts off (a trap clears `sstatus.SIE`), so
    /// a syscall's write cannot be preempted mid-line by a tick;
    /// a kernel worker's `riscv_println!` can still interleave
    /// with one, which garbles text, never wedges the machine.
    fn write_console(bytes: &[u8]) -> usize {
        for &b in bytes {
            console::write_byte(b);
        }
        // Framebuffer mirror (Phase 6): userspace stdout/stderr
        // onto the display too, so the shell's prompt, echo, and
        // output render through the TTY layer — the same bytes
        // the serial log got. Best-effort (see `gpu::mirror`).
        super::gpu::mirror(bytes);
        bytes.len()
    }
}

impl SyscallDevices for RiscvDevices {
    fn write_stdout(&mut self, bytes: &[u8]) -> usize {
        Self::write_console(bytes)
    }

    fn write_stderr(&mut self, bytes: &[u8]) -> usize {
        Self::write_console(bytes)
    }

    fn read_stdin(&mut self, buf: &mut [u8]) -> Result<usize, i64> {
        // Phase 4: drain the UART input ring the PLIC handler
        // fills (`console::drain_rx` pushes, `read_input` pops).
        // Non-blocking, exactly like x86: the bytes already
        // waiting, or `-EAGAIN` when nothing is waiting — the
        // shell polls one byte at a time and yields on every
        // empty read, so it never spins and never blocks the
        // other tasks. The kernel delivers raw bytes; the shell
        // owns the line discipline (echo, backspace, CR/LF).
        let n = console::read_input(buf);
        if n == 0 {
            Err(crate::syscall::ERR_AGAIN)
        } else {
            Ok(n)
        }
    }

    fn uptime_ms(&self) -> u64 {
        interrupts::timer_ticks() * 10
    }

    fn current_pid(&self) -> u32 {
        interrupts::current_task_id()
            .map(|id| id.0 as u32)
            .unwrap_or(KERNEL_PID)
    }

    fn is_user_caller(&self) -> bool {
        interrupts::current_task_is_user()
    }

    fn yield_now(&mut self) {
        interrupts::scheduler_yield();
    }

    fn ipc_send(&mut self, dst_pid: u32, msg: &[u8]) -> Result<usize, i64> {
        crate::ipc::send(dst_pid, msg)
    }

    fn ipc_try_recv(&mut self, buf: &mut [u8]) -> Result<usize, i64> {
        crate::ipc::try_recv(self.current_pid(), buf)
    }

    fn ipc_block_and_switch(&mut self) {
        interrupts::scheduler_block_ipc();
    }

    fn spawn(&mut self, name: &str) -> Result<u32, i64> {
        use crate::syscall::{ERR_INVAL, ERR_NOMEM, ERR_NOSYS, ERR_SRCH};
        use crate::userspace::SpawnError;
        match crate::userspace::spawn_program(name) {
            Ok(id) => Ok(id.0 as u32),
            Err(SpawnError::UnknownProgram) => Err(ERR_SRCH),
            Err(SpawnError::NotReady) => Err(ERR_NOSYS),
            Err(SpawnError::Load(crate::userspace::LoadError::MissingElf)) => Err(ERR_SRCH),
            Err(SpawnError::Load(crate::userspace::LoadError::Elf(_)))
            | Err(SpawnError::Load(
                crate::userspace::LoadError::SegmentOutsideUserRange,
            )) => Err(ERR_INVAL),
            Err(SpawnError::Load(crate::userspace::LoadError::MapFailed)) => Err(ERR_NOMEM),
        }
    }

    fn fs_open(&mut self, path: &str, flags: u64) -> Result<u64, i64> {
        // Phase 5: the same shape as x86's `KernelDevices` —
        // resolve first (no fs, no fd), then allocate the slot:
        // a failed open must not consume an fd. With no disk
        // mounted (and no ramdisk on riscv), `open_installed`
        // answers -ENOENT.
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

    fn ping(&mut self, target_ip: u32) -> Result<u64, i64> {
        // Phase 7: the live net stack owns the exchange (ARP +
        // ICMP over the virtio-net device); `super::net::ping`
        // returns the RTT in ms or a negative errno, and this
        // override turns the errno into the `Err` the
        // dispatcher expects.
        match super::net::ping(target_ip) {
            r if r >= 0 => Ok(r as u64),
            e => Err(e),
        }
    }

    fn input_try_poll(&mut self, buf: &mut [u8]) -> Result<usize, i64> {
        // Desktop Phase 1: pop one queued input event out of the
        // kernel ring the trap handler fills
        // (`virtio_input::poll_input_event_routed`) into the first
        // 12 bytes of `buf` — the handler already checked that
        // `buf` holds at least one `InputEvent`, so the short
        // case below is belt-and-braces for a direct trait
        // caller. `Ok(1)` is one event delivered (the return
        // counts events, not bytes); `Err(-EAGAIN)` is an empty
        // ring — or a ring holding nothing THIS caller may take
        // (Desktop Phase 3 routing: a keyboard event for another
        // pid, or a mouse event for the compositor, stays queued
        // — the pop never consumes another task's input). x86
        // never overrides this: the trait default answers
        // `-ENOSYS` there.
        use rustos_syscall::{ERR_INVAL, INPUT_EVENT_LEN};
        // The length check runs before the pop: a short buffer
        // must not swallow the event the pop would deliver.
        let Some(slot) = buf.get_mut(..INPUT_EVENT_LEN) else {
            return Err(ERR_INVAL);
        };
        let mut out = [0u8; INPUT_EVENT_LEN];
        let n = super::virtio_input::poll_input_event_routed(&mut out, self.current_pid())?;
        slot.copy_from_slice(&out);
        Ok(n)
    }

    fn focus_set(&mut self, pid: u64) -> Result<(), i64> {
        // Desktop Phase 3: `pid == 0` clears the focus (back to
        // legacy any-poller keyboard delivery); any other pid
        // must be a live task (`-ESRCH` otherwise — a focus that
        // points at nothing is never stored). x86 never overrides
        // this: the trait default answers `-ENOSYS` there.
        if pid == 0 {
            super::virtio_input::clear_focus();
            return Ok(());
        }
        let pid = u32::try_from(pid).map_err(|_| ERR_SRCH)?;
        if !super::virtio_input::is_live_pid(pid) {
            return Err(ERR_SRCH);
        }
        super::virtio_input::set_focus(pid);
        Ok(())
    }

    fn task_list(&mut self, buf: &mut [u8]) -> Result<usize, i64> {
        // Desktop Phase 3: fill `buf` with `TaskInfo` entries
        // (one per live userspace task, pid order) — the
        // compositor's panel list. A buffer holding no whole
        // entry returns `Ok(0)`, never an error. Kernel tasks
        // (idle, workers) are not listed. The scheduler lock is
        // the only lock taken (the syscall runs with interrupts
        // off, so the timer cannot interleave on it). x86 never
        // overrides this: the trait default answers `-ENOSYS`.
        use rustos_scheduler::TaskState;
        use rustos_syscall::{TaskInfo, TASK_INFO_LEN};
        let capacity = buf.len() / TASK_INFO_LEN;
        if capacity == 0 {
            return Ok(0);
        }
        let tasks = super::tasks::scheduler_for(0).lock();
        let mut n = 0usize;
        for task in tasks.tasks() {
            if n >= capacity {
                break;
            }
            if !task.is_user || task.state == TaskState::Terminated {
                continue;
            }
            let info = TaskInfo::from_pid_name(task.id.0, task.name);
            let slot = &mut buf[n * TASK_INFO_LEN..(n + 1) * TASK_INFO_LEN];
            slot.copy_from_slice(&info.to_bytes());
            n += 1;
        }
        Ok(n)
    }

    fn fb_takeover(&mut self) -> Result<u64, i64> {
        // Desktop Phase 2: register this task as the compositor
        // (`gpu::take_over`) — after this the kernel stops
        // mirroring console prints to the display (the display
        // keeps the last mirrored frame until the compositor's
        // first blit clears it), and only this task may `fb_blit`
        // / `surface_read`. Idempotent for the owner (an init
        // restart re-registers cleanly); a second caller is
        // `-EBUSY`. x86 never overrides this: the trait default
        // answers `-ENOSYS` there.
        super::gpu::take_over(self.current_pid())?;
        Ok(0)
    }

    fn fb_blit(&mut self, pixels: &[u8], x: u32, y: u32, w: u32, h: u32) -> Result<u64, i64> {
        // Desktop Phase 2: compositor-only — the gate lives here,
        // not in `gpu::blit` (which does not know the caller).
        // The handler validated the buffer and the geometry; the
        // blit copies the rect into the kernel framebuffer and
        // flushes it (or `-EAGAIN` when the GPU lock is busy —
        // the compositor retries next frame). x86 never overrides
        // this: the trait default answers `-ENOSYS` there.
        if !super::gpu::is_compositor(self.current_pid()) {
            return Err(ERR_PERM);
        }
        super::gpu::blit(pixels, x, y, w, h)?;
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
        // Desktop Phase 2: into the kernel relay pool
        // (`crate::surfaces`), owned by the submitting pid. The
        // id travels as u64 (the register), the pool holds u32s —
        // an id past u32 is no surface at all (`-ESRCH`, never a
        // truncation). x86 never overrides this: the trait
        // default answers `-ENOSYS` there.
        let id = u32::try_from(id).map_err(|_| ERR_SRCH)?;
        Ok(crate::surfaces::submit(self.current_pid(), id, x, y, w, h, z, pixels)? as u64)
    }

    fn surface_destroy(&mut self, id: u64) -> Result<u64, i64> {
        // Desktop Phase 2: out of the relay pool — the caller's
        // own surface only (the pool enforces it). x86 never
        // overrides this: the trait default answers `-ENOSYS`.
        let id = u32::try_from(id).map_err(|_| ERR_SRCH)?;
        crate::surfaces::destroy(self.current_pid(), id)?;
        Ok(0)
    }

    fn surface_read(&mut self, id: u64, buf: &mut [u8]) -> Result<usize, i64> {
        // Desktop Phase 2: compositor-only — the gate lives here,
        // not in the pool (which does not know who the
        // compositor is). A zero-length `buf` probes for the total
        // size. x86 never overrides this: the trait default
        // answers `-ENOSYS` there.
        if !super::gpu::is_compositor(self.current_pid()) {
            return Err(ERR_PERM);
        }
        let id = u32::try_from(id).map_err(|_| ERR_SRCH)?;
        crate::surfaces::read(id, buf)
    }
}

/// The Rust half of the `ecall` handler, called from
/// `riscv_trap_handler` with the trap's register arguments (number
/// from `a7`, args from `a0`–`a2`). Returns the value that goes
/// back in the caller's `a0`.
///
/// Never returns for `exit`: the calling task is terminated and
/// the kernel switches to the next Ready task (which never returns
/// here either — see `exit_current_task`). Exiting pid 0 (the
/// kernel itself, or no task at all) has nowhere to switch to, so
/// it prints the exit and halts, as in Batch 6.
pub fn riscv_syscall_entry(number: u64, a0: u64, a1: u64, a2: u64) -> i64 {
    let mut devices = RiscvDevices;
    match crate::syscall::dispatch(number, a0, a1, a2, &mut devices) {
        SyscallOutcome::Returned(ret) => ret,
        SyscallOutcome::Exited(code) => {
            let pid = devices.current_pid();
            riscv_println!("syscall: pid {} exited with code {}", pid, code);
            if pid == KERNEL_PID {
                crate::hlt_loop();
            }
            interrupts::exit_current_task(code);
            // exit_current_task only returns when no task is left
            // to run (it switches away otherwise, never returning).
            crate::hlt_loop();
        }
        SyscallOutcome::Blocked => {
            // No kernel handler returns Blocked (`msg_recv`
            // blocks inside its handler); reaching here is a
            // kernel bug, not a caller error. Halt loudly rather
            // than returning a bogus value to userspace.
            riscv_println!("syscall: Blocked reached the entry — impossible");
            crate::hlt_loop();
        }
    }
}
