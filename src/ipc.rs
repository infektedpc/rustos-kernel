//! IPC: the kernel side of the per-task mailboxes (Batch 12).
//!
//! The pure queue model lives in `rustos-ipc` ([`Mailboxes`]:
//! one FIFO mailbox per pid, bounded, copy semantics). This
//! module owns the single table behind a lock ([`MAILBOXES`])
//! and maps its errors to the negative errnos the dispatcher
//! returns. The blocking/waking lives with the scheduler
//! ([`crate::interrupts::scheduler_block_ipc`] parks a receiver,
//! [`crate::interrupts::ipc_wake`] wakes it); this module only
//! moves messages and owns the lifecycle.
//!
//! ## Lifecycle
//!
//! A mailbox exists exactly while its task exists:
//! [`create`] when a task is created ([`crate::interrupts::init_tasks`]
//! for pid 0/1, [`crate::interrupts::add_user_task`] for userspace
//! programs), [`drop`] when it exits or is killed (inside
//! [`crate::interrupts::exit_current_task`], which the fault path
//! also funnels through). A send to a dead or unknown pid is
//! `-ESRCH`, never a message into the void. Queued messages die
//! with the mailbox.
//!
//! ## Locking
//!
//! [`MAILBOXES`] is a `spin::Mutex`; the send path never holds
//! it across the wake — [`send`] enqueues, drops the lock, and
//! only then calls `ipc_wake` (which takes the `SCHEDULER`
//! lock). The two locks are therefore never nested in that
//! order, and the lifecycle calls (taken with `SCHEDULER` held)
//! nest the other way round (`SCHEDULER` -> `MAILBOXES`) —
//! no inversion is possible. Both are switch-free critical
//! sections on a single CPU with interrupts off (the syscall
//! gate), so the order cannot deadlock either way.
//!
//! ## The wake cannot be lost
//!
//! `send` enqueues *before* waking, and the receiver re-checks
//! its mailbox after every wake: a receiver that has not blocked
//! yet finds the message already queued when it calls `msg_recv`
//! and never blocks at all; a receiver already blocked is woken
//! by the send. There is no window in which a message sits
//! queued with nobody to wake, or a wake fires with nothing
//! queued.

use rustos_ipc::{Mailboxes, RecvError, SendError};
use spin::Mutex;

/// `blocked_on` reason for a task parked in `msg_recv`
/// (scheduler reasons: 0 = I/O, 1 = timer, 2 = join; see
/// `rustos-scheduler/src/task.rs`).
pub const BLOCKED_ON_IPC: u32 = 3;

/// The per-pid mailbox table, owned by the kernel.
pub static MAILBOXES: Mutex<Mailboxes> = Mutex::new(Mailboxes::new());

/// Create a mailbox for `pid`. Returns false when one already
/// exists (idempotent — the boot self-test creates pid 0's
/// mailbox before `init_tasks` creates it again).
pub fn create(pid: u32) -> bool {
    MAILBOXES.lock().create(pid)
}

/// Drop `pid`'s mailbox and any messages still queued in it.
/// Returns false when there was no mailbox.
pub fn drop(pid: u32) -> bool {
    MAILBOXES.lock().drop(pid)
}

/// Send `msg` to `dst`'s mailbox, then wake a receiver blocked
/// on IPC for that pid (if any). Returns the bytes queued.
/// Errors, as the negative errnos the dispatcher returns:
/// unknown/dead pid `-ESRCH`, full mailbox `-EAGAIN`, empty or
/// over-long message `-EINVAL`.
pub fn send(dst: u32, msg: &[u8]) -> Result<usize, i64> {
    let queued = send_to(&mut MAILBOXES.lock(), dst, msg);
    if queued.is_ok() {
        // The message is queued before the wake (see the module
        // docs): the receiver cannot miss it.
        crate::interrupts::ipc_wake(dst);
    }
    queued
}

/// Copy the oldest message out of `pid`'s mailbox into `buf`.
/// Returns the byte count. Errors, as negative errnos: empty
/// mailbox `-EAGAIN`, buffer too small `-EINVAL` (the message
/// stays queued), no mailbox `-ESRCH`.
pub fn try_recv(pid: u32, buf: &mut [u8]) -> Result<usize, i64> {
    try_recv_from(&mut MAILBOXES.lock(), pid, buf)
}

/// [`send`] over an explicit table instead of the static: the
/// host tests drive the real dispatcher against a local table
/// this way (the static is kernel-only state). Error mapping is
/// shared with [`send`], so the tests pin the real errnos.
pub fn send_to(table: &mut Mailboxes, dst: u32, msg: &[u8]) -> Result<usize, i64> {
    match table.send_to(dst, msg) {
        Ok(()) => Ok(msg.len()),
        Err(SendError::NoReceiver) => Err(crate::syscall::ERR_SRCH),
        Err(SendError::Full) => Err(crate::syscall::ERR_AGAIN),
        Err(SendError::TooLong) => Err(crate::syscall::ERR_INVAL),
    }
}

/// [`try_recv`] over an explicit table instead of the static
/// (same reason as [`send_to`]).
pub fn try_recv_from(table: &mut Mailboxes, pid: u32, buf: &mut [u8]) -> Result<usize, i64> {
    match table.try_recv(pid, buf) {
        Ok(n) => Ok(n),
        Err(RecvError::Empty) => Err(crate::syscall::ERR_AGAIN),
        Err(RecvError::TooSmall) => Err(crate::syscall::ERR_INVAL),
        Err(RecvError::NoMailbox) => Err(crate::syscall::ERR_SRCH),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_mapping_matches_the_dispatch_contract() {
        // The mapping the handlers (and therefore the userspace
        // programs) see: unknown pid -ESRCH, full -EAGAIN, bad
        // length -EINVAL; empty -EAGAIN, too-small buffer
        // -EINVAL, no mailbox -ESRCH.
        let mut t = Mailboxes::new();
        t.create(2);
        assert_eq!(send_to(&mut t, 9, b"hi"), Err(-3));
        assert_eq!(send_to(&mut t, 2, b""), Err(-22));
        assert_eq!(send_to(&mut t, 2, &[b'x'; 257]), Err(-22));
        for _ in 0..8 {
            send_to(&mut t, 2, b"x").unwrap();
        }
        assert_eq!(send_to(&mut t, 2, b"ninth"), Err(-11));
        let mut buf = [0u8; 16];
        assert_eq!(try_recv_from(&mut t, 9, &mut buf), Err(-3));
        let mut small = [0u8; 1];
        // The first queued message is 1 byte ("x"), so a 1-byte
        // buffer receives it; drain all 8, then the mailbox is
        // empty.
        for _ in 0..8 {
            assert_eq!(try_recv_from(&mut t, 2, &mut buf), Ok(1));
        }
        assert_eq!(try_recv_from(&mut t, 2, &mut buf), Err(-11));
        // Too-small buffer: a 5-byte message against a 3-byte
        // buffer is -EINVAL and the message stays queued.
        send_to(&mut t, 2, b"hello").unwrap();
        assert_eq!(try_recv_from(&mut t, 2, &mut small), Err(-22));
        assert_eq!(try_recv_from(&mut t, 2, &mut buf), Ok(5));
        assert_eq!(&buf[..5], b"hello");
    }
}
