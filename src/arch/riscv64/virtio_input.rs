//! The riscv64 virtio-input glue (Desktop Phase 1): the kernel
//! half of Builder 1's `rustos-storage` virtio-input driver —
//! probe every DTB virtio slot for device ID 18, keep the
//! keyboards and mice that come up, wire their PLIC IRQs, and
//! feed their events into one kernel ring the `input_poll`
//! syscall (1005) drains.
//!
//! The device model, from the driver (`rustos-storage`):
//! one slot is one device (a keyboard and a mouse are two slots,
//! two devices, same device ID 18 — the bitmaps classify them),
//! the IRQ is a platform property (DTB slot `i` → IRQ `1 + i`),
//! and the driver takes no IRQ parameter. The kernel owns the
//! PLIC side: `init_input` enables each live device's IRQ on
//! hart 0's S-mode context, and the trap handler
//! ([`trap::handle_external`](super::trap::handle_external))
//! claims the IRQ, calls [`handle_input_irq`] to ack + drain,
//! and completes it.
//!
//! ## The event path
//!
//! Trap handler → [`handle_input_irq`] (ack, bounded drain of at
//! most `MAX_DRAIN` = 64 events into a stack scratch, re-tagged
//! with the device kind) → [`InputEventRing`] (one queue for both
//! keyboards and mice — the `kind` tag in each event says which
//! device it came from) → `input_poll` pops one event at a time
//! into the caller's buffer. The ring is bounded and drops the
//! newest event when full — the same discipline as the UART
//! [`RingBuffer`](super::input::RingBuffer): the earliest
//! keystrokes are the ones the shell needs, and a dropped event
//! is visible (the key never arrives) where a wedged handler
//! would not be. The handler prints nothing and allocates
//! nothing: the drain scratch is a stack array, the ring is a
//! static, and the only locks are two `spin::Mutex`es taken one
//! at a time (never nested — see `handle_input_irq`).
//!
//! ## Capacity
//!
//! 128 events. A keypress is 2–3 events (key + `SYN_REPORT`);
//! a mouse move is 3–4 (`REL_X`, `REL_Y`, `SYN_REPORT`). 128
//! holds several seconds of frantic typing or a long mouse
//! drag between shell polls — the shell polls, then yields, so
//! the ring drains on every quantum — and costs 1.5 KiB of BSS
//! (128 × 12 bytes). A full ring means the consumer has not
//! polled for a long time, and dropping the newest is the right
//! loss: the shell reads a line from its first keystroke.
//!
//! ## What this module does not do
//!
//! No key decoding: the kernel delivers raw evdev triples
//! (type/code/value) and the kind tag, nothing else — the
//! userspace input layer owns keymaps and mouse acceleration.
//! Focus and input routing ARE kernel-side since Desktop Phase 3
//! (see [`is_deliverable`] / [`poll_input_event_routed`]):
//! keyboard events go only to the focused pid, mouse events only
//! to the takeover pid, and a caller that may not take an event
//! gets `-EAGAIN` without consuming it. No blocking poll:
//! `input_poll` returns `-EAGAIN` on an empty queue, like
//! `msg_try_recv`.
//! No LED/status feedback yet: `send_status` exists on the
//! driver but nothing calls it in this phase (a Caps Lock LED
//! is a userspace decision, and the shell has no LED state to
//! send). The UART input ring and the serial shell are
//! untouched — a boot with no virtio-input device at all prints
//! `input: no input device (...); serial-only input` and the
//! shell reads the UART exactly as before.
//!
//! The pure half ([`InputEventRing`], [`find_input_slots`]) has
//! no CSR access, no asm, no allocation beyond the `Vec` the
//! slot scan returns — so this file is aliased into `arch` for
//! host tests (see `arch/mod.rs`), the same way `net.rs` is:
//! the ring the trap handler fills and `input_poll` drains is
//! the same code the host tests drive.

use alloc::vec::Vec;
use rustos_storage::{InputKind, VIRTIO_DEV_INPUT};
use rustos_syscall::{InputEvent, INPUT_KIND_KEYBOARD, INPUT_KIND_MOUSE, INPUT_KIND_UNKNOWN};

// The driver imports below are riscv64-only (the live-device
// half is gated on the target, like `net.rs`'s): ungated they
// would be unused on the host, where only the pure ring and the
// slot scan compile.
#[cfg(target_arch = "riscv64")]
use rustos_storage::ahci::Mmio;
#[cfg(target_arch = "riscv64")]
use rustos_storage::{virtio_input::MAX_DRAIN, VirtioInputDevice, VirtioInputEvent, VirtioMmio};
#[cfg(target_arch = "riscv64")]
use rustos_syscall::INPUT_EVENT_LEN;
#[cfg(target_arch = "riscv64")]
use crate::syscall::ERR_AGAIN;

/// Capacity of the kernel input event ring, in events (see the
/// module docs for why 128).
pub const INPUT_EVENT_CAPACITY: usize = 128;

/// Most live input devices the kernel holds at once: QEMU `virt`
/// has at most 8 virtio slots, and a desktop boot has two input
/// devices (keyboard + mouse) — 4 leaves room for a tablet as
/// well, without sizing the static for a machine that cannot
/// exist.
pub const MAX_INPUT_DEVICES: usize = 4;

/// A fixed-size event ring: the trap handler's `push` side and
/// `input_poll`'s `pop` side. The same shape as the UART
/// [`RingBuffer`](super::input::RingBuffer) — fixed array, head /
/// tail / len — but over [`InputEvent`]s (12 bytes each) instead
/// of bytes, and one queue for every input device (the `kind` tag
/// in each event is the device). Single producer, single consumer
/// in practice (trap handler vs syscall path), but the kernel
/// guards it with a `spin::Mutex` anyway — both sides run with
/// interrupts off, so the lock is uncontended and cannot deadlock.
#[derive(Clone, Debug)]
pub struct InputEventRing {
    buf: [InputEvent; INPUT_EVENT_CAPACITY],
    /// Next write slot.
    head: usize,
    /// Next read slot.
    tail: usize,
    /// Events currently held.
    len: usize,
}

impl Default for InputEventRing {
    /// An empty ring — the same as `new()`. Manual, because
    /// `[InputEvent; 128]` has no `Default` (arrays only
    /// implement it up to length 32), so `#[derive(Default)]`
    /// cannot work here.
    fn default() -> Self {
        Self::new()
    }
}

impl InputEventRing {
    /// An empty ring. `const` so the kernel's static can hold it.
    pub const fn new() -> Self {
        Self {
            buf: [InputEvent::new(0, 0, 0, 0); INPUT_EVENT_CAPACITY],
            head: 0,
            tail: 0,
            len: 0,
        }
    }

    /// Events currently held.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when no event is held.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// True when no more events fit.
    pub fn is_full(&self) -> bool {
        self.len == INPUT_EVENT_CAPACITY
    }

    /// Push one event. Returns `false` (event dropped) when full
    /// — the newest event is the one lost, so the earliest
    /// keystrokes (the ones the shell needs) survive.
    pub fn push(&mut self, ev: InputEvent) -> bool {
        if self.is_full() {
            return false;
        }
        self.buf[self.head] = ev;
        self.head = (self.head + 1) % INPUT_EVENT_CAPACITY;
        self.len += 1;
        true
    }

    /// Pop the oldest event, or `None` when empty.
    pub fn pop(&mut self) -> Option<InputEvent> {
        if self.is_empty() {
            return None;
        }
        let ev = self.buf[self.tail];
        self.tail = (self.tail + 1) % INPUT_EVENT_CAPACITY;
        self.len -= 1;
        Some(ev)
    }

    /// Pop the oldest event `pred` accepts, or `None` when no
    /// queued event matches. Desktop Phase 3 (focus routing):
    /// a caller whose pid does not match an event's destination
    /// must NOT consume it, so the pop scans past non-matching
    /// events (preserving their order — the events after the
    /// taken one shift one slot toward the tail) and takes the
    /// first match. Order among the events one caller can take
    /// is still FIFO. Bounded: at most one scan of the ring
    /// (128 events), no allocation, no spin.
    pub fn pop_routed(&mut self, mut pred: impl FnMut(&InputEvent) -> bool) -> Option<InputEvent> {
        let mut at = None;
        for off in 0..self.len {
            let idx = (self.tail + off) % INPUT_EVENT_CAPACITY;
            if pred(&self.buf[idx]) {
                at = Some(off);
                break;
            }
        }
        let at = at?;
        let idx = (self.tail + at) % INPUT_EVENT_CAPACITY;
        let ev = self.buf[idx];
        // Close the gap: every event after the taken one shifts
        // one slot toward the tail (the taken slot is the only
        // one that moves — the head follows the new length).
        for off in at..self.len - 1 {
            let dst = (self.tail + off) % INPUT_EVENT_CAPACITY;
            let src = (self.tail + off + 1) % INPUT_EVENT_CAPACITY;
            self.buf[dst] = self.buf[src];
        }
        self.len -= 1;
        self.head = (self.tail + self.len) % INPUT_EVENT_CAPACITY;
        Some(ev)
    }
}

/// Find every input device among the DTB's virtio-mmio slots:
/// every slot whose `probe` answers with device ID 18. `probe`
/// maps a slot base to its device ID (`None` when the slot holds
/// no virtio device at all, or a device that is not an input
/// device — the caller reads the ID; the probe itself is
/// read-only, so probing a blk/gpu/net slot is harmless).
/// Returns the (slot index, base, PLIC IRQ) of each input slot,
/// in slot order. Pure — host-tested (see the test module). The
/// same shape as `net::find_net_slot`, but collecting every
/// match instead of the first: a keyboard and a mouse are two
/// slots, and both must come up.
pub fn find_input_slots<F>(slots: &[(usize, u32)], mut probe: F) -> Vec<(usize, usize, u32)>
where
    F: FnMut(usize) -> Option<u32>,
{
    let mut found = Vec::new();
    for (i, &(base, irq)) in slots.iter().enumerate() {
        if probe(base) == Some(VIRTIO_DEV_INPUT) {
            found.push((i, base, irq));
        }
    }
    found
}

/// The ABI kind tag for a driver [`InputKind`]: the value that
/// goes in [`InputEvent::kind`] so userspace can tell a keyboard
/// event from a mouse event in the one shared queue.
pub fn kind_tag(kind: InputKind) -> u16 {
    match kind {
        InputKind::Keyboard => INPUT_KIND_KEYBOARD,
        InputKind::Mouse => INPUT_KIND_MOUSE,
        InputKind::Unknown => INPUT_KIND_UNKNOWN,
    }
}

/// The boot-line word for a driver [`InputKind`]: `keyboard`,
/// `mouse`, or `unknown` (a tablet reports absolute axes only,
/// so it classifies `Unknown` — it still comes up, and its
/// events still carry the tag).
pub fn kind_name(kind: InputKind) -> &'static str {
    match kind {
        InputKind::Keyboard => "keyboard",
        InputKind::Mouse => "mouse",
        InputKind::Unknown => "unknown",
    }
}

/// Whether `ev` may be delivered to a caller with pid
/// `caller_pid` (Desktop Phase 3 — focus / input routing). Pure,
/// so host tests drive the routing rule without a device.
///
/// * Keyboard events go ONLY to the focused pid while a focus is
///   set; with no focus set, any poller gets them (the legacy
///   Phase 1 behaviour). They NEVER go to the compositor: it has
///   no text input, and Phase 3 ends the Phase 2 bug where a
///   keystroke the compositor dropped never reached the shell.
/// * Mouse events — and `Unknown` events (a tablet is a pointer,
///   absolute axes and all) — go ONLY to the framebuffer-takeover
///   pid (the compositor) once one exists; with no takeover, any
///   poller gets them (legacy).
/// * A kind tag outside the three the driver produces (impossible
///   from [`kind_tag`], belt-and-braces here) is legacy: any
///   poller.
///
/// A caller the rule rejects gets `-EAGAIN` WITHOUT consuming
/// the event: the pop is [`InputEventRing::pop_routed`], which
/// scans past the events this caller may not take.
///
/// Why one shared ring with conditional-consume, not per-task
/// queues: the ring is the only queue the trap handler writes
/// (one producer, one lock, no per-task allocation on the IRQ
/// path), and routing is a read-side predicate — a second queue
/// would double the IRQ-path bookkeeping for a distinction the
/// consumer can make at pop time. The cost is a bounded scan
/// (at most 128 events) per poll, against a ring that drains on
/// every quantum.
pub fn is_deliverable(
    ev: &InputEvent,
    caller_pid: u32,
    focused_pid: Option<u32>,
    compositor_pid: u32,
) -> bool {
    match ev.kind {
        INPUT_KIND_KEYBOARD => {
            // The compositor never takes keyboard events, focused
            // or not — it has no text input to give them to.
            if compositor_pid != 0 && caller_pid == compositor_pid {
                return false;
            }
            match focused_pid {
                None => true,
                Some(focused) => caller_pid == focused,
            }
        }
        INPUT_KIND_MOUSE | INPUT_KIND_UNKNOWN => {
            // Pointer-class: the compositor owns the pointer once
            // it has taken over; before that, any poller.
            if compositor_pid == 0 {
                true
            } else {
                caller_pid == compositor_pid
            }
        }
        // An unknown kind tag: legacy, any poller.
        _ => true,
    }
}

// ----------------------------------------------------------------
// The riscv64-only half: the live devices, `init_input`, the trap
// handler's drain, the syscall-facing pop.
// ----------------------------------------------------------------

#[cfg(target_arch = "riscv64")]
use core::sync::atomic::{AtomicU32, Ordering};
#[cfg(target_arch = "riscv64")]
use spin::Mutex;

/// Raw MMIO over a virtio-mmio slot (the same shape as the disk
/// driver's `PhysMmio` and the net driver's `NetMmio`: each
/// driver module owns its `Mmio` impl; the identity map covers
/// the virtio-mmio slots, so the raw pointer is sound for the
/// same reason as the disk driver's — the slot is a device
/// register block, never RAM, and only this driver touches it).
#[cfg(target_arch = "riscv64")]
struct InputMmio {
    base: *mut u8,
}

#[cfg(target_arch = "riscv64")]
impl InputMmio {
    /// # Safety
    ///
    /// The caller must have the page at `base` mapped as MMIO
    /// (the identity map covers it — see the module docs).
    unsafe fn new(base: usize) -> Self {
        Self { base: base as *mut u8 }
    }
}

#[cfg(target_arch = "riscv64")]
impl Mmio for InputMmio {
    fn read_u32(&mut self, offset: u32) -> u32 {
        // SAFETY: `base` is a mapped virtio-mmio block (see
        // `new`), and the offset is a dword inside it — the
        // driver only ever reads the registers the spec defines.
        unsafe {
            core::ptr::read_volatile((self.base as *const u32).add((offset / 4) as usize))
        }
    }

    fn write_u32(&mut self, offset: u32, value: u32) {
        // SAFETY: as above.
        unsafe { core::ptr::write_volatile((self.base as *mut u32).add((offset / 4) as usize), value) }
    }
}

// The device is single-flight polling behind the INPUTS mutex
// (one hart takes the external interrupt, interrupts off on the
// trap path) — the same justification as the net driver's
// `NetMmio` `Send`.
#[cfg(target_arch = "riscv64")]
unsafe impl Send for InputMmio {}

/// One live input device: the driver plus the DTB facts the trap
/// handler needs (PLIC IRQ, kind). The slot index lives in
/// [`InputInfo`] (the boot line), not here — the handler looks
/// devices up by IRQ, never by slot.
#[cfg(target_arch = "riscv64")]
struct LiveInput {
    device: VirtioInputDevice<InputMmio>,
    irq: u32,
    kind: InputKind,
}

/// The live input devices, once [`init_input`] has run. A fixed
/// array, not a `Vec`: no allocation at bring-up, and the trap
/// handler's lookup is a four-entry scan.
#[cfg(target_arch = "riscv64")]
static INPUTS: Mutex<[Option<LiveInput>; MAX_INPUT_DEVICES]> =
    Mutex::new([None, None, None, None]);

/// The kernel input event ring: every live device's events land
/// here, kind-tagged, oldest first. The trap handler pushes
/// ([`handle_input_irq`]), `input_poll` pops
/// ([`poll_input_event_routed`]).
#[cfg(target_arch = "riscv64")]
static INPUT_RING: Mutex<InputEventRing> = Mutex::new(InputEventRing::new());

/// The keyboard-focus pid (Desktop Phase 3): 0 while no focus is
/// set (the legacy Phase 1 behaviour — any poller gets keyboard
/// events). One atomic, not a lock: `focus_set` writes it, the
/// poll path reads it, and the exit path never touches it — a
/// stale focus (the focused task exited) clears lazily, on the
/// next poll that finds the pid dead (see
/// [`poll_input_event_routed`]), so no exit-path hook is needed
/// and a dead terminal can never wedge the keyboard.
#[cfg(target_arch = "riscv64")]
static FOCUSED_PID: AtomicU32 = AtomicU32::new(0);

/// Set the keyboard focus to `pid` (Desktop Phase 3): the
/// `focus_set` syscall's write side. The caller validated the
/// pid (see [`is_live_pid`]); 0 is never stored here (clearing
/// goes through [`clear_focus`]).
#[cfg(target_arch = "riscv64")]
pub fn set_focus(pid: u32) {
    FOCUSED_PID.store(pid, Ordering::SeqCst);
}

/// Clear the keyboard focus (Desktop Phase 3): the `focus_set`
/// syscall's `pid == 0` case — back to legacy any-poller
/// keyboard delivery.
#[cfg(target_arch = "riscv64")]
pub fn clear_focus() {
    FOCUSED_PID.store(0, Ordering::SeqCst);
}

/// The focused pid, or `None` while no focus is set.
#[cfg(target_arch = "riscv64")]
pub fn focused_pid() -> Option<u32> {
    match FOCUSED_PID.load(Ordering::SeqCst) {
        0 => None,
        pid => Some(pid),
    }
}

/// True when `pid` is a live (non-`Terminated`) task on hart 0's
/// scheduler — the userspace tasks all live there (see
/// [`super::tasks`]). The `focus_set` validation: an unknown or
/// dead pid is `-ESRCH`, never a focus that points at nothing.
/// Kernel tasks count as live here (they are in the table), but
/// no kernel task ever polls `input_poll`, so focusing one is
/// harmless and pointless in equal measure.
#[cfg(target_arch = "riscv64")]
pub fn is_live_pid(pid: u32) -> bool {
    use rustos_scheduler::TaskState;
    super::tasks::scheduler_for(0)
        .lock()
        .tasks()
        .iter()
        .any(|t| t.id.0 == pid as u64 && t.state != TaskState::Terminated)
}

/// What [`init_input`] established about one device, for the
/// boot line.
#[cfg(target_arch = "riscv64")]
pub struct InputInfo {
    /// The DTB slot index of the device.
    pub slot: usize,
    /// The PLIC IRQ of the device (DTB slot `i` → IRQ `1 + i`).
    pub irq: u32,
    /// What the driver classified it as.
    pub kind: InputKind,
}

/// The real probe for [`find_input_slots`]: a fresh transport
/// over the slot, answering with its device ID (`None` when the
/// slot holds no virtio device at all). Read-only — the status
/// dance happens later, in `VirtioInputDevice::new`.
#[cfg(all(not(test), target_arch = "riscv64"))]
pub fn probe_input_slot(base: usize) -> Option<u32> {
    // SAFETY: the identity map covers the virtio slots as device
    // megapages (see the module docs); `base` came from the
    // DTB's `virtio,mmio` node, so it is a real slot.
    let mut t = VirtioMmio::new(unsafe { InputMmio::new(base) });
    t.probe(VIRTIO_DEV_INPUT).ok()
}

/// Bring up every virtio-input device in `slots` and install
/// them, returning what came up (in slot order) for the boot
/// lines. A slot that is not an input device, or a device whose
/// init fails, is skipped with a boot line — never a halt — and
/// an empty return means no input device at all (the caller
/// prints the serial-only line and the boot continues). The
/// PLIC IRQ of each live device is enabled here, on hart 0's
/// S-mode context — after the device is installed, so an IRQ
/// can never fire for a device the handler does not know, and
/// before interrupts go on (bring-up runs with interrupts off),
/// so the enable cannot race a trap. An `Unknown` device still
/// comes up: a tablet's events carry the `Unknown` tag and a
/// consumer that understands absolute axes can use them.
///
/// Lock order: the device install takes the `INPUTS` lock and
/// drops it before the PLIC enable takes the PLIC lock — the
/// trap path nests the other way round (PLIC lock held by
/// `handle_external`, then `INPUTS`, then the ring), and no path
/// ever takes the PLIC lock under the `INPUTS` lock, so the two
/// orders cannot deadlock.
#[cfg(target_arch = "riscv64")]
pub fn init_input(slots: &[(usize, u32)]) -> Vec<InputInfo> {
    let mut infos = Vec::new();
    for (slot, base, irq) in find_input_slots(slots, probe_input_slot) {
        // SAFETY: the identity map covers the virtio slots as
        // device megapages (see the module docs); `base` came
        // from the DTB's `virtio,mmio` node, and the probe just
        // identified it as an input device.
        let device = match VirtioInputDevice::new(unsafe { InputMmio::new(base) }) {
            Ok(d) => d,
            Err(e) => {
                crate::riscv_println!(
                    "input: virtio-input slot {} init failed ({:?}); skipped",
                    slot, e
                );
                continue;
            }
        };
        let kind = device.kind();
        let installed = {
            let mut inputs = INPUTS.lock();
            match inputs.iter_mut().find(|e| e.is_none()) {
                Some(entry) => {
                    *entry = Some(LiveInput {
                        device,
                        irq,
                        kind,
                    });
                    true
                }
                None => false,
            }
        };
        if !installed {
            crate::riscv_println!(
                "input: virtio-input {} slot {} (irq {}) has nowhere to live ({} devices max); skipped",
                kind_name(kind),
                slot,
                irq,
                MAX_INPUT_DEVICES
            );
            continue;
        }
        super::trap::enable_plic_irq(irq);
        infos.push(InputInfo { slot, irq, kind });
    }
    infos
}

/// Drain one input device's IRQ into the kernel event ring: the
/// trap handler's arm for an input IRQ (called from
/// [`handle_external`](super::trap::handle_external) after the
/// PLIC claim). Returns `true` when `irq` belongs to a live
/// input device (the handler completes it), `false` when it does
/// not (the handler reports it as unexpected instead).
///
/// Bounded and allocation-free: the ack reads + clears the
/// device's interrupt status, then at most `MAX_DRAIN` (64)
/// events are drained into a stack scratch — a chatty device
/// cannot wedge the handler; any remainder stays queued for the
/// next IRQ. The drained events are re-tagged with the device
/// kind and pushed into the shared ring, oldest first; a full
/// ring drops the newest. No print from this path.
///
/// The two locks are never held at once: the drain runs under
/// the `INPUTS` lock (the scratch and the kind come out of it),
/// the lock is dropped, and only then is the ring lock taken
/// for the push. The syscall pop side takes only the ring lock,
/// so no nesting order exists to invert.
#[cfg(target_arch = "riscv64")]
pub fn handle_input_irq(irq: u32) -> bool {
    let drained = {
        let mut inputs = INPUTS.lock();
        let Some(live) = inputs.iter_mut().flatten().find(|l| l.irq == irq) else {
            return false;
        };
        let status = live.device.interrupt_status();
        live.device.ack_interrupt(status);
        let mut scratch = [VirtioInputEvent::new(0, 0, 0); MAX_DRAIN];
        let n = live.device.drain_events(&mut scratch);
        (live.kind, scratch, n)
    };
    let (kind, scratch, n) = drained;
    let tag = kind_tag(kind);
    let mut ring = INPUT_RING.lock();
    for ev in &scratch[..n] {
        ring.push(InputEvent::new(tag, ev.ev_type, ev.code, ev.value));
    }
    true
}

/// Pop one queued input event into `out` (exactly one
/// [`InputEvent`], [`INPUT_EVENT_LEN`] bytes), routed by focus
/// (Desktop Phase 3): `Ok(1)` (one event delivered), or
/// `Err(-EAGAIN)` when the ring holds nothing THIS caller may
/// take. The syscall-facing pop —
/// [`RiscvDevices::input_try_poll`](super::syscall::RiscvDevices::input_try_poll)
/// calls this after the handler has validated the caller's
/// buffer, and copies the bytes out.
///
/// The routing is [`is_deliverable`] over the caller's pid, the
/// current focus, and the takeover pid: a keyboard event for
/// another pid, or a mouse event for the compositor, stays queued
/// — the pop is conditional-consume
/// ([`InputEventRing::pop_routed`]), so a non-matching caller
/// never eats another task's input. A focus that points at a dead
/// pid clears itself here (the poll that finds the focused task
/// gone treats focus as unset from then on), so a dead terminal
/// can never wedge the keyboard — no exit-path hook needed.
///
/// The only lock is the ring lock (the focus and takeover pids
/// are atomics, read before it); the syscall pop side takes only
/// the ring lock, so no nesting order exists to invert.
#[cfg(target_arch = "riscv64")]
pub fn poll_input_event_routed(
    out: &mut [u8; INPUT_EVENT_LEN],
    caller_pid: u32,
) -> Result<usize, i64> {
    // A stale focus self-heals: the focused task is gone, so the
    // keyboard goes back to legacy any-poller delivery — and the
    // stale pid is cleared, so the state stops lying.
    let mut focused = focused_pid();
    if let Some(pid) = focused {
        if !is_live_pid(pid) {
            clear_focus();
            focused = None;
        }
    }
    let compositor = super::gpu::compositor_pid();
    let mut ring = INPUT_RING.lock();
    match ring.pop_routed(|ev| is_deliverable(ev, caller_pid, focused, compositor)) {
        Some(ev) => {
            out.copy_from_slice(&ev.to_bytes());
            Ok(1)
        }
        None => Err(ERR_AGAIN),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustos_syscall::{INPUT_KIND_KEYBOARD, INPUT_KIND_MOUSE};

    fn key(code: u16, value: i32) -> InputEvent {
        InputEvent::new(INPUT_KIND_KEYBOARD, 1, code, value)
    }

    fn rel(code: u16, value: i32) -> InputEvent {
        InputEvent::new(INPUT_KIND_MOUSE, 2, code, value)
    }

    #[test]
    fn empty_push_pop_round_trip() {
        let mut ring = InputEventRing::new();
        assert!(ring.is_empty());
        assert_eq!(ring.len(), 0);
        assert_eq!(ring.pop(), None);
        assert!(ring.push(key(30, 1)));
        assert!(!ring.is_empty());
        assert_eq!(ring.len(), 1);
        assert_eq!(ring.pop(), Some(key(30, 1)));
        assert!(ring.is_empty());
        assert_eq!(ring.pop(), None);
    }

    #[test]
    fn fifo_order_is_preserved_across_kinds() {
        // One queue for both devices: a keypress, a mouse move,
        // and the key release come out in arrival order, tags
        // intact — the consumer tells them apart by `kind`.
        let mut ring = InputEventRing::new();
        assert!(ring.push(key(30, 1)));
        assert!(ring.push(rel(0, -5)));
        assert!(ring.push(key(30, 0)));
        assert_eq!(ring.pop(), Some(key(30, 1)));
        assert_eq!(ring.pop(), Some(rel(0, -5)));
        assert_eq!(ring.pop(), Some(key(30, 0)));
        assert!(ring.is_empty());
    }

    #[test]
    fn full_drops_the_newest_event() {
        let mut ring = InputEventRing::new();
        for i in 0..INPUT_EVENT_CAPACITY {
            assert!(ring.push(key(i as u16, 1)));
        }
        assert!(ring.is_full());
        assert_eq!(ring.len(), INPUT_EVENT_CAPACITY);
        // The 129th event is dropped, and the ring still holds
        // exactly the first 128 — the earliest keystrokes are
        // the ones the shell needs.
        assert!(!ring.push(key(999, 1)));
        assert_eq!(ring.len(), INPUT_EVENT_CAPACITY);
        assert_eq!(ring.pop(), Some(key(0, 1)));
        assert_eq!(ring.pop(), Some(key(1, 1)));
        // The dropped event never appears at the tail either.
        let mut last = key(0, 1);
        while let Some(ev) = ring.pop() {
            last = ev;
        }
        assert_eq!(last, key(127, 1));
    }

    #[test]
    fn wraparound_keeps_order() {
        let mut ring = InputEventRing::new();
        // Fill halfway, drain a quarter, then fill to the top:
        // head has wrapped past the end of the buffer by then.
        for i in 0..64 {
            assert!(ring.push(key(i as u16, 1)));
        }
        for _ in 0..16 {
            assert!(ring.pop().is_some());
        }
        for i in 0..80 {
            assert!(ring.push(rel(i as u16, i as i32)));
        }
        assert_eq!(ring.len(), 64 + 80 - 16);
        // The remaining order: keys 16..64, then rels 0..80.
        for i in 16..64 {
            assert_eq!(ring.pop(), Some(key(i as u16, 1)));
        }
        for i in 0..80 {
            assert_eq!(ring.pop(), Some(rel(i as u16, i as i32)));
        }
        assert!(ring.is_empty());
    }

    #[test]
    fn kind_tags_and_names_agree() {
        assert_eq!(kind_tag(InputKind::Keyboard), INPUT_KIND_KEYBOARD);
        assert_eq!(kind_tag(InputKind::Mouse), INPUT_KIND_MOUSE);
        assert_eq!(kind_tag(InputKind::Unknown), INPUT_KIND_UNKNOWN);
        assert_eq!(kind_name(InputKind::Keyboard), "keyboard");
        assert_eq!(kind_name(InputKind::Mouse), "mouse");
        assert_eq!(kind_name(InputKind::Unknown), "unknown");
    }

    #[test]
    fn pop_routed_skips_non_matching_events_without_consuming_them() {
        // Desktop Phase 3: the conditional-consume pop — the
        // first match comes out, the events before it stay queued
        // in order, and the events after it shift up behind them.
        let mut ring = InputEventRing::new();
        let k3 = key(30, 1);
        let m = rel(0, -5);
        let k4 = key(31, 1);
        assert!(ring.push(k3));
        assert!(ring.push(m));
        assert!(ring.push(k4));
        // Take only mouse events: the keypresses stay.
        assert_eq!(ring.pop_routed(|ev| ev.kind == INPUT_KIND_MOUSE), Some(m));
        assert_eq!(ring.len(), 2);
        assert_eq!(ring.pop(), Some(k3));
        assert_eq!(ring.pop(), Some(k4));
        assert!(ring.is_empty());
        // No match at all: None, and nothing is consumed.
        assert!(ring.push(k3));
        assert!(ring.push(k4));
        assert_eq!(ring.pop_routed(|ev| ev.kind == INPUT_KIND_MOUSE), None);
        assert_eq!(ring.len(), 2);
        assert_eq!(ring.pop(), Some(k3));
    }

    #[test]
    fn pop_routed_keeps_fifo_order_among_matches() {
        // Two matching events with a non-match between them come
        // out in arrival order — the scan never reorders.
        let mut ring = InputEventRing::new();
        assert!(ring.push(key(30, 1)));
        assert!(ring.push(rel(0, 3)));
        assert!(ring.push(key(31, 1)));
        assert!(ring.push(rel(1, -2)));
        assert_eq!(
            ring.pop_routed(|ev| ev.kind == INPUT_KIND_KEYBOARD),
            Some(key(30, 1))
        );
        assert_eq!(
            ring.pop_routed(|ev| ev.kind == INPUT_KIND_KEYBOARD),
            Some(key(31, 1))
        );
        // The mouse events are still there, in order.
        assert_eq!(ring.pop(), Some(rel(0, 3)));
        assert_eq!(ring.pop(), Some(rel(1, -2)));
        assert!(ring.is_empty());
    }

    #[test]
    fn pop_routed_at_the_tail_and_on_a_full_ring() {
        // Taking the last event leaves the rest untouched; taking
        // from a full ring frees exactly one slot (head follows
        // the new length, so the next push lands correctly).
        let mut ring = InputEventRing::new();
        assert!(ring.push(key(30, 1)));
        assert!(ring.push(rel(0, 1)));
        assert_eq!(ring.pop_routed(|ev| ev.kind == INPUT_KIND_MOUSE), Some(rel(0, 1)));
        assert_eq!(ring.len(), 1);
        assert_eq!(ring.pop(), Some(key(30, 1)));
        for i in 0..INPUT_EVENT_CAPACITY {
            assert!(ring.push(key(i as u16, 1)));
        }
        assert!(ring.is_full());
        assert_eq!(
            ring.pop_routed(|ev| ev.code == 42),
            Some(key(42, 1))
        );
        assert_eq!(ring.len(), INPUT_EVENT_CAPACITY - 1);
        assert!(ring.push(key(200, 1)), "one slot freed");
        assert!(ring.is_full());
        assert_eq!(ring.pop(), Some(key(0, 1)));
    }

    #[test]
    fn keyboard_goes_only_to_the_focused_pid_once_focus_is_set() {
        let k = key(30, 1);
        // No focus: any poller gets keyboard events (legacy).
        assert!(is_deliverable(&k, 3, None, 0));
        assert!(is_deliverable(&k, 5, None, 0));
        // Focus on pid 5: only pid 5 gets them.
        assert!(!is_deliverable(&k, 3, Some(5), 0));
        assert!(is_deliverable(&k, 5, Some(5), 0));
        // Focus on pid 5 with a compositor alive: still only pid 5.
        assert!(!is_deliverable(&k, 3, Some(5), 6));
        assert!(is_deliverable(&k, 5, Some(5), 6));
    }

    #[test]
    fn keyboard_never_goes_to_the_compositor() {
        // Desktop Phase 3: the compositor must stop consuming
        // keyboard events entirely — even with no focus set, even
        // if it were somehow the focused pid, a keystroke never
        // lands in the compositor (it has no text input, and the
        // Phase 2 drop ate the shell's keystrokes).
        let k = key(30, 1);
        assert!(!is_deliverable(&k, 6, None, 6));
        assert!(!is_deliverable(&k, 6, Some(6), 6));
        assert!(!is_deliverable(&k, 6, Some(5), 6));
        // ...while a non-compositor poller still gets them.
        assert!(is_deliverable(&k, 5, Some(5), 6));
    }

    #[test]
    fn mouse_goes_only_to_the_compositor_once_takeover_exists() {
        let m = rel(0, -5);
        // No takeover: any poller gets mouse events (legacy).
        assert!(is_deliverable(&m, 3, None, 0));
        assert!(is_deliverable(&m, 6, None, 0));
        // Takeover by pid 6: only pid 6 gets them — focus does
        // not matter for mouse (the focused terminal never sees
        // the pointer).
        assert!(!is_deliverable(&m, 3, Some(3), 6));
        assert!(!is_deliverable(&m, 5, Some(5), 6));
        assert!(is_deliverable(&m, 6, Some(5), 6));
        assert!(is_deliverable(&m, 6, None, 6));
    }

    #[test]
    fn unknown_kind_events_route_like_pointer_events() {
        // A tablet (Unknown) is a pointer: its events follow the
        // mouse rule, not the keyboard rule — with a compositor
        // alive they go to it, without one they go to any poller.
        let u = InputEvent::new(INPUT_KIND_UNKNOWN, 3, 0, 100);
        assert!(is_deliverable(&u, 3, Some(3), 0));
        assert!(!is_deliverable(&u, 3, Some(3), 6));
        assert!(is_deliverable(&u, 6, Some(3), 6));
        // An impossible kind tag (the driver never produces one)
        // is legacy: any poller.
        let weird = InputEvent::new(99, 1, 30, 1);
        assert!(is_deliverable(&weird, 3, Some(5), 6));
    }

    #[test]
    fn find_input_slots_collects_every_input_slot() {
        // Slots: 0 = blk (2), 1 = gpu (16), 2 = net (1),
        // 3 = keyboard (18), 4 = empty, 5 = mouse (18).
        let slots = [
            (0x1000_1000usize, 1u32),
            (0x1000_2000, 2),
            (0x1000_3000, 3),
            (0x1000_4000, 4),
            (0x1000_5000, 5),
            (0x1000_6000, 6),
        ];
        let table = [2u32, 16, 1, 18, 0, 18];
        let probe = |base: usize| {
            let i = (base - 0x1000_1000) / 0x1000;
            let id = table[i];
            if id == 0 {
                None
            } else {
                Some(id)
            }
        };
        assert_eq!(
            find_input_slots(&slots, probe),
            vec![(3, 0x1000_4000, 4), (5, 0x1000_6000, 6)]
        );
        // No input device at all: empty, not a panic.
        assert_eq!(find_input_slots(&slots[..3], probe), Vec::new());
        assert_eq!(find_input_slots(&[], probe), Vec::new());
    }
}
