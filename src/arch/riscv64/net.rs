//! The riscv64 network stack (Phase 7 of the RISC-V port):
//! VirtIO-net over virtio-mmio on QEMU `virt`, ARP + ICMP echo
//! over `rustos-net`, and the `ping` syscall (1004).
//!
//! The address plan is QEMU user (slirp) networking's defaults,
//! stated on the boot line, not discovered: our IP 10.0.2.15,
//! gateway 10.0.2.2, /24. No DHCP in this phase — the DHCP
//! client in `rustos-netapps` needs a UDP transport plus a
//! boot-time exchange, a later slice. Under the default user
//! networking only the gateway answers ICMP (QEMU's own docs:
//! ICMP in general does not work with user networking, but ping
//! to the local router 10.0.2.2 does), so the self-test pings
//! the gateway, and the `ping` builtin documents the same limit.
//!
//! RX is polling-only, like the disk and GPU drivers: frames
//! are only drained while a ping is in flight (the ARP wait,
//! the ICMP wait). There is no background RX pump — an ARP
//! request for us, or an ICMP echo request to us, is answered
//! only when a poll happens to be running (the handler answers
//! both, opportunistically, because the code is five lines and
//! correct). A later slice wires the PLIC IRQ into a pump.
//!
//! The ping handler runs with interrupts off (a trap clears
//! sstatus.SIE), so timeouts are measured on the raw `time`
//! CSR via the `NetClock` trait — the 100 Hz tick counter does
//! not advance while the handler polls. The whole exchange is
//! bounded (ARP 500 ms, ICMP 2 s): the worst case stalls the
//! machine ~2.5 s, and the normal case (slirp answers in
//! microseconds) returns in under a millisecond.
//!
//! The stack is generic over its frame transport (`FrameIo`)
//! and its clock (`NetClock`), so the host tests drive it over
//! a mock that plays the slirp gateway — see the test module.
//! The riscv64-only half (the live device, `init_net`, the
//! syscall-facing `ping`, the boot self-test) is gated on the
//! target, the same way `disk.rs` gates `mount_disk`.

use alloc::vec::Vec;
use rustos_net::arp::{ArpCache, ArpPacket};
use rustos_net::ethernet::{EtherType, EthernetFrame, MacAddr};
use rustos_net::icmp::IcmpPacket;
use rustos_net::ipv4::{Ipv4Addr, Ipv4Header, Ipv4Packet, Protocol};
use rustos_storage::ahci::Mmio;
use rustos_storage::{VirtioError, VirtioNetDevice, VIRTIO_DEV_NET};
#[cfg(target_arch = "riscv64")]
use rustos_storage::VirtioMmio;

use crate::syscall::{ERR_HOSTUNREACH, ERR_IO, ERR_NOSYS, ERR_TIMEDOUT};

/// Our guest IP on the QEMU user network (slirp default).
pub const OUR_IP: Ipv4Addr = Ipv4Addr([10, 0, 2, 15]);
/// The slirp gateway — the only address that answers ICMP
/// under the default user networking.
pub const GATEWAY_IP: Ipv4Addr = Ipv4Addr([10, 0, 2, 2]);

/// How long `resolve` waits for an ARP reply before giving up.
pub const ARP_TIMEOUT_MS: u64 = 500;
/// How long `ping` waits for an ICMP echo reply.
pub const ICMP_TIMEOUT_MS: u64 = 2000;

/// The ICMP identifier every ping sends ("RS" — RustOS).
pub const PING_ID: u16 = 0x5253;
/// The payload every ping carries.
pub const PING_PAYLOAD: &[u8] = b"rustos";

/// Why a ping failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PingError {
    /// No network device was initialised.
    NoDevice,
    /// A frame could not be transmitted.
    TxFailed,
    /// The ARP request was never answered.
    ArpTimeout,
    /// The ICMP echo request was never answered.
    IcmpTimeout,
}

impl PingError {
    /// The errno the syscall returns for this failure.
    pub fn errno(self) -> i64 {
        match self {
            PingError::NoDevice => ERR_NOSYS,
            PingError::TxFailed => ERR_IO,
            PingError::ArpTimeout => ERR_HOSTUNREACH,
            PingError::IcmpTimeout => ERR_TIMEDOUT,
        }
    }
}

/// A monotonic clock in raw `time` units (see `timer.rs`):
/// the ping waits measure their deadlines on it, so the waits
/// work with interrupts off (the 100 Hz tick counter does not
/// advance while the handler polls). The real clock is
/// `RiscvTimer`; the host tests use a mock.
pub trait NetClock {
    fn now_ticks(&self) -> u64;
    fn ticks_per_second(&self) -> u64;
}

/// Raw frames in and out — the seam between the stack and the
/// device, so the host tests drive the stack over a mock.
pub trait FrameIo {
    fn send_frame(&mut self, frame: &[u8]) -> Result<(), VirtioError>;
    fn poll_rx(&mut self) -> Option<Vec<u8>>;
    fn mac(&self) -> [u8; 6];
}

impl<M: Mmio> FrameIo for VirtioNetDevice<M> {
    fn send_frame(&mut self, frame: &[u8]) -> Result<(), VirtioError> {
        self.send_frame(frame)
    }

    fn poll_rx(&mut self) -> Option<Vec<u8>> {
        self.poll_rx()
    }

    fn mac(&self) -> [u8; 6] {
        self.mac()
    }
}

/// The ARP + ICMP stack over a [`FrameIo`] transport and a
/// [`NetClock`]. One stack, one device, one ping at a time —
/// the kernel is single-hart in this phase and the ping
/// handler runs with interrupts off, so no interleaving is
/// possible.
pub struct NetStack<I: FrameIo, C: NetClock> {
    io: I,
    clock: C,
    arp: ArpCache,
    seq: u16,
}

impl<I: FrameIo, C: NetClock> NetStack<I, C> {
    pub fn new(io: I, clock: C) -> Self {
        Self {
            io,
            clock,
            arp: ArpCache::new(),
            seq: 0,
        }
    }

    /// The device's MAC address (from the virtio-net config).
    pub fn mac(&self) -> [u8; 6] {
        self.io.mac()
    }

    /// Ping `target`: resolve it by ARP, send one ICMP echo
    /// request, and wait for the reply. Returns the round-trip
    /// time in milliseconds, or a [`PingError`]. Bounded:
    /// ARP 500 ms + ICMP 2 s worst case.
    pub fn ping(&mut self, target: Ipv4Addr) -> Result<u64, PingError> {
        let dst_mac = self.resolve(target)?;
        let (id, seq) = (PING_ID, self.seq);
        self.seq = self.seq.wrapping_add(1);
        let sent_at = self.clock.now_ticks();
        self.send_echo_request(dst_mac, target, id, seq)?;
        let deadline = sent_at + ms_to_ticks(ICMP_TIMEOUT_MS, self.clock.ticks_per_second());
        loop {
            if let Some((rid, rseq)) = self.poll_rx_once() {
                if rid == id && rseq == seq {
                    let rtt = self.clock.now_ticks().saturating_sub(sent_at);
                    return Ok(rtt * 1000 / self.clock.ticks_per_second());
                }
            }
            if self.clock.now_ticks() >= deadline {
                return Err(PingError::IcmpTimeout);
            }
        }
    }

    /// Resolve `target` to a MAC address, answering ARP
    /// requests for us along the way (the poll dispatches
    /// them). A cache hit returns immediately; otherwise one
    /// ARP request goes out and the wait is bounded.
    fn resolve(&mut self, target: Ipv4Addr) -> Result<MacAddr, PingError> {
        if let Some(mac) = self.arp.lookup(target) {
            return Ok(mac);
        }
        let arp = ArpPacket::request(MacAddr(self.io.mac()), OUR_IP, target);
        let frame = EthernetFrame::new(
            MacAddr::BROADCAST,
            MacAddr(self.io.mac()),
            EtherType::ARP,
            arp.to_bytes().to_vec(),
        );
        self.io
            .send_frame(&frame.to_bytes_padded())
            .map_err(|_| PingError::TxFailed)?;
        let deadline =
            self.clock.now_ticks() + ms_to_ticks(ARP_TIMEOUT_MS, self.clock.ticks_per_second());
        loop {
            let _ = self.poll_rx_once();
            if let Some(mac) = self.arp.lookup(target) {
                return Ok(mac);
            }
            if self.clock.now_ticks() >= deadline {
                return Err(PingError::ArpTimeout);
            }
        }
    }

    /// Send one ICMP echo request to `target` via `dst_mac`.
    fn send_echo_request(
        &mut self,
        dst_mac: MacAddr,
        target: Ipv4Addr,
        id: u16,
        seq: u16,
    ) -> Result<(), PingError> {
        let icmp = IcmpPacket::echo_request(id, seq, PING_PAYLOAD.to_vec());
        let icmp_bytes = icmp.to_bytes();
        let header = Ipv4Header::new(OUR_IP, target, Protocol::ICMP, icmp_bytes.len());
        let packet = Ipv4Packet::new(header, icmp_bytes);
        let frame = EthernetFrame::new(dst_mac, MacAddr(self.io.mac()), EtherType::IPV4, packet.to_bytes());
        self.io
            .send_frame(&frame.to_bytes_padded())
            .map_err(|_| PingError::TxFailed)
    }

    /// Drain one completed RX frame and dispatch it: ARP
    /// packets learn the sender (and are answered when they
    /// ask for us), IPv4/ICMP echo replies are returned as
    /// (identifier, sequence), echo requests to us are
    /// answered. Anything else is dropped. Returns the echo
    /// reply's (identifier, sequence) when the frame was one.
    fn poll_rx_once(&mut self) -> Option<(u16, u16)> {
        let bytes = self.io.poll_rx()?;
        let frame = EthernetFrame::parse(&bytes).ok()?;
        match frame.ethertype {
            EtherType::ARP => {
                let pkt = ArpPacket::parse(&frame.payload).ok()?;
                if let Some(reply) = self.arp.handle_packet(&pkt, MacAddr(self.io.mac()), OUR_IP) {
                    let frame = EthernetFrame::new(
                        pkt.sender_mac,
                        MacAddr(self.io.mac()),
                        EtherType::ARP,
                        reply.to_bytes().to_vec(),
                    );
                    let _ = self.io.send_frame(&frame.to_bytes_padded());
                }
                None
            }
            EtherType::IPV4 => {
                let packet = Ipv4Packet::parse(&frame.payload).ok()?;
                if packet.protocol() != Protocol::ICMP || packet.header.dst != OUR_IP {
                    return None;
                }
                let icmp = IcmpPacket::parse(&packet.payload).ok()?;
                if icmp.is_echo_reply() {
                    Some((icmp.identifier, icmp.sequence))
                } else if icmp.is_echo_request() {
                    let reply = icmp.make_echo_reply()?;
                    let header =
                        Ipv4Header::new(OUR_IP, packet.header.src, Protocol::ICMP, reply.to_bytes().len());
                    let packet = Ipv4Packet::new(header, reply.to_bytes());
                    let frame = EthernetFrame::new(
                        frame.src,
                        MacAddr(self.io.mac()),
                        EtherType::IPV4,
                        packet.to_bytes(),
                    );
                    let _ = self.io.send_frame(&frame.to_bytes_padded());
                    None
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

/// Milliseconds to raw `time` ticks at `hz` ticks per second.
fn ms_to_ticks(ms: u64, hz: u64) -> u64 {
    ms.saturating_mul(hz) / 1000
}

/// Find the net device among the DTB's virtio-mmio slots: the
/// first slot whose `probe` answers with device ID 1. `probe`
/// maps a slot base to its device ID (`None` when the slot
/// holds no virtio device at all, or a device that is not a
/// net device — the caller reads the ID; the probe itself is
/// read-only, so probing a blk/gpu slot is harmless). Returns
/// the slot index, base, and PLIC IRQ. Pure — host-tested (see
/// the test module). The same shape as `gpu::find_gpu_slot`.
pub fn find_net_slot<F>(slots: &[(usize, u32)], mut probe: F) -> Option<(usize, usize, u32)>
where
    F: FnMut(usize) -> Option<u32>,
{
    for (i, &(base, irq)) in slots.iter().enumerate() {
        if probe(base) == Some(VIRTIO_DEV_NET) {
            return Some((i, base, irq));
        }
    }
    None
}

// ----------------------------------------------------------------
// The riscv64-only half: the live device, `init_net`, the
// syscall-facing `ping`, the boot self-test.
// ----------------------------------------------------------------

#[cfg(target_arch = "riscv64")]
use rustos_hal::Timer;
#[cfg(target_arch = "riscv64")]
use spin::Mutex;

/// Raw MMIO over a virtio-mmio slot (the same shape as the
/// disk driver's `PhysMmio` and the GPU driver's `GpuMmio`:
/// each driver module owns its `Mmio` impl; the identity map
/// covers the virtio-mmio slots, so the raw pointer is sound
/// for the same reason as the disk driver's — the slot is a
/// device register block, never RAM, and only this driver
/// touches it).
#[cfg(target_arch = "riscv64")]
struct NetMmio {
    base: *mut u8,
}

#[cfg(target_arch = "riscv64")]
impl NetMmio {
    /// # Safety
    ///
    /// The caller must have the page at `base` mapped as MMIO
    /// (the identity map covers it — see the module docs).
    unsafe fn new(base: usize) -> Self {
        Self { base: base as *mut u8 }
    }
}

#[cfg(target_arch = "riscv64")]
impl Mmio for NetMmio {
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

#[cfg(target_arch = "riscv64")]
unsafe impl Send for NetMmio {}

#[cfg(target_arch = "riscv64")]
impl NetClock for super::timer::RiscvTimer {
    fn now_ticks(&self) -> u64 {
        <super::timer::RiscvTimer as Timer>::now_ticks()
    }

    fn ticks_per_second(&self) -> u64 {
        <super::timer::RiscvTimer as Timer>::ticks_per_second()
    }
}

/// The live network stack, once [`init_net`] has run.
#[cfg(target_arch = "riscv64")]
static NET: Mutex<Option<NetStack<VirtioNetDevice<NetMmio>, super::timer::RiscvTimer>>> =
    Mutex::new(None);

/// What `init_net` found.
#[cfg(target_arch = "riscv64")]
pub struct NetInfo {
    /// The DTB slot index of the net device.
    pub slot: usize,
    /// The PLIC IRQ of the net device (unused: polling-only).
    pub irq: u32,
    /// The MAC address from the device config.
    pub mac: [u8; 6],
}

/// Why `init_net` failed.
#[cfg(target_arch = "riscv64")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetInitError {
    /// No virtio-net slot in the DTB.
    NoNet,
    /// The device refused to come up (see the inner error).
    Device(VirtioError),
}

/// Bring up the virtio-net on the first net slot in `slots`
/// and install the stack. Returns the slot, IRQ, and MAC on
/// success. No-op on the host (riscv64-only).
#[cfg(target_arch = "riscv64")]
pub fn init_net(slots: &[(usize, u32)]) -> Result<NetInfo, NetInitError> {
    let (slot, base, irq) = find_net_slot(slots, |base| {
        // SAFETY: the identity map covers the virtio slots as
        // device megapages (see the module docs); `base` came
        // from the DTB's `virtio,mmio` node, so it is a real slot.
        let mut t = VirtioMmio::new(unsafe { NetMmio::new(base) });
        t.probe(VIRTIO_DEV_NET).ok()
    })
    .ok_or(NetInitError::NoNet)?;
    // SAFETY: as above.
    let device = VirtioNetDevice::new(unsafe { NetMmio::new(base) }).map_err(NetInitError::Device)?;
    let info = NetInfo {
        slot,
        irq,
        mac: device.mac(),
    };
    let stack = NetStack::new(device, super::timer::RiscvTimer);
    *NET.lock() = Some(stack);
    Ok(info)
}

/// Ping `target` (four octets packed big-endian, the way the
/// `ping` syscall passes it) through the live stack: the RTT
/// in milliseconds, or a negative errno (`-ENOSYS` with no
/// device, `-EHOSTUNREACH` on an ARP timeout, `-ETIMEDOUT`
/// on an ICMP timeout, `-EIO` on a transmit failure).
#[cfg(target_arch = "riscv64")]
pub fn ping(target: u32) -> i64 {
    let ip = Ipv4Addr(target.to_be_bytes());
    let mut net = NET.lock();
    match net.as_mut() {
        None => ERR_NOSYS,
        Some(stack) => match stack.ping(ip) {
            Ok(rtt) => rtt as i64,
            Err(e) => e.errno(),
        },
    }
}

/// The boot self-test (Phase 7): ping the gateway and print
/// the result on the serial log, in the same shape as
/// `fs_self_test`. Runs as pid 0 with interrupts off, before
/// init is loaded.
#[cfg(all(not(test), target_arch = "riscv64"))]
pub fn net_self_test() {
    match ping(u32::from_be_bytes(GATEWAY_IP.0)) {
        r if r >= 0 => {
            crate::riscv_println!("net self-test: ping 10.0.2.2 -> reply in {} ms", r)
        }
        ERR_NOSYS => crate::riscv_println!("net self-test: no virtio-net device"),
        ERR_HOSTUNREACH => {
            crate::riscv_println!("net self-test: ping 10.0.2.2 -> no ARP reply (host unreachable)")
        }
        ERR_TIMEDOUT => {
            crate::riscv_println!("net self-test: ping 10.0.2.2 -> no ICMP reply (timed out)")
        }
        ERR_IO => crate::riscv_println!("net self-test: ping 10.0.2.2 -> I/O error"),
        e => crate::riscv_println!("net self-test: ping 10.0.2.2 -> error {}", e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::collections::VecDeque;
    use alloc::rc::Rc;
    use core::cell::Cell;

    /// The mock slirp gateway's MAC (the one the boot line
    /// passes with `mac=52:54:00:12:34:56`).
    const GATEWAY_MAC: [u8; 6] = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
    /// Our mock device's MAC.
    const OUR_MAC: [u8; 6] = [0x52, 0x54, 0x00, 0x12, 0x34, 0x99];

    /// A clock the mock peer advances: 1 tick = 1 ms, so the
    /// stack's timeouts fire after a bounded number of polls.
    #[derive(Clone)]
    struct MockClock(Rc<Cell<u64>>);

    impl MockClock {
        fn new() -> Self {
            Self(Rc::new(Cell::new(0)))
        }

        fn advance(&self, ms: u64) {
            self.0.set(self.0.get() + ms);
        }
    }

    impl NetClock for MockClock {
        fn now_ticks(&self) -> u64 {
            self.0.get()
        }

        fn ticks_per_second(&self) -> u64 {
            1000
        }
    }

    /// What the mock peer at the other end of the wire does.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum PeerMode {
        /// Answers nothing (a dead gateway).
        Silent,
        /// Answers ARP for the gateway only (ICMP never replies).
        ArpOnly,
        /// Answers ARP for the gateway and ICMP echo to it —
        /// the slirp gateway under the default user networking.
        Gateway,
    }

    /// A mock frame transport: records every TX frame, queues
    /// the peer's replies for RX, and advances the shared
    /// clock on every operation (so the stack's timeout loops
    /// terminate: a poll costs 10 ms, a send 1 ms).
    struct MockFrameIo {
        clock: MockClock,
        tx: Vec<Vec<u8>>,
        rx: VecDeque<Vec<u8>>,
        peer: PeerMode,
    }

    impl MockFrameIo {
        fn new(clock: MockClock, peer: PeerMode) -> Self {
            Self {
                clock,
                tx: Vec::new(),
                rx: VecDeque::new(),
                peer,
            }
        }

        /// The peer's answer to one TX frame, queued for RX.
        fn peer_respond(&mut self, frame: &[u8]) {
            let Ok(frame) = EthernetFrame::parse(frame) else {
                return;
            };
            match frame.ethertype {
                EtherType::ARP => {
                    if self.peer == PeerMode::Silent {
                        return;
                    }
                    let Ok(pkt) = ArpPacket::parse(&frame.payload) else {
                        return;
                    };
                    if pkt.target_ip != GATEWAY_IP {
                        return;
                    }
                    let reply =
                        ArpPacket::reply(MacAddr(GATEWAY_MAC), GATEWAY_IP, pkt.sender_mac, pkt.sender_ip);
                    let frame = EthernetFrame::new(
                        pkt.sender_mac,
                        MacAddr(GATEWAY_MAC),
                        EtherType::ARP,
                        reply.to_bytes().to_vec(),
                    );
                    self.rx.push_back(frame.to_bytes_padded());
                }
                EtherType::IPV4 => {
                    if self.peer != PeerMode::Gateway {
                        return;
                    }
                    let Ok(packet) = Ipv4Packet::parse(&frame.payload) else {
                        return;
                    };
                    if packet.protocol() != Protocol::ICMP || packet.header.dst != GATEWAY_IP {
                        return;
                    }
                    let Ok(icmp) = IcmpPacket::parse(&packet.payload) else {
                        return;
                    };
                    let Some(reply) = icmp.make_echo_reply() else {
                        return;
                    };
                    let header = Ipv4Header::new(
                        GATEWAY_IP,
                        packet.header.src,
                        Protocol::ICMP,
                        reply.to_bytes().len(),
                    );
                    let packet = Ipv4Packet::new(header, reply.to_bytes());
                    let frame = EthernetFrame::new(
                        frame.src,
                        MacAddr(GATEWAY_MAC),
                        EtherType::IPV4,
                        packet.to_bytes(),
                    );
                    self.rx.push_back(frame.to_bytes_padded());
                }
                _ => {}
            }
        }

        /// How many TX frames were ARP requests.
        fn arp_requests(&self) -> usize {
            self.tx
                .iter()
                .filter(|f| {
                    EthernetFrame::parse(f).map_or(false, |frame| {
                        frame.ethertype == EtherType::ARP
                            && ArpPacket::parse(&frame.payload)
                                .map_or(false, |p| p.is_request())
                    })
                })
                .count()
        }
    }

    impl FrameIo for MockFrameIo {
        fn send_frame(&mut self, frame: &[u8]) -> Result<(), VirtioError> {
            self.clock.advance(1);
            self.tx.push(frame.to_vec());
            self.peer_respond(frame);
            Ok(())
        }

        fn poll_rx(&mut self) -> Option<Vec<u8>> {
            self.clock.advance(10);
            self.rx.pop_front()
        }

        fn mac(&self) -> [u8; 6] {
            OUR_MAC
        }
    }

    fn stack(peer: PeerMode) -> (NetStack<MockFrameIo, MockClock>, MockClock) {
        let clock = MockClock::new();
        let io = MockFrameIo::new(clock.clone(), peer);
        (NetStack::new(io, clock.clone()), clock)
    }

    #[test]
    fn ping_succeeds_against_the_gateway_mock() {
        let (mut stack, _clock) = stack(PeerMode::Gateway);
        let rtt = stack.ping(GATEWAY_IP).unwrap();
        assert!(rtt < 1000, "rtt {} ms", rtt);
        assert_eq!(stack.io.arp_requests(), 1);
    }

    #[test]
    fn ping_fails_arp_timeout_when_the_peer_is_silent() {
        let (mut stack, _clock) = stack(PeerMode::Silent);
        assert_eq!(stack.ping(GATEWAY_IP), Err(PingError::ArpTimeout));
    }

    #[test]
    fn ping_fails_icmp_timeout_when_arp_only() {
        let (mut stack, _clock) = stack(PeerMode::ArpOnly);
        assert_eq!(stack.ping(GATEWAY_IP), Err(PingError::IcmpTimeout));
    }

    #[test]
    fn second_ping_reuses_the_arp_cache() {
        let (mut stack, _clock) = stack(PeerMode::Gateway);
        stack.ping(GATEWAY_IP).unwrap();
        stack.ping(GATEWAY_IP).unwrap();
        assert_eq!(stack.io.arp_requests(), 1);
    }

    #[test]
    fn answers_arp_requests_for_our_ip() {
        let (mut stack, _clock) = stack(PeerMode::Silent);
        let stranger = MacAddr([0x02, 0x00, 0x00, 0x00, 0x00, 0x01]);
        let stranger_ip = Ipv4Addr([10, 0, 2, 100]);
        let req = ArpPacket::request(stranger, stranger_ip, OUR_IP);
        let frame = EthernetFrame::new(
            MacAddr::BROADCAST,
            stranger,
            EtherType::ARP,
            req.to_bytes().to_vec(),
        );
        stack.io.rx.push_back(frame.to_bytes_padded());
        assert_eq!(stack.poll_rx_once(), None);
        // One TX frame: an ARP reply to the stranger.
        assert_eq!(stack.io.tx.len(), 1);
        let frame = EthernetFrame::parse(&stack.io.tx[0]).unwrap();
        assert_eq!(frame.ethertype, EtherType::ARP);
        assert_eq!(frame.dst, stranger);
        let reply = ArpPacket::parse(&frame.payload).unwrap();
        assert!(reply.is_reply());
        assert_eq!(reply.sender_mac, MacAddr(OUR_MAC));
        assert_eq!(reply.sender_ip, OUR_IP);
    }

    #[test]
    fn answers_icmp_echo_requests() {
        let (mut stack, _clock) = stack(PeerMode::Silent);
        let stranger = MacAddr([0x02, 0x00, 0x00, 0x00, 0x00, 0x01]);
        let stranger_ip = Ipv4Addr([10, 0, 2, 100]);
        let icmp = IcmpPacket::echo_request(0x1234, 7, b"hello".to_vec());
        let header = Ipv4Header::new(stranger_ip, OUR_IP, Protocol::ICMP, icmp.to_bytes().len());
        let packet = Ipv4Packet::new(header, icmp.to_bytes());
        let frame = EthernetFrame::new(
            MacAddr(OUR_MAC),
            stranger,
            EtherType::IPV4,
            packet.to_bytes(),
        );
        stack.io.rx.push_back(frame.to_bytes_padded());
        assert_eq!(stack.poll_rx_once(), None);
        assert_eq!(stack.io.tx.len(), 1);
        let frame = EthernetFrame::parse(&stack.io.tx[0]).unwrap();
        assert_eq!(frame.ethertype, EtherType::IPV4);
        assert_eq!(frame.dst, stranger);
        let packet = Ipv4Packet::parse(&frame.payload).unwrap();
        assert_eq!(packet.header.src, OUR_IP);
        assert_eq!(packet.header.dst, stranger_ip);
        let reply = IcmpPacket::parse(&packet.payload).unwrap();
        assert!(reply.is_echo_reply());
        assert_eq!(reply.identifier, 0x1234);
        assert_eq!(reply.sequence, 7);
        assert_eq!(reply.payload, b"hello");
    }

    #[test]
    fn ping_error_maps_to_the_documented_errno() {
        assert_eq!(PingError::NoDevice.errno(), ERR_NOSYS);
        assert_eq!(PingError::TxFailed.errno(), ERR_IO);
        assert_eq!(PingError::ArpTimeout.errno(), ERR_HOSTUNREACH);
        assert_eq!(PingError::IcmpTimeout.errno(), ERR_TIMEDOUT);
    }

    #[test]
    fn find_net_slot_picks_the_net_device() {
        // Slots: 0 = blk (2), 1 = gpu (16), 2 = net (1), 3 = empty.
        let slots = [
            (0x1000_1000usize, 1u32),
            (0x1000_2000, 2),
            (0x1000_3000, 3),
            (0x1000_4000, 4),
        ];
        let table = [2u32, 16, 1, 0];
        let probe = |base: usize| {
            let i = (base - 0x1000_1000) / 0x1000;
            let id = table[i];
            if id == 0 {
                None
            } else {
                Some(id)
            }
        };
        assert_eq!(find_net_slot(&slots, probe), Some((2, 0x1000_3000, 3)));
        assert_eq!(find_net_slot(&slots[..2], probe), None);
        assert_eq!(find_net_slot(&[], probe), None);
    }
}
