//! The riscv64 kernel entry, Rust side (Phases 1–2 of the RISC-V
//! port).
//!
//! The assembly half (`_start`: save `a0`/`a1`, set up the stack,
//! clear BSS, call into Rust) lives in the *binary* crate
//! (`src/riscv_entry.rs`), not here: `_start` must be in an object
//! the linker definitely pulls in, and an object in the binary
//! crate is that object — a `global_asm!` in the library risks
//! being left in an unreferenced codegen unit. This module is what
//! `_start` calls: save the hart id, parse the DTB, print the boot
//! lines, bring up traps / timer / PLIC / tasks / the MMU, enable
//! interrupts, and become the idle loop.
//!
//! What Phase 1 proved, in order: the OpenSBI entry contract
//! (`a0` = hart id, `a1` = DTB pointer), the linker script (kernel
//! at `0x80200000`), the SBI DBCN console, and the DTB parse.
//! Phase 2 adds: the trap entry + handler, the Sstc/SBI-TIME
//! timer, the PLIC driver, the heap, the Sv39 identity map, and
//! the idle + two-worker scheduler — the first timer tick preempts
//! the idle loop to a worker. Phase 3 adds: the first userspace
//! program — hello, loaded after the MMU, entered in U-mode
//! through the `sret` frame, making `ecall` syscalls through the
//! shared dispatcher. Phase 4 adds: init loaded at boot instead
//! (like x86's Batch 13), which spawns sh + hello itself — and
//! the UART input ring, so the shell reads real keystrokes.
//! Phase 5 adds: the disk — VirtIO-blk over virtio-mmio (the
//! DTB's first slot), mounting the RUSTFS partition as the
//! writable root fs (Batch 15 parity), plus the fs self-test
//! through the real dispatcher before init loads. Phase 6 adds:
//! the display — VirtIO-gpu over virtio-mmio (2D mode), found by
//! probing the DTB's virtio slots, with the framebuffer console
//! mirroring every print after it comes up. Phase 7 adds: the
//! network — VirtIO-net over virtio-mmio, found by probing the
//! DTB's virtio slots, ARP + ICMP echo over `rustos-net`, and
//! the `ping` syscall, with a gateway ping as the boot self-test.
//! Phase 8 adds: SMP — after init loads and before interrupts go
//! on, the boot hart starts every secondary hart the DTB lists
//! (SBI HSM `hart_start`, same `_start`, per-hart stack/trap
//! frame/timer/scheduler); a failed start is a boot line, never a
//! halt.
//!
//! Bring-up order (each step's boot lines localize a failure):
//! interrupts off → `SUM` set → hello lines → heap → `stvec` →
//! PLIC → timer (arm first) → tasks → MMU LAST (bracketed lines)
//! → mount disk → fs self-test → GPU display → net → input
//! (virtio-input keyboard/mouse, Desktop Phase 1) → load init
//! (interrupts off) → start secondaries (SMP) → interrupts on → idle loop.
//! The MMU is last because a bad mapping looks like a trap or
//! timer failure if it lands earlier; hello loads after it because
//! the loader maps user pages through the live table. The disk
//! mounts after the MMU (the driver touches device MMIO through
//! the identity map) and after tasks (the fs self-test runs as
//! pid 0, which needs its fd table), before init loads (the
//! shell's `ls` / `cat` / `write` need the fs).

use rustos_hal::Cpu;

use super::heap::init_heap;
use super::mmu::{enable, init_identity_map};
use super::tasks::init_tasks;
use super::timer::init_timer;
use super::trap::{enable_interrupts, init_plic, install_trap_entry, set_boot_sscratch};
use super::{boot_hand_from_dtb, dtb_info, RiscvCpu, PLIC_BASE};
use crate::riscv_println;

/// The Rust entry point, called by `_start` with the OpenSBI
/// handoff still in `a0`/`a1` (already moved there by the assembly:
/// `a0` = hart id, `a1` = DTB pointer). Never returns.
/// Load one userspace program and register it as a U-mode task,
/// printing the loaded/created lines or a loud warning when the
/// program was not built before the kernel. Returns the new task's
/// pid, or `None` when nothing loaded.
fn load_userspace_program(
    name: &'static str,
    elf: &[u8],
    layout: &super::layout::UserLayout,
) -> Option<u64> {
    match super::userspace::load_user_program(elf, layout) {
        Ok(loaded) => {
            riscv_println!(
                "userspace: {} loaded: entry={:#x} user_rsp={:#x} segments={} heap={:#x}+{:#x} satp root {:#x}",
                name,
                loaded.entry,
                loaded.user_rsp,
                loaded.segments,
                loaded.heap_base,
                loaded.heap_size,
                loaded.satp_root
            );
            let pid = super::interrupts::add_user_task(name, 5, &loaded);
            Some(pid.0)
        }
        Err(e) => {
            riscv_println!(
                "userspace: WARNING — no {} program loaded ({:?}); booting without it (build rustos-{}, then rebuild the kernel)",
                name, e, name
            );
            None
        }
    }
}

#[no_mangle]
pub extern "C" fn riscv_kernel_main(hart_id: usize, dtb_ptr: usize) -> ! {
    // Interrupts off first: nothing below may be preempted until
    // traps / timer / tasks are all wired (the timer IRQ takes the
    // same SCHEDULER lock `init_tasks` holds).
    RiscvCpu::disable_interrupts();

    // `sstatus.SUM` first, too (Phase 3): the userspace loader
    // copies ELF bytes into U-bit pages from S-mode, which faults
    // without `SUM` — and the user entry `sstatus` carries it, so
    // the bit stays set from here on. See `userspace::enable_sum`.
    crate::userspace::enable_sum();

    // The hart id first: `mhartid` is M-mode-only, so `a0` is the
    // only way S-mode ever learns it — and `_start` already saved
    // it across the BSS clear.
    RiscvCpu::set_hart_id(hart_id);
    riscv_println!("RustOS kernel: booting (riscv64, OpenSBI S-mode)");
    riscv_println!("riscv: hart {}, dtb at {:#x}", hart_id, dtb_ptr);
    match boot_hand_from_dtb(hart_id, dtb_ptr) {
        Ok(hand) => {
            riscv_println!(
                "riscv: ram {:#x} + {} MiB",
                hand.ram_base,
                hand.ram_len / (1024 * 1024)
            );
            riscv_println!("riscv: uart {:#x}", hand.console_addr);
            // The extra DTB lines (PLIC, ISA, timebase) are a second
            // parse of the same blob — cheap at boot, and it keeps
            // `boot_hand_from_dtb`'s contract to just the handoff.
            // A failure here cannot happen when the parse above
            // succeeded, but if it did, the lines are skipped, not
            // fatal: the hello below is the proof, not these.
            let mut plic_base = PLIC_BASE;
            let mut has_sstc = false;
            let mut timebase_hz = None;
            let mut cpu_count = 1usize;
            let mut virtio_slots =
                [(0usize, 0u32); rustos_hal::dtb::MAX_VIRTIO_SLOTS];
            let mut virtio_count = 0usize;
            if let Ok(info) = dtb_info(dtb_ptr) {
                match info.plic_base {
                    Some(plic) => {
                        plic_base = plic;
                        riscv_println!("riscv: plic {:#x}", plic)
                    }
                    None => riscv_println!("riscv: plic none"),
                }
                has_sstc = info.has_sstc();
                timebase_hz = info.timebase_hz;
                cpu_count = info.cpu_count;
                riscv_println!(
                    "riscv: isa {} (sstc: {}), {} hart{} in DTB",
                    info.isa_str(),
                    if has_sstc { "yes" } else { "no" },
                    cpu_count,
                    if cpu_count == 1 { "" } else { "s" }
                );
                virtio_slots = info.virtio_slots;
                virtio_count = info.virtio_count;
            }
            riscv_println!("rustos: riscv64 hello — serial console live");

            // Heap: before anything allocates (the scheduler's task
            // list, the worker stacks).
            let heap_bytes = init_heap();
            riscv_println!("riscv: heap {} KiB", heap_bytes / 1024);

            // Traps: `stvec` (direct) + `sscratch` at the boot
            // frame. From here on a trap lands in the handler
            // instead of hanging silently — but interrupts are
            // still off, so only a fault can reach it.
            let entry = install_trap_entry();
            set_boot_sscratch();
            riscv_println!("riscv: stvec {:#x} (direct)", entry);

            // PLIC: initialise, enable UART0's IRQ, arm the UART's
            // own receive interrupt. A keypress from here on raises
            // IRQ 10 (once interrupts are on) and echoes.
            init_plic(plic_base);
            riscv_println!("riscv: plic irq 10 (uart0) enabled");

            // Timer: Sstc when the ISA says so, else SBI TIME; the
            // timebase from the DTB, else the 10 MHz assumption
            // (stated, not silent). Arm the first deadline now —
            // the tick starts the moment interrupts go on.
            let (sstc, tb, assumed) = init_timer(has_sstc, timebase_hz);
            super::timer::RiscvTimer::arm_first();
            riscv_println!(
                "riscv: timer {} (timebase {} Hz{})",
                if sstc { "sstc" } else { "sbi-time" },
                tb,
                if assumed { ", assumed" } else { "" }
            );

            // Tasks: idle + two workers on the shared scheduler.
            init_tasks();

            // MMU LAST: the Sv39 identity map, bracketed so a bad
            // mapping localizes instead of looking like a trap or
            // timer failure.
            riscv_println!("riscv: satp enabling (Sv39 identity map)");
            let root = init_identity_map(hand.ram_len);
            enable(root);
            riscv_println!("riscv: satp live (Sv39, root {:#x})", root);
            // Per-task page tables (Phase 9): this root is the
            // shared kernel root from here on — kernel tasks run
            // under it, and each userspace task gets its own root
            // (kernel mappings copied in, supervisor-only, plus
            // only its own user pages), loaded on switch.
            riscv_println!("riscv: per-task satp live (satp reload on switch)");
            // Share the root with the secondaries (Phase 8): each
            // one enables this same table for its own `satp` when
            // it starts, after the boot hart starts it — the store
            // happens here, before any `hart_start`, so a
            // secondary can never observe a zero root.
            super::smp::set_satp_root(root);

            // Disk (Phase 5): mount the RUSTFS partition on the
            // virtio-blk device — found by probing the DTB's
            // virtio slots for device ID 2 (Phase 7: three
            // virtio devices now share the slots, so the disk
            // can no longer assume slot 0) — as the writable
            // root fs, Batch 15 parity for RISC-V. After the MMU
            // (the driver touches device MMIO through the
            // identity map) and after tasks (the fs self-test
            // runs as pid 0, which needs its fd table), before
            // init loads (the shell's `ls` / `cat` / `write`
            // need the fs). A failed mount is a boot line, never
            // a panic: there is no ramdisk on riscv, so the
            // shell's file commands answer -ENOENT then.
            match super::disk::find_disk_slot(&virtio_slots[..virtio_count], super::disk::probe_disk_slot) {
                Some((slot, base, irq)) => {
                    riscv_println!("riscv: virtio-mmio {:#x} (irq {})", base, irq);
                    match super::disk::mount_disk(base, slot, irq) {
                        Ok(mount) => {
                            riscv_println!(
                                "fs: disk {} sectors, rustfs, {} files, partition LBA {}, slot {}",
                                mount.sectors,
                                mount.files,
                                mount.first_lba,
                                mount.slot
                            );
                        }
                        Err(e) => {
                            riscv_println!(
                                "fs: no disk mounted ({:?}); no ramdisk on riscv (writes will be -EBADF)",
                                e
                            );
                        }
                    }
                }
                None => {
                    riscv_println!(
                        "fs: no disk mounted (no virtio-blk slot in DTB); no ramdisk on riscv (writes will be -EBADF)"
                    );
                }
            }

            // Fs self-test: the on-box proof of the syscall fs
            // path (open/read/close, plus the write round-trip
            // when the disk mounted), through the real dispatcher
            // as pid 0 with interrupts off.
            super::disk::fs_self_test();

            // Display (Phase 6): the virtio-gpu over virtio-mmio
            // (2D mode), found by probing the DTB's virtio slots
            // for device ID 16 — the first after-parity item, and
            // the framebuffer console. After the MMU (the driver
            // touches device MMIO through the identity map) and
            // after the disk mount (the 8 MiB partition cache is
            // already in the heap, so the framebuffer cap in the
            // driver accounts for it), before init loads (the
            // shell's prompt and output should render on the
            // display, not just on serial). A failed init is a
            // boot line, never a panic: the kernel boots
            // serial-only, exactly as Phases 1–5 did. The display
            // shows everything from the mirror-live line onward —
            // the early boot lines above are serial-only.
            match super::gpu::init_gpu(&virtio_slots[..virtio_count]) {
                Ok(info) => {
                    riscv_println!(
                        "gpu: virtio-gpu {}x{} ({} cols x {} rows), framebuffer at {:#x}, slot {} (irq {})",
                        info.width,
                        info.height,
                        info.cols,
                        info.rows,
                        info.addr,
                        info.slot,
                        info.irq
                    );
                    riscv_println!("gpu: console mirror live (serial stays the log channel)");
                }
                Err(e) => {
                    riscv_println!(
                        "gpu: no display ({:?}); serial-only console",
                        e
                    );
                }
            }

            // Network (Phase 7): the virtio-net over virtio-mmio
            // (device ID 1), found by probing the DTB's virtio
            // slots — the first network traffic on the new
            // architecture. After the GPU (the net self-test's
            // lines should render on the display too) and before
            // init loads (the shell's `ping` needs the stack).
            // The address plan is the QEMU user-networking
            // defaults: our IP 10.0.2.15, gateway 10.0.2.2 —
            // static, no DHCP in this phase. A failed init is a
            // boot line, never a panic: the kernel boots without
            // a network, and `ping` answers -ENOSYS then. The
            // self-test pings the gateway (the only address that
            // answers ICMP under the default user networking)
            // through the real `ping` syscall path, as pid 0
            // with interrupts off.
            match super::net::init_net(&virtio_slots[..virtio_count]) {
                Ok(info) => {
                    riscv_println!(
                        "net: virtio-net {:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}, 10.0.2.15/24 via 10.0.2.2, slot {} (irq {})",
                        info.mac[0],
                        info.mac[1],
                        info.mac[2],
                        info.mac[3],
                        info.mac[4],
                        info.mac[5],
                        info.slot,
                        info.irq
                    );
                    super::net::net_self_test();
                }
                Err(e) => {
                    riscv_println!("net: no network ({:?}); ping will be -ENOSYS", e);
                }
            }

            // Input (Desktop Phase 1): the virtio-input
            // keyboard / mouse over virtio-mmio (device ID 18),
            // found by probing every DTB virtio slot — one slot
            // is one device, so a keyboard and a mouse are two
            // devices, two IRQs, one shared event ring. After
            // the net (the input lines should render on the
            // display too) and before init loads (the shell's
            // input loop needs the ring live before it starts
            // polling). A failed init is a boot line, never a
            // panic: the kernel boots serial-only, exactly as
            // Phases 1–5 did, and `input_poll` answers -EAGAIN
            // on an empty ring either way.
            let input_infos = super::virtio_input::init_input(&virtio_slots[..virtio_count]);
            if input_infos.is_empty() {
                riscv_println!(
                    "input: no input device (no virtio-input slot); serial-only input"
                );
            } else {
                for info in &input_infos {
                    riscv_println!(
                        "input: virtio-input {} slot {} (irq {})",
                        super::virtio_input::kind_name(info.kind),
                        info.slot,
                        info.irq
                    );
                }
            }

            // Userspace (Phase 4): load init — the service
            // manager — at boot, like the x86 kernel does (Batch
            // 13), not hello directly. Init spawns sh first, then
            // hello, through the `spawn_program` path (Phase 3);
            // this is where that path gets exercised, and where
            // the spawn order (sh before hello, so the shell keeps
            // the pid hello sends to — 4 on riscv64, 3 on x86)
            // is set. The two workers keep running either way,
            // so a failed init load is a warning, not a halt.
            //
            // The load and the init-pid registration run with
            // interrupts off, exactly as on x86: the timer cannot
            // preempt between them and run init before its pid is
            // registered, or the first exit notification would
            // have nowhere to go.
            let init_pid = load_userspace_program(
                "init",
                crate::userspace::INIT_ELF,
                &crate::userspace::INIT_LAYOUT,
            );
            match init_pid {
                Some(pid) => {
                    riscv_println!("userspace: init task pid {} created", pid);
                    super::interrupts::set_init_pid(pid as u32);
                }
                None => riscv_println!(
                    "userspace: WARNING — no init program loaded; booting without userspace"
                ),
            }
            crate::userspace::install_spawn_context();

            // SMP (Phase 8): start every secondary hart the DTB
            // lists, after everything above is live (the MMU root
            // is shared, the timer statics are set, init is
            // loaded) and before interrupts go on. Each secondary
            // prints its own `hart N up` line and runs its own
            // idle + workers; a failed start is a boot line, never
            // a halt — the boot continues on the harts that did
            // come up (at worst, single-hart, exactly as in
            // Phases 2–7).
            super::smp::start_secondary_harts(cpu_count, dtb_ptr);

            // Interrupts on: the first tick preempts the idle loop
            // to a worker. From here on this hart is the idle task.
            enable_interrupts();
            riscv_println!("riscv: interrupts on; scheduler live");
            super::tasks::idle_loop();
        }
        Err(e) => {
            // No DTB, no RAM size, no UART address: print the
            // failure on the SBI console (which needs none of those)
            // and park. A silent hang here would be undebuggable.
            riscv_println!("riscv: DTB parse failed ({:?}); parking", e);
        }
    }
    RiscvCpu::halt();
}
