//! `rustos-kernel` binary: the freestanding kernel entry point.
//!
//! Two entries, one file, selected by `#[cfg(target_arch)]`:
//!
//! * **x86_64** — the code as it boots today: it receives `BootInfo`
//!   from the bootloader, initialises GDT/IDT, paging, and the heap,
//!   then proves the heap and the breakpoint exception work before
//!   halting.
//! * **riscv64** — Phase 1 of the RISC-V port: `_start` under
//!   OpenSBI (`a0` = hart id / `a1` = DTB pointer), in
//!   `src/riscv_entry.rs` (the assembly must live in the binary
//!   crate — see that file for why), calling the library's
//!   `arch::riscv64::start::riscv_kernel_main`.
//!
//! Build with `cargo build` (the `.cargo/config.toml` in this repo
//! already selects the `x86_64-unknown-none` target, and
//! `rust-toolchain.toml` selects nightly). The riscv64 kernel builds
//! with `cargo build --target riscv64gc-unknown-none-elf` (its
//! linker script is `linker-riscv64.ld`, via the target's rustflags
//! in `.cargo/config.toml`).

#![no_std]
#![no_main]

#[cfg(target_arch = "x86_64")]
extern crate alloc;

#[cfg(target_arch = "x86_64")]
use alloc::{boxed::Box, rc::Rc, vec};
#[cfg(target_arch = "x86_64")]
use bootloader_api::config::Mapping;
#[cfg(target_arch = "x86_64")]
use bootloader_api::{entry_point, BootInfo, BootloaderConfig};
use core::panic::PanicInfo;
#[cfg(target_arch = "x86_64")]
use rustos_kernel::memory::BootInfoFrameAllocator;
#[cfg(target_arch = "x86_64")]
use rustos_kernel::{gdt, interrupts, memory, print, println, serial_println, vga, hlt_loop};
#[cfg(target_arch = "x86_64")]
use x86_64::VirtAddr;

/// The riscv64 entry (`_start` under OpenSBI): the assembly lives
/// in the binary crate so the linker definitely pulls it in (see
/// `src/riscv_entry.rs`); the Rust side is the library's
/// `arch::riscv64::start::riscv_kernel_main`.
#[cfg(target_arch = "riscv64")]
#[path = "riscv_entry.rs"]
mod riscv_entry;

/// Bootloader configuration for this kernel.
///
/// The default configuration does **not** map physical memory, which
/// would leave `BootInfo::physical_memory_offset` as `None` and make
/// `memory::init` impossible. Request a dynamic physical-memory mapping
/// here so the kernel can walk its own page tables.
#[cfg(target_arch = "x86_64")]
pub static BOOTLOADER_CONFIG: BootloaderConfig = {
    let mut config = BootloaderConfig::new_default();
    config.mappings.physical_memory = Some(Mapping::Dynamic);
    config
};

#[cfg(target_arch = "x86_64")]
entry_point!(kernel_main, config = &BOOTLOADER_CONFIG);

#[cfg(target_arch = "x86_64")]
fn kernel_main(boot_info: &'static mut BootInfo) -> ! {
    // Serial first: port I/O cannot fault, so this is safe before the
    // IDT is up — and it proves the kernel started even if everything
    // after it goes wrong.
    serial_println!("RustOS kernel: booting");

    // GDT + IDT BEFORE anything that can fault. The bootloader leaves
    // its own IDT behind, and it is unmapped in the kernel's page
    // tables: a fault before this point cannot even read the #PF gate,
    // so it faults again delivering #DF and triple-faults (this is
    // exactly the 2026-11-21 reset loop: the first VGA print faulted
    // on the unmapped 0xb8000 with the bootloader's IDT still live).
    // From here a fault lands in the kernel's own #PF handler and its
    // panic message instead of a reset.
    gdt::init();
    interrupts::init_idt();

    // `syscall`-instruction entry (Batch 11): program EFER.SCE,
    // LSTAR, STAR, SFMASK and the GS bases so ring-3 programs can
    // trap with the `syscall` instruction instead of `int 0x80`.
    // Needs the GDT (STAR takes its selectors) and nothing else —
    // no heap, no paging — so it goes here, before memory init. A
    // bad STAR panics here, at boot, instead of failing on the
    // first userspace `syscall`.
    let fast = rustos_kernel::fast_syscall::init();
    serial_println!(
        "syscall: fast entry ready: EFER.SCE={} LSTAR={:#x} STAR={:#x} SFMASK={:#x}",
        fast.sce_enabled() as u8,
        fast.lstar,
        fast.star_raw,
        fast.sfmask_raw
    );

    let phys_mem_offset = VirtAddr::new(
        boot_info
            .physical_memory_offset
            .into_option()
            .expect("physical memory mapping was not set up by the bootloader"),
    );
    let mut mapper = unsafe { memory::init(phys_mem_offset) };
    let mut frame_allocator =
        unsafe { BootInfoFrameAllocator::init(&boot_info.memory_regions) };

    // Map the VGA text buffer before the first VGA write. The
    // bootloader never maps 0xb8000 under UEFI/GOP, so the first
    // `println!` used to page-fault right here. If the mapping cannot
    // be established, VGA output stays off and the kernel runs
    // serial-only — it never prints to VGA on a hope.
    if vga::init(&mut mapper, &mut frame_allocator) {
        serial_println!("vga: text buffer at 0xb8000 mapped");
    } else {
        serial_println!("vga: text buffer at 0xb8000 could not be mapped; serial-only output");
    }
    println!("RustOS kernel: booting");

    memory::init_heap(&mut mapper, &mut frame_allocator).expect("heap initialization failed");

    // Ramdisk root fs (Batch 14): the bootloader loads a file
    // named `ramdisk` from the ESP and reports its address/length
    // in BootInfo. Copy it into kernel-owned heap (1 MiB) and
    // install it as the read-only root fs — `open` / `read` /
    // `close` serve from this copy from here on. The copy happens
    // before any task runs, so no syscall can observe a half
    // installed fs. No `ramdisk` file on the ESP is not an error:
    // the kernel boots without a fs and `open` answers -ENOENT.
    match boot_info.ramdisk_addr.into_option() {
        Some(addr) => {
            let len = boot_info.ramdisk_len as usize;
            let src = unsafe { core::slice::from_raw_parts(addr as *const u8, len) };
            match rustos_kernel::fs::install_ramdisk(src) {
                Ok(files) => {
                    serial_println!(
                        "fs: ramdisk {} bytes, rustfs, {} files",
                        len, files
                    );
                    println!("fs: ramdisk {} bytes, rustfs, {} files", len, files);
                }
                Err(e) => {
                    serial_println!(
                        "fs: ramdisk present ({} bytes) but unreadable ({:?}); booting without a fs",
                        len, e
                    );
                    println!(
                        "fs: ramdisk present but unreadable ({:?}); booting without a fs",
                        e
                    );
                }
            }
        }
        None => {
            serial_println!("fs: no ramdisk");
            println!("fs: no ramdisk");
        }
    }

    // Disk root fs (Batch 15): find the SATA controller over
    // PCI, bring up its AHCI port, and mount the RUSTFS
    // partition as the writable root fs (see
    // `rustos_kernel::disk::mount_disk`). The ramdisk above stays
    // installed either way: a boot with no controller, no device,
    // or no RUSTFS partition is not an error — the kernel boots
    // with the ramdisk as root fs, `write` answers -EBADF, and
    // the line below says why. Runs before any task exists, so
    // no syscall can observe a half-mounted disk. Needs the heap
    // (the 8 MiB partition image is cached in it), the mapper
    // (the ABAR page), and the frame allocator (the DMA frames)
    // — all live here, before the spawn context moves the
    // allocator into statics.
    match rustos_kernel::disk::mount_disk(
        &mut mapper,
        &mut frame_allocator,
        phys_mem_offset.as_u64(),
    ) {
        Ok(mount) => {
            serial_println!(
                "fs: disk {} sectors, rustfs, {} files, partition LBA {}, port {}",
                mount.sectors,
                mount.files,
                mount.first_lba,
                mount.port
            );
            println!(
                "fs: disk {} sectors, rustfs, {} files, partition LBA {}, port {}",
                mount.sectors,
                mount.files,
                mount.first_lba,
                mount.port
            );
        }
        Err(e) => {
            serial_println!(
                "fs: no disk mounted ({:?}); ramdisk is the root fs (writes will be -EBADF)",
                e
            );
            println!(
                "fs: no disk mounted ({:?}); ramdisk is the root fs (writes will be -EBADF)",
                e
            );
        }
    }

    // Framebuffer console (Batch 10): the bootloader hands us a GOP
    // framebuffer (1280x800 Bgr on QEMU); render the kernel console
    // into it through the TTY layer (rustos-tty over rustos-fb)
    // while serial and VGA keep working exactly as before. The fb
    // is additive: if it is missing or an unsupported format, the
    // kernel runs serial+VGA-only and says so on serial. Init needs
    // the heap (the TTY's shadow cell buffer is a Vec), so it goes
    // here — the first few boot lines never reach the framebuffer.
    match boot_info.framebuffer.as_mut() {
        Some(fb) => match rustos_kernel::fbcon::init(fb) {
            Some(init) => {
                serial_println!(
                    "fb: framebuffer {}x{} {} 32bpp stride {} at {:#x}, {}x{} cells",
                    init.width, init.height, init.format, init.stride, init.addr, init.cols, init.rows
                );
                // Live VT self-test, fb-only (raw escapes must not
                // pollute the serial log): a green line proves SGR
                // parsing works on the real console.
                {
                    let _irq = interrupts::IrqGuard::hold();
                    rustos_kernel::fbcon::write_str("\x1b[32mfb: console ready (SGR ok)\x1b[0m\n");
                }
            }
            None => {
                serial_println!(
                    "fb: framebuffer reported but unusable (unsupported format); serial+VGA only"
                );
            }
        },
        None => {
            serial_println!("fb: no framebuffer reported by the bootloader; serial+VGA only");
        }
    }

    // Prove the heap works: Box, Vec, and Rc all allocate from it.
    let heap_value = Box::new(41);
    let mut vec = vec![1, 2, 3];
    vec.push(*heap_value);
    let rc = Rc::new(vec);
    println!("heap test: Box={} Vec len={} Rc strong={}", heap_value, rc.len(), Rc::strong_count(&rc));
    serial_println!("heap test: ok (Box, Vec, Rc)");

    // Bring up hardware interrupts: PIC remap, PIT at 100 Hz,
    // IRQ0/IRQ1 unmasked, sti. PIC-only by design — the LAPIC stays
    // off until switch_to_apic_mode is actually called (enabling it
    // while the PIC owned delivery #GP'd the first timer IRQ on
    // 2026-11-21: the interrupt arrived with no valid vector).
    // From here the timer fires and keys queue into the ring buffer.
    interrupts::init_interrupts();
    serial_println!("interrupts: PIC remap + PIT 100 Hz done, sti");

    // Prove the breakpoint exception works: int3 should print the stack
    // frame via the IDT handler and return here.
    println!("triggering breakpoint exception...");
    x86_64::instructions::interrupts::int3();
    println!("breakpoint handled, back in kernel_main.");

    // Prove the syscall path works: real `int 0x80` traps through
    // the vector-0x80 gate and back, with the results printed on
    // serial and VGA. This is the on-box proof for Batch 6.
    rustos_kernel::syscall::self_test();

    // Create the kernel's tasks (Batch 7): the idle task (pid 0, the
    // kernel itself) and the worker task (pid 1). The first switch
    // happens on the next timer tick, ~10 ms later, inside the timer
    // IRQ handler.
    interrupts::init_tasks();

    // Prove the ramdisk fs works through the real dispatcher
    // (Batch 14): open/read/close of the seed file, as pid 0.
    // The idle task exists now, so the fd table has an owner.
    rustos_kernel::syscall::fs_self_test();

    // Load init (Batch 13) — the first and only userspace program
    // the kernel loads directly. Init then spawns the shell and
    // hello through the `spawn` syscall (sh first, so the shell
    // keeps pid 3 and hello's IPC target stays valid) and
    // supervises them from kernel exit notifications on its
    // mailbox. The hardcoded hello/sh loads are gone: `kernel_main`
    // no longer knows about them at all.
    //
    // The spawn context (mapper + frame allocator) moves into
    // statics right after init loads: `spawn` has no other way to
    // reach them, and the install must happen before any task runs
    // (init's first act is to spawn). The load happens with
    // interrupts off, for the same reason as the old two-program
    // load: `add_user_task` makes init Ready the moment it is
    // created, and a timer tick before `set_init_pid` ran would
    // preempt idle to run init while the kernel had not yet
    // registered it — init's first spawn would still work, but a
    // fault in that window would go unreported (no init pid to
    // notify). Holding interrupts off across load + registration
    // + install means no task runs until init exists, is
    // registered, and the spawn context is ready; the first switch
    // happens after `idle_loop()` starts, with init Ready.
    // (The PIC latches the delayed IRQ0, so no tick is lost — the
    // first tick fires the moment interrupts come back.)
    let were_enabled = x86_64::instructions::interrupts::are_enabled();
    x86_64::instructions::interrupts::disable();
    let init_pid = load_userspace_program(
        &mut mapper,
        &mut frame_allocator,
        "init",
        rustos_kernel::userspace::INIT_ELF,
        &rustos_kernel::userspace::INIT_LAYOUT,
    );
    match init_pid {
        Some(pid) => interrupts::set_init_pid(pid as u32),
        None => {
            serial_println!(
                "userspace: WARNING — no init registered; user tasks will exit unreported"
            );
            println!(
                "userspace: WARNING — no init registered; user tasks will exit unreported"
            );
        }
    }
    rustos_kernel::userspace::install_spawn_context(mapper, frame_allocator);
    if were_enabled {
        x86_64::instructions::interrupts::enable();
    }

    idle_loop();
}

/// Load one userspace program and register it as a ring-3 task,
/// printing the loaded/created lines (serial + VGA) or a loud
/// warning when the program was not built before the kernel.
/// Returns the new task's pid, or `None` when nothing loaded.
#[cfg(target_arch = "x86_64")]
fn load_userspace_program(
    mapper: &mut x86_64::structures::paging::OffsetPageTable<'static>,
    frame_allocator: &mut BootInfoFrameAllocator,
    name: &'static str,
    elf: &[u8],
    layout: &rustos_kernel::userspace::UserLayout,
) -> Option<u64> {
    match rustos_kernel::userspace::load_user_program(mapper, frame_allocator, elf, layout) {
        Ok(loaded) => {
            serial_println!(
                "userspace: {} loaded: entry={:#x} user_rsp={:#x} segments={} heap={:#x}+{:#x}",
                name,
                loaded.entry,
                loaded.user_rsp,
                loaded.segments,
                loaded.heap_base,
                loaded.heap_size
            );
            println!(
                "userspace: {} loaded: entry={:#x} user_rsp={:#x} segments={} heap={:#x}+{:#x}",
                name,
                loaded.entry,
                loaded.user_rsp,
                loaded.segments,
                loaded.heap_base,
                loaded.heap_size
            );
            let pid = interrupts::add_user_task(name, 5, loaded.entry, loaded.user_rsp);
            serial_println!("userspace: {} task pid {} created", name, pid.0);
            println!("userspace: {} task pid {} created", name, pid.0);
            Some(pid.0)
        }
        Err(e) => {
            serial_println!(
                "userspace: WARNING — no {} program loaded ({:?}); booting without it (build rustos-{}, then rebuild the kernel)",
                name, e, name
            );
            println!(
                "userspace: WARNING — no {} program loaded ({:?}); booting without it",
                name, e
            );
            None
        }
    }
}

/// Idle loop: halt until the next interrupt, then drain any queued
/// keystrokes (echoing printable characters), poll COM1 for serial
/// input (echoing it back over serial), and report uptime every 500
/// ticks (5 s at 100 Hz). The PIT fires at 100 Hz, so this wakes
/// ~100 times a second even with no keys pressed. Scheduling needs
/// nothing from here anymore: the timer IRQ switches tasks itself
/// (see interrupts::handle_timer_irq), so this loop is just the idle
/// task's body — it runs whenever no other task is Ready.
#[cfg(target_arch = "x86_64")]
fn idle_loop() -> ! {
    println!("RustOS kernel ready. Timer + keyboard interrupts live; type something.");
    serial_println!("RustOS kernel ready. Timer + keyboard interrupts live; type something.");
    // Framebuffer live-proof, part 1: right after the ready line,
    // the fb holds every boot line so far (plus the shell prompt
    // once sh has run). Logged to serial so a `-display none` boot
    // can still prove the console renders — see `log_fb_stats`.
    log_fb_stats("fb: stats");
    let mut last_printed_ticks = 0u64;
    let mut fb_stats_5s_logged = false;
    loop {
        x86_64::instructions::hlt();
        // Keyboard input belongs to userspace while any user task
        // is alive: its `read(fd 0)` is the only consumer (see
        // `has_live_user_task`). Draining here as well would steal
        // bytes the shell is waiting for and echo them twice — once
        // here, once by the shell. With no user task left, the idle
        // loop resumes echoing so the console stays live.
        if !interrupts::has_live_user_task() {
            while let Some(event) = interrupts::pop_key_event() {
                if let Some(ch) = event.ch {
                    print!("{}", ch);
                }
            }
            rustos_kernel::serial::drain_serial_input();
        }
        let ticks = interrupts::timer_ticks();
        if interrupts::uptime_due(ticks, last_printed_ticks) {
            // Both outputs: `println!` is VGA-only, and the user
            // runs with `-display none`, so a VGA-only uptime line
            // is invisible — the 2026-11-22 live boot showed zero
            // `uptime:` lines in ~26 s for exactly this reason,
            // while the line was printing to VGA all along. Every
            // other boot line is mirrored to serial; this one is now
            // too.
            println!("uptime: {} ticks ({} ms)", ticks, ticks * 10);
            serial_println!("uptime: {} ticks ({} ms)", ticks, ticks * 10);
            // Framebuffer live-proof, part 2: at the first uptime
            // tick (~5 s in) hello and the shell prompt have
            // rendered, so this snapshot's glyph count and checksum
            // should both be larger than the ready-time one — a
            // changing, non-zero checksum proves live rendering.
            if !fb_stats_5s_logged {
                log_fb_stats("fb: stats@5s");
                fb_stats_5s_logged = true;
            }
            last_printed_ticks = ticks;
        }
    }
}

/// Log the framebuffer console's live-proof snapshot to serial:
/// glyphs drawn, lit pixels, and a checksum of the pixel buffer.
/// A no-op when the console is uninitialised. Called once right
/// after the ready line and once at the first uptime tick (~5 s in,
/// by which time hello and the shell prompt have rendered).
#[cfg(target_arch = "x86_64")]
fn log_fb_stats(tag: &str) {
    let _irq = interrupts::IrqGuard::hold();
    if let Some(s) = rustos_kernel::fbcon::stats() {
        serial_println!(
            "{} glyphs={} lit_pixels={} checksum={:#x}",
            tag, s.glyphs_drawn, s.lit_pixels, s.checksum
        );
    }
}

/// Panic handler: report on VGA and serial, then halt.
/// (Panic = abort is set in Cargo.toml, so no unwinding is involved.)
/// The VGA print is a no-op while the text buffer is unmapped (see
/// `vga::VGA_AVAILABLE`), so a panic before VGA is mapped still
/// reaches the serial log instead of faulting again.
#[cfg(target_arch = "x86_64")]
#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    println!("{}", info);
    serial_println!("{}", info);
    hlt_loop();
}

/// Panic handler (riscv64): report on the SBI console, then halt.
/// (Panic = abort is set in Cargo.toml, so no unwinding is involved.)
/// The console write never fails (a byte either goes out over DBCN
/// or UART MMIO, or is dropped), so a panic before the DTB parse
/// still reaches the serial log instead of faulting again.
#[cfg(target_arch = "riscv64")]
#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    use core::fmt::Write;
    let _ = writeln!(
        rustos_kernel::arch::riscv64::console::Console,
        "{}",
        info
    );
    rustos_kernel::hlt_loop();
}
