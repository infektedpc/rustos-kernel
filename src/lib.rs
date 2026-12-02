//! `rustos-kernel` library: the testable guts of the kernel.
//!
//! This crate is `no_std` when built for the kernel target, and a normal
//! `std` crate when compiled for host unit tests
//! (`cargo test --target x86_64-unknown-linux-gnu`). That split is what
//! makes the VGA writer, colour encoding, and heap logic unit-testable
//! without booting anything: the tests exercise the same code the kernel
//! runs, against a fake in-memory VGA buffer instead of `0xb8000`.
//!
//! The freestanding entry point lives in `src/main.rs` (the `rustos-kernel`
//! binary); it is a thin shell over this library.
//!
//! # Architecture backends (Phase 0 of the RISC-V port)
//!
//! The arch-specific code lives in `src/arch/` — one module per
//! target, selected by `#[cfg(target_arch)]`. The x86_64 backend
//! (`arch::x86_64`) is the code as it boots today, relocated, not
//! rewritten; `lib.rs` re-exports it at the crate root so every
//! existing `crate::interrupts::…` / `rustos_kernel::…` path keeps
//! working. The riscv64 backend (`arch::riscv64`) boots in Phase 1
//! (OpenSBI `_start`, SBI DBCN console, DTB parse); its traps,
//! timer, PLIC, context switch, heap, and Sv39 identity map are
//! Phase 2, its syscalls Phase 3.
//!
//! The shared modules (`syscall`, `tasks`, `ipc`, `fs`) are
//! x86_64-only for now — not because they are x86 code (the
//! dispatcher, the scheduler policy, the mailboxes, and the fs logic
//! are the portable middle of the OS), but because they call into
//! the x86 backend's task state, which lives in `interrupts.rs`
//! (1,731 lines), and into the x86 userspace loader (`userspace.rs`:
//! the `iretq` frame, the spawn path). Their riscv backend is
//! Phases 2–3, when `stvec`, the PLIC, the context switch, and the
//! `sret` frame exist to back the same calls. Gating them out here
//! is honest: a riscv `cargo check` of the lib proves the HAL seam
//! and the skeleton compile, not a second working kernel — the full
//! riscv kernel is the later phases' work. See `src/arch/mod.rs`
//! and `rustos-hal` for the seam.
//!
//! Phase 3 update: the dispatcher (`syscall`) and the mailboxes
//! (`ipc`) are ungated for riscv64 now — the riscv backend
//! (`arch::riscv64::interrupts`, `arch::riscv64::userspace`)
//! provides the task state and loader the shared modules call
//! into, through the same crate-root paths. `fs` (no disk on riscv
//! yet — Phase 5) and `tasks` (the x86 worker entries) stay
//! x86_64-only.

#![cfg_attr(not(test), no_std)]
#![cfg_attr(target_arch = "x86_64", feature(abi_x86_interrupt))]

/// The `alloc` crate: the x86_64 backend's modules (`fs`, `ipc`,
/// `syscall`, `tasks`, the heap) allocate (`Box`, `Vec`, `format!`,
/// …), and the riscv64 backend's do too since Phase 2 (the heap in
/// `arch::riscv64::heap`, the scheduler's task list and stacks). A
/// final binary whose crate graph contains `alloc` must provide a
/// `#[global_allocator]` (E0432): x86 provides it in `arch/x86_64/
/// memory.rs`, riscv in `arch/riscv64/heap.rs` — exactly one per
/// binary, the same rule as the userspace programs.
#[cfg(any(target_arch = "x86_64", target_arch = "riscv64"))]
extern crate alloc;

/// The hardware-abstraction layer, re-exported so the kernel's
/// modules (and future backends) import it through one path:
/// `rustos_kernel::rustos_hal::Cpu`, `…::TrapFrame`, … The riscv64
/// skeleton uses it today; the x86_64 backend's rewire to it is
/// Phases 1–2.
pub use rustos_hal;

/// Architecture backends (see the module docs above).
pub mod arch;

// The x86_64 backend, re-exported at the crate root: every
// pre-Phase-0 path (`crate::interrupts::…`, `rustos_kernel::gdt`,
// `rustos_kernel::memory::…`, …) keeps working unchanged.
#[cfg(target_arch = "x86_64")]
pub use arch::x86_64::{
    disk, fast_syscall, fbcon, gdt, interrupts, memory, serial, userspace, vga,
};

/// The riscv64 backend, re-exported at the crate root (Phase 3):
/// the same `crate::interrupts::…` / `crate::userspace::…` paths
/// the shared modules call into — the riscv task state and the
/// `sret` userspace loader, mirroring the x86 re-export above.
#[cfg(target_arch = "riscv64")]
pub use arch::riscv64::{interrupts, userspace};

/// The shared kernel logic — x86_64-only in Phase 0 (see the header
/// docs for why: it calls into the x86 backend's task state and
/// userspace loader, whose riscv counterparts are Phases 2–3).
/// Phase 3 ungates the two portable halves for riscv64: the
/// dispatcher (`syscall`: its device trait is backend-agnostic —
/// the x86 entry tail stays `cfg(target_arch = "x86_64")` inside
/// the file) and the mailboxes (`ipc`: it only needs
/// `crate::interrupts::ipc_wake`, which the riscv backend provides
/// now). Phase 5 ungates the fs (`fs`) for riscv64 too: it is
/// arch-neutral (the installed-image statics over
/// `rustos_fs`/`rustos_storage::block::BlockDevice`), and the riscv
/// disk driver (`arch::riscv64::disk`) installs into it the way the
/// x86 driver does. The x86 worker tasks (`tasks`) stay
/// x86_64-only: the riscv kernel tasks live in
/// `arch::riscv64::tasks`.
#[cfg(any(target_arch = "x86_64", target_arch = "riscv64"))]
pub mod fs;
#[cfg(any(target_arch = "x86_64", target_arch = "riscv64"))]
pub mod ipc;
#[cfg(any(target_arch = "x86_64", target_arch = "riscv64"))]
pub mod surfaces;
#[cfg(any(target_arch = "x86_64", target_arch = "riscv64"))]
pub mod syscall;
#[cfg(target_arch = "x86_64")]
pub mod tasks;

/// Halt the CPU forever. Used by the panic handler and by fatal
/// exception handlers: a fault here has no safe context to resume.
#[cfg(target_arch = "x86_64")]
pub fn hlt_loop() -> ! {
    loop {
        x86_64::instructions::hlt();
    }
}

/// Halt the CPU forever, riscv64: `wfi` in a loop (the `wfi`
/// instruction returns on an interrupt, so one `wfi` is not a halt).
#[cfg(target_arch = "riscv64")]
pub fn hlt_loop() -> ! {
    <arch::riscv64::RiscvCpu as rustos_hal::Cpu>::halt()
}

/// Print to the VGA text buffer. x86_64-only: there is no VGA on
/// the riscv `virt` machine (the framebuffer waits for the
/// virtio-gpu phase; serial is the console there).
#[cfg(target_arch = "x86_64")]
#[macro_export]
macro_rules! print {
    ($($arg:tt)*) => ($crate::vga::_print(format_args!($($arg)*)));
}

/// Print to the VGA text buffer, with a newline. x86_64-only (see
/// [`print!`]).
#[cfg(target_arch = "x86_64")]
#[macro_export]
macro_rules! println {
    () => ($crate::print!("\n"));
    ($($arg:tt)*) => ($crate::print!("{}\n", format_args!($($arg)*)));
}

/// Print to serial port COM1 (0x3F8). x86_64-only: the riscv
/// serial console (UART0 MMIO / SBI DBCN) is
/// `arch::riscv64::console` with its own `riscv_print!` /
/// `riscv_println!` macros — the shared modules that print this
/// way are x86_64-gated alongside it.
#[cfg(target_arch = "x86_64")]
#[macro_export]
macro_rules! serial_print {
    ($($arg:tt)*) => ($crate::serial::_print(format_args!($($arg)*)));
}

/// Print to serial port COM1 (0x3F8), with a newline. x86_64-only
/// (see [`serial_print!`]).
#[cfg(target_arch = "x86_64")]
#[macro_export]
macro_rules! serial_println {
    () => ($crate::serial_print!("\n"));
    ($($arg:tt)*) => ($crate::serial_print!("{}\n", format_args!($($arg)*)));
}
