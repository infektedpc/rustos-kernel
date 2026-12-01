//! The x86_64 backend: the kernel as it boots today.
//!
//! These modules were `src/*.rs` before Phase 0; the move into
//! `arch/x86_64/` is a relocation, not a rewrite — no behaviour
//! changed, and `lib.rs` re-exports them at the crate root so every
//! existing path (`crate::interrupts::…`, `rustos_kernel::gdt`, …)
//! keeps working. The shared modules (`syscall`, `tasks`, `ipc`,
//! `fs`) call into this backend; the riscv64 backend (Phase 1–3)
//! will provide the same surface behind the HAL traits instead.

pub mod disk;
pub mod fast_syscall;
pub mod fbcon;
pub mod gdt;
pub mod interrupts;
pub mod memory;
pub mod serial;
pub mod userspace;
pub mod vga;
