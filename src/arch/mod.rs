//! Kernel architecture backends (Phase 0 of the RISC-V port).
//!
//! The kernel is one crate; its arch code lives in one module per
//! target, selected by `#[cfg(target_arch)]`. The alternative — a
//! separate kernel crate per arch — doubles the kernel's maintenance
//! surface for no benefit at this scale; modules are enough until
//! the kernel gets much bigger (report §7).
//!
//! * `x86_64` — the code as it boots today (GDT, IDT, fast
//!   `syscall` entry, VGA, serial, paging, AHCI disk, userspace
//!   loader, framebuffer console): relocated into `arch/x86_64/`,
//!   not rewritten. `lib.rs` re-exports it at the crate root, so
//!   every existing `crate::interrupts::…` / `rustos_kernel::…`
//!   path keeps working.
//! * `riscv64` — the RISC-V backend: Phase 1 boot (OpenSBI
//!   `_start`, SBI DBCN console, DTB parse), Phase 2 traps
//!   (`stvec`, the trap entry, Sstc/SBI-TIME timer, PLIC driver,
//!   riscv context switch, heap, Sv39 identity map) and the
//!   scheduler-driven kernel tasks. Its syscalls are Phase 3.
//!
//! Three of its modules are pure enough to compile on the host too
//! (no CSR access, no riscv asm) — the trap frame + dispatcher
//! (`riscv64_frame`), the userspace address plan (`riscv64_layout`),
//! the PLIC register math (`riscv64_plic`), the timer deadline math
//! (`riscv64_timer`), and the per-pid user regions (`riscv64_regions`)
//! — so `cargo test` drives the same files the kernel runs, and a layout/offset/dispatch drift fails a host test instead of wedging a boot. The riscv64 module above is the
//! real home; these `#[path]` aliases are the host-test twins.

#[cfg(target_arch = "x86_64")]
pub mod x86_64;

#[cfg(target_arch = "riscv64")]
pub mod riscv64;

#[cfg(all(test, not(target_arch = "riscv64")))]
#[path = "riscv64/disk.rs"]
pub mod riscv64_disk;
#[cfg(all(test, not(target_arch = "riscv64")))]
#[path = "riscv64/gpu.rs"]
pub mod riscv64_gpu;
#[cfg(all(test, not(target_arch = "riscv64")))]
#[path = "riscv64/frame.rs"]
pub mod riscv64_frame;
#[cfg(all(test, not(target_arch = "riscv64")))]
#[path = "riscv64/input.rs"]
pub mod riscv64_input;
#[cfg(all(test, not(target_arch = "riscv64")))]
#[path = "riscv64/layout.rs"]
pub mod riscv64_layout;
#[cfg(all(test, not(target_arch = "riscv64")))]
#[path = "riscv64/net.rs"]
pub mod riscv64_net;
#[cfg(all(test, not(target_arch = "riscv64")))]
#[path = "riscv64/plic.rs"]
pub mod riscv64_plic;
#[cfg(all(test, not(target_arch = "riscv64")))]
#[path = "riscv64/regions.rs"]
pub mod riscv64_regions;
#[cfg(all(test, not(target_arch = "riscv64")))]
#[path = "riscv64/smp.rs"]
pub mod riscv64_smp;
#[cfg(all(test, not(target_arch = "riscv64")))]
#[path = "riscv64/timer.rs"]
pub mod riscv64_timer;
#[cfg(all(test, not(target_arch = "riscv64")))]
#[path = "riscv64/virtio_input.rs"]
pub mod riscv64_virtio_input;
