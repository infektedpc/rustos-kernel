// Build script: embed the userspace programs (rustos-hello,
// rustos-sh, and rustos-init) into the kernel image.
//
// The kernel carries the programs as embedded ELFs (see
// `src/userspace.rs`): there is no filesystem or ramdisk to load
// them from at boot, so each ELF is baked into the kernel binary
// via `include_bytes!(concat!(env!("OUT_DIR"), "/hello"))` (and
// `/sh` for the shell, `/init` for init).
//
// The orchestrator builds rustos-hello, rustos-sh, and rustos-init
// before the kernel, so in the normal flow the ELFs are at
// `../rustos-hello/target/x86_64-unknown-none/debug/hello` (and
// the matching `../rustos-sh/.../sh` and
// `../rustos-init/.../init`) (release as a fallback). If one is
// not there yet (e.g. `cargo test` on a fresh checkout), an empty
// placeholder is written instead: the kernel still compiles and
// boots, but reports `MissingElf` and runs without that userspace
// program (see `src/userspace.rs`).

use std::path::{Path, PathBuf};

/// Copy one program ELF into `OUT_DIR` (or write an empty
/// placeholder when it was not built yet).
///
/// The lookup is target-aware: for `x86_64-unknown-none` the ELFs
/// live under `../{repo}/target/x86_64-unknown-none/`; for
/// `riscv64gc-unknown-none-elf` (Phase 1 of the RISC-V port) they
/// live under `../{repo}/target/riscv64gc-unknown-none-elf/` —
/// which does not exist yet (the riscv userspace programs are
/// Phase 3), so a riscv64 kernel build embeds empty placeholders
/// and boots without userspace programs, exactly as the x86_64
/// kernel does on a fresh checkout. Looking in the x86_64
/// directory for a riscv64 build would silently embed x86 code
/// into the riscv kernel — wrong, and invisible until the boot.
fn embed(out: &Path, name: &str, repo: &str, bin: &str) {
    let target = std::env::var("TARGET").unwrap_or_default();
    let triple = if target.starts_with("riscv64") {
        "riscv64gc-unknown-none-elf"
    } else {
        "x86_64-unknown-none"
    };
    let dest = out.join(name);
    for cand in [
        format!("../{repo}/target/{triple}/debug/{bin}"),
        format!("../{repo}/target/{triple}/release/{bin}"),
    ] {
        let p = PathBuf::from(&cand);
        if p.is_file() {
            std::fs::copy(&p, &dest).expect("copy userspace ELF into OUT_DIR");
            println!("cargo:rerun-if-changed={}", p.display());
            return;
        }
    }
    // No ELF yet: empty placeholder (see the header comment).
    std::fs::write(&dest, []).expect("write empty userspace placeholder");
    println!(
        "cargo:warning={repo} ELF not found (build it: cd ../{repo} && cargo build --target {triple}); kernel will boot without that userspace program"
    );
    println!(
        "cargo:rerun-if-changed=../{repo}/target/{triple}/debug/{bin}"
    );
}

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    embed(&out, "hello", "rustos-hello", "hello");
    embed(&out, "sh", "rustos-sh", "sh");
    embed(&out, "init", "rustos-init", "init");
    embed(&out, "compositor", "rustos-compositor", "compositor");
    embed(&out, "terminal", "rustos-terminal", "terminal");
}
