//! The riscv64 kernel `_start` and trap entry (Phases 1–2 of the
//! RISC-V port).
//!
//! This lives in the *binary* crate, not in the library's
//! `arch/riscv64` module, for one reason: the linker must
//! definitely pull the object that defines `_start` in. An object
//! in the binary crate is always linked; a `global_asm!` in the
//! library risks sitting in an unreferenced codegen unit that the
//! linker never pulls from the archive — and a kernel with no
//! `_start` is a kernel that never boots, with no error anywhere.
//! The same reason puts `riscv_trap_entry` here: `stvec` points at
//! it, so it must exist in the final ELF. The Rust side
//! (`riscv_kernel_main`, `riscv_trap_handler`) lives in the library
//! (`arch::riscv64::start`, `arch::riscv64::trap`); this file is
//! only the assembly that calls it.
//!
//! What `_start` does, in order:
//! 1. Saves the OpenSBI handoff: `a0` = hart id, `a1` = DTB
//!    pointer, into the callee-saved `s0`/`s1` — `mhartid` is
//!    M-mode-only, so this is the only chance S-mode ever gets to
//!    learn its hart id, and the BSS clear below would clobber
//!    nothing else that holds them.
//! 2. Tells boot from secondary by `a1`'s low bit (Phase 8, SMP):
//!    the boot hart's `a1` is the DTB pointer (8-byte aligned, low
//!    bit clear); a secondary hart's `a1` is the HSM opaque, the
//!    DTB pointer with the low bit set (`smp::secondary_opaque`).
//!    The test is registers-only — no memory read before the BSS
//!    clear, so it cannot misfire on un-cleared BSS. A secondary
//!    hart sets `tp` = hart id, takes its per-hart stack (32 KiB
//!    slice from `__secondary_stacks_top`), clears the marker bit
//!    to recover the DTB pointer, and calls `riscv_secondary_main`
//!    — it must NOT clear BSS (the boot hart already did, and the
//!    globals are live) and must NOT use the boot stack. A hart at
//!    or above `MAX_HARTS` (8) has no stack slice and parks in
//!    `wfi`.
//! 3. (Boot hart only.) Sets `gp` (`__global_pointer$`, from the
//!    linker script), `tp` = hart id, and `sp` (`__stack_top`,
//!    64 KiB in BSS) — the pointers every Rust function assumes
//!    are valid on entry.
//! 4. (Boot hart only.) Clears BSS (`__bss_start`..`__bss_end`,
//!    8-byte aligned by the linker script, so the `sd` loop covers
//!    it exactly).
//! 5. Restores the handoff into `a0`/`a1` and calls
//!    `riscv_kernel_main`, which never returns. If it ever did,
//!    park in `wfi`.
//!
//! What `riscv_trap_entry` does (Phase 2, the xv6 `sscratch`
//! discipline — see `arch::riscv64::frame` for the layout):
//! 1. `csrrw t0, sscratch, t0`: `t0` = the current task's trap
//!    frame, `sscratch` = the old `t0` (safe there — the entry
//!    restores it from the frame before returning).
//! 2. Save all 32 registers into the frame (every register except
//!    `t0`, whose old value sits in `sscratch` until step 3).
//! 3. `csrr t1, sscratch; sd t1, 40(t0)`: the old `t0` into its
//!    slot (`t1` is already saved, so it is safe as scratch).
//! 4. Save `sepc`/`sstatus`/`stval` into the frame.
//! 5. If the trap came from U-mode (`sstatus.SPP` == 0, Phase 3),
//!    switch `sp` to the task's kernel stack top (`kernel_sp` at
//!    frame+280): the Rust handler must never run on a
//!    user-controlled stack. A trap from S-mode keeps its stack —
//!    kernel tasks already run on their kernel stack.
//! 6. `csrw sscratch, t0`: restore `sscratch` to the frame pointer
//!    *before* calling the Rust handler — the Batch 12 lesson, one
//!    register over: no arch state is held across a call that can
//!    suspend the task (the scheduler, inside the handler).
//! 7. Call `riscv_trap_handler(frame)` (`a0` = the frame pointer).
//!    On return, `sscratch` may point at a *different* task's
//!    frame (this task was suspended and another ran) — so step 8
//!    re-reads it.
//! 8. `csrr t0, sscratch`: the frame pointer (this task's, again),
//!    restore all registers except `t0`, restore `sepc`/`sstatus`
//!    from the frame, restore `t0` last, `sret`. `stval` is not
//!    restored (informational only). For a U-mode task the
//!    restored `sp` is the user stack pointer — the kernel stack
//!    switch in step 5 is undone by the restore, not by a second
//!    switch.
//!
//! What `riscv_user_entry` does (Phase 3): the first `switch()` to
//! a user task `ret`s here (the stub's address is the task's `ra`,
//! in both the `Context` and the prepared kernel stack).
//! `sscratch` already holds the task's trap frame (`switch()`
//! loads it from the incoming `Context`); the stub reads `sepc` /
//! `sstatus` / `sp` out of the frame — the values
//! `add_user_task` pre-filled — writes `sepc`/`sstatus` back to
//! the CSRs, loads the user `sp`, and `sret`s into U-mode. The
//! frame's `sstatus` is `USER_ENTRY_SSTATUS` (SPP=U, SPIE=1,
//! SUM=1), so the first user instruction runs with interrupts
//! enabled and the kernel able to dereference validated user
//! buffers. `gp`/`tp` are not set here: the programs use neither
//! (verified on the hello ELF).

use core::arch::global_asm;

global_asm!(
    ".section .text._start, \"ax\"",
    ".globl _start",
    "_start:",
    "    mv s0, a0",
    "    mv s1, a1",
    // Secondary entry? a1's low bit is the marker (Phase 8):
    // the boot hart's a1 is the DTB pointer (low bit clear); a
    // secondary hart's a1 is the HSM opaque (DTB | 1). Registers
    // only — no memory read before the BSS clear.
    "    andi t2, a1, 1",
    "    bnez t2, secondary",
    "    la gp, __global_pointer$",
    "    mv tp, s0",
    "    la sp, __stack_top",
    "    la t0, __bss_start",
    "    la t1, __bss_end",
    "1:",
    "    beq t0, t1, 2f",
    "    sd zero, 0(t0)",
    "    addi t0, t0, 8",
    "    j 1b",
    "2:",
    "    mv a0, s0",
    "    mv a1, s1",
    "    call riscv_kernel_main",
    "3:",
    "    wfi",
    "    j 3b",
    // Secondary-hart entry (Phase 8): tp = hart id, per-hart
    // stack, no BSS clear, DTB pointer recovered from the opaque.
    "secondary:",
    // No stack slice at or above MAX_HARTS (8): park.
    "    li t2, 8",
    "    bgeu s0, t2, 4f",
    "    la gp, __global_pointer$",
    "    mv tp, s0",
    "    la sp, __secondary_stacks_top",
    "    li t2, 32768",
    "    mul t2, s0, t2",
    "    sub sp, sp, t2",
    "    andi s1, s1, -2",
    "    mv a0, s0",
    "    mv a1, s1",
    "    call riscv_secondary_main",
    "4:",
    "    wfi",
    "    j 4b",
);

// The trap entry (Phase 2): save all 32 registers into the
// `sscratch` trap frame, call the Rust handler, restore, `sret`.
// Offsets match `RiscvTrapFrame` (`arch::riscv64::frame`):
// `regs[i]` at `8*i`, `sepc` at 256, `sstatus` at 264, `stval`
// at 272.
global_asm!(
    ".section .text.riscv_trap_entry, \"ax\"",
    ".globl riscv_trap_entry",
    ".balign 4",
    "riscv_trap_entry:",
    // Swap t0 <-> sscratch: t0 = frame pointer, sscratch = old t0.
    "    csrrw t0, sscratch, t0",
    // Save every register except t0 (its old value is in sscratch
    // until the next step). x0 is hardwired zero — storing it is
    // harmless and keeps the layout uniform.
    "    sd x0, 0(t0)",
    "    sd ra, 8(t0)",
    "    sd sp, 16(t0)",
    "    sd gp, 24(t0)",
    "    sd tp, 32(t0)",
    "    sd t1, 48(t0)",
    "    sd t2, 56(t0)",
    "    sd s0, 64(t0)",
    "    sd s1, 72(t0)",
    "    sd a0, 80(t0)",
    "    sd a1, 88(t0)",
    "    sd a2, 96(t0)",
    "    sd a3, 104(t0)",
    "    sd a4, 112(t0)",
    "    sd a5, 120(t0)",
    "    sd a6, 128(t0)",
    "    sd a7, 136(t0)",
    "    sd s2, 144(t0)",
    "    sd s3, 152(t0)",
    "    sd s4, 160(t0)",
    "    sd s5, 168(t0)",
    "    sd s6, 176(t0)",
    "    sd s7, 184(t0)",
    "    sd s8, 192(t0)",
    "    sd s9, 200(t0)",
    "    sd s10, 208(t0)",
    "    sd s11, 216(t0)",
    "    sd t3, 224(t0)",
    "    sd t4, 232(t0)",
    "    sd t5, 240(t0)",
    "    sd t6, 248(t0)",
    // Old t0 (in sscratch) into its slot; t1 is already saved, so
    // it is safe as scratch here.
    "    csrr t1, sscratch",
    "    sd t1, 40(t0)",
    // sepc / sstatus / stval.
    "    csrr t1, sepc",
    "    sd t1, 256(t0)",
    "    csrr t1, sstatus",
    "    sd t1, 264(t0)",
    "    csrr t1, stval",
    "    sd t1, 272(t0)",
    // U-mode trap? Switch to the task's kernel stack before the
    // handler runs (Phase 3): the saved sstatus's SPP bit (bit 8)
    // is 0 for a U-mode trap, 1 for an S-mode one. The user sp is
    // already saved in the frame (16(t0)), and the return path
    // restores it — so this switch is undone by the restore, not
    // by a second switch. kernel_sp lives at frame+280 (see
    // RiscvTrapFrame). t1 is already saved, so it is safe as
    // scratch here.
    "    ld t1, 264(t0)",
    "    andi t1, t1, 0x100",
    "    bnez t1, 1f",
    "    ld sp, 280(t0)",
    "1:",
    // Restore sscratch = frame pointer BEFORE the handler call
    // (the Batch 12 lesson): the handler can suspend this task,
    // and sscratch must hold the frame while it does.
    "    csrw sscratch, t0",
    "    mv a0, t0",
    "    call riscv_trap_handler",
    // Return: re-read the frame pointer from sscratch — the switch
    // re-established it if this task was suspended.
    "    csrr t0, sscratch",
    "    ld ra, 8(t0)",
    "    ld sp, 16(t0)",
    "    ld gp, 24(t0)",
    "    ld tp, 32(t0)",
    "    ld t1, 48(t0)",
    "    ld t2, 56(t0)",
    "    ld s0, 64(t0)",
    "    ld s1, 72(t0)",
    "    ld a0, 80(t0)",
    "    ld a1, 88(t0)",
    "    ld a2, 96(t0)",
    "    ld a3, 104(t0)",
    "    ld a4, 112(t0)",
    "    ld a5, 120(t0)",
    "    ld a6, 128(t0)",
    "    ld a7, 136(t0)",
    "    ld s2, 144(t0)",
    "    ld s3, 152(t0)",
    "    ld s4, 160(t0)",
    "    ld s5, 168(t0)",
    "    ld s6, 176(t0)",
    "    ld s7, 184(t0)",
    "    ld s8, 192(t0)",
    "    ld s9, 200(t0)",
    "    ld s10, 208(t0)",
    "    ld s11, 216(t0)",
    "    ld t3, 224(t0)",
    "    ld t4, 232(t0)",
    "    ld t5, 240(t0)",
    "    ld t6, 248(t0)",
    // sepc / sstatus back (stval is informational, not restored).
    "    ld t1, 256(t0)",
    "    csrw sepc, t1",
    "    ld t1, 264(t0)",
    "    csrw sstatus, t1",
    // t0 last (it holds the frame pointer until now).
    "    ld t0, 40(t0)",
    "    sret",
);

// The user-entry stub (Phase 3): the first `switch()` to a user
// task `ret`s here. `sscratch` already holds the task's trap
// frame (`switch()` loads it from the incoming `Context`); the
// stub reads `sepc` / `sstatus` / `sp` out of the frame — the
// values `add_user_task` pre-filled — writes `sepc`/`sstatus`
// back to the CSRs, loads the user `sp`, and `sret`s into U-mode.
// Offsets match `RiscvTrapFrame`: `regs[2]` (sp) at 16, `sepc`
// at 256, `sstatus` at 264. `t0`/`t1` are scratch (the frame's
// saved `t0`/`t1` are restored from it by the trap entry on the
// way back, not here — this stub never returns to S-mode).
global_asm!(
    ".section .text.riscv_user_entry, \"ax\"",
    ".globl riscv_user_entry",
    ".balign 4",
    "riscv_user_entry:",
    // t0 = the task's trap frame (sscratch, set by switch()).
    "    csrr t0, sscratch",
    // sepc = the program entry, sstatus = SPP=U/SPIE=1/SUM=1.
    "    ld t1, 256(t0)",
    "    csrw sepc, t1",
    "    ld t1, 264(t0)",
    "    csrw sstatus, t1",
    // sp = the initial user stack pointer (regs[2]).
    "    ld sp, 16(t0)",
    "    sret",
);
