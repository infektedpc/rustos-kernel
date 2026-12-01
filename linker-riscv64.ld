/* RISC-V kernel linker script (Phase 1 of the RISC-V port).
 *
 * OpenSBI jumps to `_start` at 0x80200000 — NOT 0x80000000
 * (OpenSBI itself occupies the bottom of RAM; a script that still
 * says 0x80000000 collides with it and nothing boots). The same
 * rule as the x86_64 programs holds here: `*(.text._start)` is
 * pinned first, so the entry point is the first thing in the
 * image.
 *
 * Layout: .text, .rodata, .data, .sdata (with __global_pointer$,
 * so `gp`-relative addressing has a base), .bss (with a 64 KiB
 * kernel stack reserved at its top: __stack_bottom..__stack_top).
 * The `_start` assembly clears __bss_start..__bss_end; the stack
 * sits *after* __bss_end and is NOT cleared — it does not need to
 * be, `sp` starts at __stack_top and the kernel never reads below
 * `sp` before writing.
 */

ENTRY(_start)

SECTIONS {
    . = 0x80200000;

    .text : {
        *(.text._start)
        *(.text .text.*)
    }

    .rodata : {
        *(.rodata .rodata.*)
        *(.srodata .srodata.*)
        *(.eh_frame .eh_frame.*)
    }

    .data : {
        *(.data .data.*)
    }

    .sdata : {
        /* gp points 0x800 into the small-data area, so +/-2 KiB
         * gp-relative offsets cover it. Defined even when .sdata
         * is empty: `_start` sets gp unconditionally. */
        __global_pointer$ = . + 0x800;
        *(.sdata .sdata.*)
    }

    .bss : {
        __bss_start = .;
        *(.bss .bss.*)
        *(.sbss .sbss.*)
        *(COMMON)
        . = ALIGN(8);
        __bss_end = .;
        . = ALIGN(16);
        __stack_bottom = .;
        . += 64K;
        __stack_top = .;
        /* Phase 8 (SMP): the secondary harts' stacks — one 32 KiB
         * slice per hart, `MAX_HARTS` of them, top-down from
         * __secondary_stacks_top (hart h takes the h-th slice
         * down; hart 0's slice is reserved but unused — the boot
         * hart runs on __stack_top). BSS, so no file growth, and
         * NOT cleared by `_start`'s BSS loop (which stops at
         * __bss_end, below here): a secondary hart must never
         * clear memory the boot hart is already using, and its
         * stack needs no clearing — `sp` starts at the slice top
         * and the kernel never reads below `sp` before writing. */
        . = ALIGN(16);
        __secondary_stacks_bottom = .;
        . += 8 * 32K;
        __secondary_stacks_top = .;
        /* Phase 5: the kernel heap — 16 MiB reserved after the stack,
         * owned by the kernel (see arch::riscv64::heap). The DTB
         * OpenSBI hands over lives at the top of RAM, far above
         * here, and the heap init runs after the DTB parse, so no
         * live data sits in this range. Not cleared by `_start`'s
         * BSS loop (which stops at __bss_end): the allocator writes
         * its own metadata on init. 16 MiB is Batch 15's shape:
         * the whole-partition disk cache (8 MiB RUSTFS) plus the
         * scheduler's task list + stacks + the embedded program
         * ELFs live here — and it is why the user slots moved up
         * 32 MiB in Phase 5 (see arch::riscv64::layout): a 16 MiB
         * heap ending near 0x818D7000 would have collided with the
         * old hello slot at 0x81000000. */
        . = ALIGN(4096);
        __heap_start = .;
        . += 16M;
        __heap_end = .;
    }

    /DISCARD/ : {
        *(.riscv.attributes)
        *(.comment)
        *(.note .note.*)
    }
}
