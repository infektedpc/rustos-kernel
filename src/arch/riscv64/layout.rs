//! The riscv64 userspace address plan (Phase 3 of the RISC-V
//! port): where the user programs live.
//!
//! Pure constants — no CSR access, no asm, no allocation — so this
//! file is aliased into `arch` for host tests (see `arch/mod.rs`):
//! the slot layout is pinned on the host, and the MMU carve-out
//! (`mmu::init_identity_map` skips these ranges) and the loader
//! (`userspace::load_user_program`) both read the same constants,
//! so the three cannot drift apart.
//!
//! ## Why not the x86 addresses
//!
//! The x86 slots (hello 0x400000, sh 0x800000, init 0xC00000) sit
//! in the low 1 GiB, which on QEMU `virt` is device MMIO space —
//! there is no RAM at physical 0x400000 to back a user page, and
//! the Sv39 identity map covers that range with supervisor-only
//! device megapages. The riscv slots sit in RAM instead, above
//! the kernel (which ends a few MiB past 0x80200000) and below the
//! DTB (which OpenSBI places at the top of RAM): hello
//! 0x83000000, sh 0x84000000, init 0x85000000, each slot 12 MiB +
//! 64 KiB wide with the same internal shape as the x86 slots — a
//! 4 MiB image region (code, then the 16 KiB stack at its top) and
//! a 64 KiB heap 12 MiB above the code base.
//!
//! The slots moved up 32 MiB in Phase 5 (they were 0x81000000 /
//! 0x82000000 / 0x83000000): the kernel heap grew from 1 MiB to
//! 16 MiB for the whole-partition disk cache (Batch 15's shape),
//! and a 16 MiB heap ending near 0x81897000 would have collided
//! with the old hello slot at 0x81000000. The new bases leave the
//! heap 24 MiB of headroom and keep the slots 16 MiB apart.
//!
//! ## The MMU carve-out
//!
//! `init_identity_map` maps RAM as 2 MiB supervisor-only
//! megapages — and a 4 KiB user page cannot be mapped where a
//! megapage leaf already sits (`Sv39Mapper::map` refuses with
//! `AlreadyMapped`). So the identity map SKIPS the megapages
//! overlapping [`USER_RANGES`] (28 of 256 for 512 MiB of RAM),
//! leaving those L1 entries invalid until the loader maps 4 KiB
//! user pages into them (U bit set, identity VA == PA — the pages
//! are real RAM). The kernel never touches those VAs except
//! through a user page (with `sstatus.SUM` set), so the holes are
//! invisible to it.

/// One userspace program's address layout (same shape as the x86
/// `UserLayout`: the loader and the region checks are the same
/// logic, one arch over).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UserLayout {
    /// Base of the code image (the ELF's link address).
    pub code_base: u64,
    /// End of the image region, also the initial stack top.
    pub image_end: u64,
    /// Top of the initial user stack (== `image_end`).
    pub stack_top: u64,
    /// Size of the user stack (16 KiB).
    pub stack_size: usize,
    /// Base of the program's heap region.
    pub heap_base: u64,
    /// Size of the heap region (64 KiB).
    pub heap_size: usize,
}

/// Size of a user stack (16 KiB, like x86).
pub const USER_STACK_SIZE: usize = 16 * 1024;
/// Size of a user heap (64 KiB, like x86).
pub const USER_HEAP_SIZE: usize = 64 * 1024;

/// hello's slot: code 0x83000000, stack top 0x83400000, heap
/// 0x83C00000–0x83C10000.
pub const HELLO_LAYOUT: UserLayout = UserLayout {
    code_base: 0x8300_0000,
    image_end: 0x8340_0000,
    stack_top: 0x8340_0000,
    stack_size: USER_STACK_SIZE,
    heap_base: 0x83C0_0000,
    heap_size: USER_HEAP_SIZE,
};

/// sh's slot: code 0x84000000, stack top 0x84400000, heap
/// 0x84C00000–0x84C10000.
pub const SH_LAYOUT: UserLayout = UserLayout {
    code_base: 0x8400_0000,
    image_end: 0x8440_0000,
    stack_top: 0x8440_0000,
    stack_size: USER_STACK_SIZE,
    heap_base: 0x84C0_0000,
    heap_size: USER_HEAP_SIZE,
};

/// init's slot: code 0x85000000, stack top 0x85400000, heap
/// 0x85C00000–0x85C10000.
pub const INIT_LAYOUT: UserLayout = UserLayout {
    code_base: 0x8500_0000,
    image_end: 0x8540_0000,
    stack_top: 0x8540_0000,
    stack_size: USER_STACK_SIZE,
    heap_base: 0x85C0_0000,
    heap_size: USER_HEAP_SIZE,
};

/// compositor's slot (Desktop Phase 2): code 0x86000000, stack
/// top 0x86400000, heap 0x86C00000–0x86C10000. The next 16 MiB
/// slot after init, same shape as the other three — the
/// compositor's staging buffer lives in its BSS (inside the 4
/// MiB image region), not on its 64 KiB heap.
pub const COMPOSITOR_LAYOUT: UserLayout = UserLayout {
    code_base: 0x8600_0000,
    image_end: 0x8640_0000,
    stack_top: 0x8640_0000,
    stack_size: USER_STACK_SIZE,
    heap_base: 0x86C0_0000,
    heap_size: USER_HEAP_SIZE,
};

/// terminal's slot (Desktop Phase 3): code 0x87000000, stack
/// top 0x87400000, heap 0x87C00000–0x87C10000. The next 16 MiB
/// slot after the compositor, same shape as the other four — the
/// terminal's 256x256 pixel buffer lives in its BSS (inside the
/// 4 MiB image region), not on its 64 KiB heap.
pub const TERMINAL_LAYOUT: UserLayout = UserLayout {
    code_base: 0x8700_0000,
    image_end: 0x8740_0000,
    stack_top: 0x8740_0000,
    stack_size: USER_STACK_SIZE,
    heap_base: 0x87C0_0000,
    heap_size: USER_HEAP_SIZE,
};

/// End of a layout's address space (heap base + heap size).
pub const fn address_space_end(layout: &UserLayout) -> u64 {
    layout.heap_base + layout.heap_size as u64
}

/// The five user address ranges, as (start, end) pairs — what
/// the MMU carve-out skips and what the region checks cover.
/// Each slot tiles exactly: code base to heap end, no gaps, no
/// overlap with the next slot's code base.
pub const USER_RANGES: [(u64, u64); 5] = [
    (HELLO_LAYOUT.code_base, address_space_end(&HELLO_LAYOUT)),
    (SH_LAYOUT.code_base, address_space_end(&SH_LAYOUT)),
    (INIT_LAYOUT.code_base, address_space_end(&INIT_LAYOUT)),
    (
        COMPOSITOR_LAYOUT.code_base,
        address_space_end(&COMPOSITOR_LAYOUT),
    ),
    (
        TERMINAL_LAYOUT.code_base,
        address_space_end(&TERMINAL_LAYOUT),
    ),
];

/// The initial user `sp`: `stack_top - 16` (riscv, not x86's
/// `- 24`). The RISC-V ABI wants `sp` 16-byte aligned at entry,
/// and the 16-byte `StartInfo` at `[sp]` fills the gap exactly —
/// no slack, no misalignment. The x86 `- 24` (8 mod 16) would
/// hand a program an `sp` the ABI forbids.
pub const START_INFO_OFFSET: u64 = 16;

/// True when the two layouts' image/stack/heap intervals overlap
/// (same check as the x86 `layouts_overlap`, over these fields).
pub const fn layouts_overlap(a: &UserLayout, b: &UserLayout) -> bool {
    let a_end = address_space_end(a);
    let b_end = address_space_end(b);
    a.code_base < b_end && b.code_base < a_end
}

/// True when `addr` lies inside a user range (code, stack, or
/// heap of any slot).
pub const fn in_user_range(addr: u64) -> bool {
    let mut i = 0;
    while i < USER_RANGES.len() {
        if addr >= USER_RANGES[i].0 && addr < USER_RANGES[i].1 {
            return true;
        }
        i += 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_do_not_overlap() {
        // Pairwise, like the x86 layout test: a program's pages
        // must never alias another program's.
        assert!(!layouts_overlap(&HELLO_LAYOUT, &SH_LAYOUT));
        assert!(!layouts_overlap(&HELLO_LAYOUT, &INIT_LAYOUT));
        assert!(!layouts_overlap(&HELLO_LAYOUT, &COMPOSITOR_LAYOUT));
        assert!(!layouts_overlap(&HELLO_LAYOUT, &TERMINAL_LAYOUT));
        assert!(!layouts_overlap(&SH_LAYOUT, &INIT_LAYOUT));
        assert!(!layouts_overlap(&SH_LAYOUT, &COMPOSITOR_LAYOUT));
        assert!(!layouts_overlap(&SH_LAYOUT, &TERMINAL_LAYOUT));
        assert!(!layouts_overlap(&INIT_LAYOUT, &COMPOSITOR_LAYOUT));
        assert!(!layouts_overlap(&INIT_LAYOUT, &TERMINAL_LAYOUT));
        assert!(!layouts_overlap(&COMPOSITOR_LAYOUT, &TERMINAL_LAYOUT));
        assert!(layouts_overlap(&HELLO_LAYOUT, &HELLO_LAYOUT));
    }

    #[test]
    fn slots_tile_ram_above_the_kernel() {
        // In RAM (0x80000000+), above the kernel image (which ends
        // a few MiB past 0x80200000) and below the DTB at the top
        // of RAM — and each slot is 12 MiB + 64 KiB wide (code
        // base to heap end), with the next slot's code base a
        // further ~4 MiB on (the slots are 16 MiB apart).
        for (i, (start, end)) in USER_RANGES.iter().enumerate() {
            assert!(*start >= 0x8300_0000, "slot {i} below the kernel");
            assert!(*end <= 0x8800_0000, "slot {i} too high");
            assert_eq!(end - start, 0xC1_0000, "slot {i} is not 12 MiB + 64 KiB");
        }
        assert_eq!(HELLO_LAYOUT.stack_top, HELLO_LAYOUT.image_end);
        assert_eq!(SH_LAYOUT.stack_top, SH_LAYOUT.image_end);
        assert_eq!(INIT_LAYOUT.stack_top, INIT_LAYOUT.image_end);
        assert_eq!(COMPOSITOR_LAYOUT.stack_top, COMPOSITOR_LAYOUT.image_end);
        assert_eq!(TERMINAL_LAYOUT.stack_top, TERMINAL_LAYOUT.image_end);
        assert_eq!(HELLO_LAYOUT.stack_size, USER_STACK_SIZE);
        assert_eq!(HELLO_LAYOUT.heap_size, USER_HEAP_SIZE);
    }

    #[test]
    fn user_ranges_cover_the_carve_out() {
        // Every address the loader can map (code, stack, heap of
        // any slot) is inside a user range, so the MMU carve-out
        // covers it — and a kernel address is not.
        assert!(in_user_range(0x8300_0000));
        assert!(in_user_range(0x8300_1000));
        assert!(in_user_range(0x833f_f000)); // hello stack
        assert!(in_user_range(0x83c0_0000)); // hello heap
        assert!(in_user_range(0x8400_0000));
        assert!(in_user_range(0x8500_0000));
        assert!(in_user_range(0x85c0_f000)); // init heap tail
        assert!(in_user_range(0x8600_0000)); // compositor code
        assert!(in_user_range(0x863f_f000)); // compositor stack
        assert!(in_user_range(0x86c0_f000)); // compositor heap tail
        assert!(!in_user_range(0x86c1_0000)); // compositor heap end
        assert!(in_user_range(0x8700_0000)); // terminal code
        assert!(in_user_range(0x873f_f000)); // terminal stack
        assert!(in_user_range(0x87c0_f000)); // terminal heap tail
        assert!(!in_user_range(0x87c1_0000)); // terminal heap end
        assert!(!in_user_range(0x82ff_ffff)); // below hello
        assert!(!in_user_range(0x83c1_0000)); // hello heap end
        assert!(!in_user_range(0x8020_0000)); // the kernel itself
        assert!(!in_user_range(0x1000_0000)); // UART0
    }

    #[test]
    fn megapage_spans_are_whole() {
        // Each slot starts on a 2 MiB boundary; its end (heap end)
        // is 64 KiB past a 2 MiB boundary, so the slot overlaps 7
        // whole megapages — 6 full ones plus the heap's partial
        // one — and the carve-out skips all 7 (see
        // `mmu::init_identity_map`). The count is exact: 35
        // megapages across the five slots.
        let mut total = 0u64;
        for (start, end) in USER_RANGES {
            assert_eq!(start % (2 * 1024 * 1024), 0);
            let end_rounded = end.div_ceil(2 * 1024 * 1024) * (2 * 1024 * 1024);
            assert_eq!((end_rounded - start) / (2 * 1024 * 1024), 7);
            total += 7;
        }
        assert_eq!(total, 35);
    }

    #[test]
    fn initial_sp_is_sixteen_aligned() {
        // stack_top - 16: the StartInfo sits exactly at [sp], and
        // sp is 16-aligned (the RISC-V ABI entry alignment) — not
        // x86's 8-mod-16.
        for layout in [HELLO_LAYOUT, SH_LAYOUT, INIT_LAYOUT, COMPOSITOR_LAYOUT, TERMINAL_LAYOUT] {
            let sp = layout.stack_top - START_INFO_OFFSET;
            assert_eq!(sp % 16, 0);
            assert_eq!(sp + 16, layout.stack_top);
        }
    }
}
