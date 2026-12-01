//! Per-task user regions (Phase 9 of the RISC-V port): the
//! dispatcher-side half of per-process page tables.
//!
//! Before Phase 9 the loader registered every mapped user region
//! in one global list, and [`is_user_buffer`] accepted a pointer
//! that lay in ANY task's region — correct while every task's
//! pages lived in the one shared table, because the kernel could
//! (with `sstatus.SUM`) dereference any of them. With per-task
//! roots that check would be a lie with teeth: task A passing a
//! pointer into task B's region would validate, and the kernel's
//! dereference under A's table would fault in S-mode — a user
//! pointer halting the kernel, instead of the `-EFAULT` the
//! caller is owed.
//!
//! So the regions are keyed by pid now, and the check is against
//! the CURRENT task's regions only: a cross-task pointer is
//! `-EFAULT` before anything is dereferenced, and the per-task
//! table is the second line of defence (the fault that would
//! follow a missed check can only kill the faulting task, never
//! reach another task's memory).
//!
//! Pure — no CSR access, no asm, no allocation beyond the `Vec`s
//! — so this file is aliased into `arch` for host tests (see
//! `arch/mod.rs`), the way `layout.rs` and `frame.rs` are: the
//! per-pid rule is pinned on the host, and the riscv-only glue
//! (`userspace.rs`, which reads the current pid from the
//! scheduler) is three lines over it.

use alloc::vec::Vec;

/// The mapped user regions, keyed by the pid that owns them.
/// One entry per live user task; pids are never reused (the
/// kernel hands out `max + 1`), so an entry outlives its task
/// only as a leak, never as a wrong answer for another task —
/// the same no-reaper discipline as the task stacks.
#[derive(Debug, Default)]
pub struct UserRegions {
    entries: Vec<(u64, Vec<(u64, u64)>)>,
}

impl UserRegions {
    /// An empty table.
    pub const fn new() -> Self {
        Self { entries: Vec::new() }
    }

    /// Register one mapped region (page-rounded) for `pid`.
    pub fn register(&mut self, pid: u64, start: u64, end: u64) {
        match self.entries.iter_mut().find(|(p, _)| *p == pid) {
            Some((_, regions)) => regions.push((start, end)),
            None => self.entries.push((pid, alloc::vec![(start, end)])),
        }
    }

    /// Register all of `pid`'s regions at once (what the loader
    /// returns for a freshly loaded program).
    pub fn register_all(&mut self, pid: u64, regions: &[(u64, u64)]) {
        for (start, end) in regions {
            self.register(pid, *start, *end);
        }
    }

    /// True when `[ptr, ptr+len)` lies wholly inside one single
    /// region owned by `pid` — the same single-region rule the
    /// global list had (a buffer straddling two regions is not
    /// one region's buffer), now scoped to the owning task.
    /// Length 0 is always true; an overflow is false; an unknown
    /// pid has no regions, so any non-empty buffer is false.
    pub fn is_buffer(&self, pid: u64, ptr: u64, len: usize) -> bool {
        let Some((_, regions)) = self.entries.iter().find(|(p, _)| *p == pid) else {
            return len == 0;
        };
        buffer_in_regions(regions, ptr, len)
    }

    /// Every registered region, flattened (the diagnostic the
    /// loader used to print from the global list).
    pub fn all_regions(&self) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        for (_, regions) in &self.entries {
            out.extend_from_slice(regions);
        }
        out
    }
}

/// True when `[ptr, ptr+len)` lies wholly inside one single
/// region of `regions`. The pure core of the check, over a plain
/// slice — the shape the host tests pin without the pid table.
pub fn buffer_in_regions(regions: &[(u64, u64)], ptr: u64, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let end = match ptr.checked_add(len as u64) {
        Some(e) => e,
        None => return false,
    };
    regions
        .iter()
        .any(|(start, region_end)| ptr >= *start && end <= *region_end)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HELLO: (u64, u64) = (0x8300_0000, 0x83c1_0000);
    const SH: (u64, u64) = (0x8400_0000, 0x84c1_0000);

    #[test]
    fn buffer_rule_is_the_old_rule_over_one_task() {
        // The single-region rule, unchanged from the global list:
        // inside one region passes, straddling two fails, len 0
        // always passes, overflow fails.
        assert!(buffer_in_regions(&[HELLO], 0x8300_0000, 16));
        assert!(buffer_in_regions(&[HELLO], 0x83c0_ffff, 1));
        assert!(!buffer_in_regions(&[HELLO], 0x83c0_ffff, 2));
        assert!(buffer_in_regions(&[HELLO, SH], 0x8300_0000, 16));
        assert!(!buffer_in_regions(&[HELLO, SH], 0x83c0_ffff, 0x10001));
        assert!(buffer_in_regions(&[HELLO], 0xdead_0000, 0));
        assert!(!buffer_in_regions(&[HELLO], 0xdead_0000, 1));
        assert!(!buffer_in_regions(&[HELLO], u64::MAX, 2));
        assert!(!buffer_in_regions(&[], 0x8300_0000, 1));
    }

    #[test]
    fn regions_are_scoped_to_the_owning_pid() {
        // The Phase 9 rule: hello's buffer is hello's, sh's is
        // sh's — and neither task's check ever sees the other's
        // regions. This is the check that keeps a cross-task
        // pointer an `-EFAULT` instead of an S-mode fault.
        let mut table = UserRegions::new();
        table.register(3, HELLO.0, HELLO.1);
        table.register(4, SH.0, SH.1);
        // Each task's own region passes.
        assert!(table.is_buffer(3, 0x8300_1000, 16));
        assert!(table.is_buffer(4, 0x8400_1000, 16));
        // The other task's region fails — for BOTH tasks.
        assert!(!table.is_buffer(3, 0x8400_1000, 16));
        assert!(!table.is_buffer(4, 0x8300_1000, 16));
        // An unknown pid has nothing: only the empty buffer passes.
        assert!(!table.is_buffer(99, 0x8300_1000, 16));
        assert!(table.is_buffer(99, 0x8300_1000, 0));
        // The flattened diagnostic still lists every region.
        assert_eq!(table.all_regions(), alloc::vec![HELLO, SH]);
    }

    #[test]
    fn register_all_adds_every_region_for_the_pid() {
        let mut table = UserRegions::new();
        table.register_all(5, &[(0x8300_0000, 0x8340_0000), (0x83c0_0000, 0x83c1_0000)]);
        assert!(table.is_buffer(5, 0x8300_0000, 0x1000));
        assert!(table.is_buffer(5, 0x83c0_0000, 0x1000));
        assert!(!table.is_buffer(5, 0x8400_0000, 0x1000));
    }
}
