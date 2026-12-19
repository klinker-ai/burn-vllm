//! Static row partition for the barrier pool.
//!
//! A dispatch hands participant `p` one contiguous row range, so every
//! participant's output rows are disjoint and the assignment is deterministic
//! across runs (bit-exact reproducibility). Equal-cost rows split evenly; a
//! cost model partitions by cumulative work instead, for stages whose rows are
//! not equally expensive (an expert's down rows are `hidden` wide, its up rows
//! `latent` wide).

/// Widest pool the fixed-size partition supports.
pub const MAX_WIDTH: usize = 64;

/// Contiguous row ranges, one per participant, covering `0..len` exactly once.
#[derive(Debug, Clone, Copy)]
pub struct Partition {
    bounds: [usize; MAX_WIDTH + 1],
    participants: usize,
}

impl Partition {
    /// Split `len` equal-cost rows evenly: the first `len % p` participants take
    /// one extra row, so ranges differ by at most one row. Empty ranges are
    /// kept: every participant of a dispatch still gets a slot.
    pub fn equal(len: usize, participants: usize) -> Self {
        let participants = participants.clamp(1, MAX_WIDTH);
        let mut bounds = [0usize; MAX_WIDTH + 1];
        let base = len / participants;
        let rem = len % participants;
        let mut start = 0;
        for (p, bound) in bounds.iter_mut().enumerate().take(participants) {
            *bound = start;
            start += base + usize::from(p < rem);
        }
        bounds[participants] = len;
        Self {
            bounds,
            participants,
        }
    }

    pub fn range(&self, p: usize) -> std::ops::Range<usize> {
        debug_assert!(p < self.participants);
        self.bounds[p]..self.bounds[p + 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_ranges_cover_every_row_once() {
        for (len, p) in [(10, 3), (4096, 32), (1, 8), (0, 4), (33, 32), (7, 7)] {
            let part = Partition::equal(len, p);
            let mut seen = vec![0u32; len];
            for q in 0..p {
                for i in part.range(q) {
                    seen[i] += 1;
                }
            }
            assert!(seen.iter().all(|&s| s == 1), "len {len} p {p}");
        }
    }

    #[test]
    fn equal_ranges_differ_by_at_most_one_row() {
        let part = Partition::equal(100, 32);
        let lens: Vec<usize> = (0..32).map(|q| part.range(q).len()).collect();
        assert!(lens.iter().max().unwrap() - lens.iter().min().unwrap() <= 1);
        assert_eq!(lens.iter().sum::<usize>(), 100);
    }
}
