//! Reusable f32 scratch for the steady loop.
//!
//! One buffer per thread is taken for the duration of a stage and returned on
//! drop, so a stage that runs once per layer per ubatch does not allocate (and
//! does not re-fault its pages) after the first call. [`F32Arena::split`] hands
//! out several disjoint slices from one borrow, which is what a stage with a
//! handful of live temporaries needs.

use std::cell::RefCell;

thread_local! {
    static F32_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// A thread-local f32 buffer, returned to the thread on drop.
pub struct F32Arena(Vec<f32>);

impl F32Arena {
    pub fn take() -> Self {
        Self(F32_SCRATCH.with(|c| std::mem::take(&mut *c.borrow_mut())))
    }

    /// `lens.len()` disjoint zeroed slices, in order.
    pub fn split(&mut self, lens: &[usize]) -> Vec<&mut [f32]> {
        let total: usize = lens.iter().sum();
        if self.0.len() < total {
            self.0.resize(total, 0.0);
        }
        for v in &mut self.0[..total] {
            *v = 0.0;
        }
        let mut rest = &mut self.0[..total];
        let mut out = Vec::with_capacity(lens.len());
        for &len in lens {
            let (head, tail) = rest.split_at_mut(len);
            out.push(head);
            rest = tail;
        }
        out
    }
}

impl Drop for F32Arena {
    fn drop(&mut self) {
        F32_SCRATCH.with(|c| *c.borrow_mut() = std::mem::take(&mut self.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_slices_are_disjoint_and_reused() {
        let mut a = F32Arena::take();
        {
            let mut parts = a.split(&[3, 5]);
            parts[0].fill(1.0);
            parts[1].fill(2.0);
            assert_eq!(parts[0], [1.0; 3]);
            assert_eq!(parts[1], [2.0; 5]);
        }
        let parts = a.split(&[4]);
        assert_eq!(parts[0], [0.0; 4]);
    }
}
