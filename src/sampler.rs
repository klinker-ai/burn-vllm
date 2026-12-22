//! Host-side token sampling (temperature / top-k / top-p) with a small xorshift RNG.

#[derive(Clone, Debug)]
pub struct Params {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for Params {
    /// Qwen3.5 recommended sampling (general.sampling.* in the GGUF).
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            seed: 0x5eed,
        }
    }
}

/// How the next token is chosen: the argmax, or the temperature/top-k/top-p distribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplingMode {
    Greedy,
    Sampled,
}

impl Params {
    /// Greedy decoding is selected by either zero (or negative) temperature or `top_k == 1`.
    /// The decode loop and `Sampler::sample` both read this one rule.
    pub fn mode(&self) -> SamplingMode {
        if self.temperature <= 0.0 || self.top_k == 1 {
            SamplingMode::Greedy
        } else {
            SamplingMode::Sampled
        }
    }
}

pub struct Sampler {
    p: Params,
    state: u64,
}

/// SplitMix64 finalizer: bijective bit mixing so small seeds produce
/// well-distributed first outputs. mix_seed(0) == 0, hence the caller's
/// `.max(1)` guard against the xorshift all-zero fixed point.
fn mix_seed(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

impl Sampler {
    pub fn new(p: Params) -> Self {
        // Mix the seed into the xorshift state: the first draw reads only the
        // state's high bits, which a raw small seed had barely propagated into
        // (over seeds 1..=100_000 the largest first draw was 5.8e-6), making
        // the first sampled token effectively greedy at any temperature.
        let state = mix_seed(p.seed.max(1));
        Self { p, state }
    }

    pub fn mode(&self) -> SamplingMode {
        self.p.mode()
    }

    fn next_f32(&mut self) -> f32 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        (self.state >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        let argmax = || crate::vec::backend().argmax(logits) as u32;
        if self.mode() == SamplingMode::Greedy {
            return argmax();
        }
        let k = if self.p.top_k == 0 {
            logits.len()
        } else {
            self.p.top_k.min(logits.len())
        };
        let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
        if k < idx.len() {
            idx.select_nth_unstable_by(k, |&a, &b| {
                logits[b as usize].total_cmp(&logits[a as usize])
            });
            idx.truncate(k);
        }
        idx.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
        let mx = logits[idx[0] as usize];
        let mut probs: Vec<f32> = idx
            .iter()
            .map(|&i| ((logits[i as usize] - mx) / self.p.temperature).exp())
            .collect();
        let sum: f32 = probs.iter().sum();
        probs.iter_mut().for_each(|p| *p /= sum);
        let mut cut = probs.len();
        let mut acc = 0.0;
        for (i, p) in probs.iter().enumerate() {
            acc += p;
            if acc >= self.p.top_p {
                cut = i + 1;
                break;
            }
        }
        let total: f32 = probs[..cut].iter().sum();
        let mut r = self.next_f32() * total;
        for i in 0..cut {
            r -= probs[i];
            if r <= 0.0 {
                return idx[i];
            }
        }
        idx[cut - 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_rule() {
        let base = Params::default();
        let mode = |temperature, top_k| {
            Params {
                temperature,
                top_k,
                ..base.clone()
            }
            .mode()
        };
        assert_eq!(mode(1.0, 1), SamplingMode::Greedy);
        assert_eq!(mode(0.0, 20), SamplingMode::Greedy);
        assert_eq!(mode(-0.5, 20), SamplingMode::Greedy);
        assert_eq!(mode(0.7, 20), SamplingMode::Sampled);
        assert_eq!(mode(1.0, 0), SamplingMode::Sampled);
    }

    #[test]
    fn greedy_sample_picks_argmax() {
        let p = Params {
            temperature: 0.0,
            ..Params::default()
        };
        assert_eq!(Sampler::new(p).sample(&[0.1, -1.0, 3.0, 2.0]), 2);
    }

    #[test]
    fn first_draw_is_unbiased_for_small_seeds() {
        // With the raw seed as the xorshift state, the first draw read only the
        // state's high bits, which a small seed had barely propagated into:
        // over seeds 1..=100_000 the largest first draw was 5.8e-6, making the
        // first sampled token effectively greedy at any temperature.
        let mut max_first = 0.0f32;
        for seed in 1..=100_000u64 {
            let mut s = Sampler::new(Params {
                seed,
                ..Params::default()
            });
            max_first = max_first.max(s.next_f32());
        }
        assert!(
            max_first > 0.9,
            "first draws still biased toward zero: max={max_first}"
        );
    }

    #[test]
    fn seed_mixing_is_deterministic() {
        assert_eq!(mix_seed(0), 0); // why Sampler::new guards with .max(1)
        assert_eq!(mix_seed(1), 0x5692161d100b05e5);
        assert_eq!(mix_seed(0x5eed), 0xa18f67d4db95243f);
        let mut s = Sampler::new(Params::default());
        assert!((s.next_f32() - 0.38796138).abs() < 1e-6);
    }
}
