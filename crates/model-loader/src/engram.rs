//! Engram conditional-memory hash bridge: row-id hashing, bucket scrambling,
//! causal cross-tokenizer suffix bridging, and shared-vocabulary matching.
//! Written from a behavior specification, not from reference source code.
//!
//! Provides:
//! - [`DEAD_TOKEN`] sentinel,
//! - [`shuffle_in_bucket`] — deterministic SplitMix64-style bucket scrambler,
//! - [`compute_engram_row_ids`] — rolling XOR-of-multiples N-gram row-id hash,
//! - [`CausalCrossTokenizerBridge`] — strictly causal UTF-8 byte-suffix bridge,
//! - [`match_shared_vocabulary`] — exact byte-identical shared-piece matching.
//!
//! # Arithmetic model
//!
//! All hash arithmetic is unsigned 64-bit (mod 2^64). Public inputs/outputs
//! are `i64`; every masked operation uses wrapping `u64` arithmetic, which is
//! bit-exact for any `i64` inputs (mod-2^64 is a ring homomorphism). The few
//! unmasked operations (e.g. the final `offset + (x % prime)`) use wrapping
//! `i64` addition; they are exact as long as the true mathematical result fits
//! in `i64`.
//!
//! # Domain
//!
//! **All inputs and all unmasked results must fit in `i64`.** Masked
//! arithmetic is computed mod 2^64 and is bit-exact for any `i64` inputs.
//! Behavior outside this domain — inputs or unmasked results with magnitude
//! >= 2^63 or beyond 64 bits, where arbitrary-precision ints would diverge
//! from wrapping `i64` arithmetic — is **unspecified**. Realistic donor values
//! (primes ~1.6e7, offsets < 2^29, multipliers < 2^47, token ids < 2^21) sit
//! far inside the domain. Do not rely on any particular behavior outside it.
//!
//! # Options structs
//!
//! Optional parameters with defaults are represented by options structs with
//! matching [`Default`] impls: [`ShuffleOptions`] (seed 42, slot 0, col 0) and
//! [`EngramOptions`] (ngram_size 4, heads_per_ngram 8, dead_current false,
//! shuffled false, shuffle_seed 42, slot 0).
//!
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt;

/// Sentinel for "no valid token".
pub const DEAD_TOKEN: i64 = -1;

/// 2^64 - 1; all hash arithmetic is masked to 64 bits. Module-private per spec.
const MASK64: u64 = 0xFFFF_FFFF_FFFF_FFFF;

/// Golden-ratio gamma constant for the shuffle salt mix.
const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// Mask an integer to its unsigned 64-bit pattern; for negative `x` this is
/// the two's-complement 64-bit pattern.
fn mask64(x: i64) -> u64 {
    (x as u64) & MASK64
}

/// Error type for the hash bridge operations.
///
/// `Display` renders as `"<ErrorType>: <message>"` (e.g.
/// `"ValueError: prime bucket size must be positive"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HashBridgeError {
    /// Invalid input: bad prime, bad list lengths, bad window size.
    ValueError(String),
    /// Window write out of range: `ngram_size == 0` with passing validations.
    IndexError(String),
    /// A zero `head_primes` entry on the modulo path.
    ZeroDivisionError(String),
}

impl HashBridgeError {
    /// The error kind name (`"ValueError"`, `"IndexError"`, `"ZeroDivisionError"`).
    pub fn error_type(&self) -> &'static str {
        match self {
            HashBridgeError::ValueError(_) => "ValueError",
            HashBridgeError::IndexError(_) => "IndexError",
            HashBridgeError::ZeroDivisionError(_) => "ZeroDivisionError",
        }
    }

    /// The exception message without the type prefix.
    pub fn message(&self) -> &str {
        match self {
            HashBridgeError::ValueError(m)
            | HashBridgeError::IndexError(m)
            | HashBridgeError::ZeroDivisionError(m) => m,
        }
    }
}

impl fmt::Display for HashBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.error_type(), self.message())
    }
}

impl std::error::Error for HashBridgeError {}

// ---------------------------------------------------------------------------
// 1. shuffle_in_bucket
// ---------------------------------------------------------------------------

/// Options for [`shuffle_in_bucket`]: seed, slot and column (defaults 42, 0, 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShuffleOptions {
    pub seed: i64,
    pub slot: i64,
    pub col: i64,
}

impl Default for ShuffleOptions {
    fn default() -> Self {
        Self {
            seed: 42,
            slot: 0,
            col: 0,
        }
    }
}

/// Deterministic SplitMix64-style scrambler mapping a row id into the bucket
/// `[offset, offset + prime)`.
///
/// # Errors
/// - `prime <= 0` -> `ValueError("prime bucket size must be positive")`.
///
/// Negative `row_id - offset` wraps mod 2^64 (two's complement) before use;
/// `seed` is masked to 64 bits; `slot` and `col` enter the salt unmasked (only
/// the final sum is masked) — all reproduced with wrapping `u64` arithmetic.
pub fn shuffle_in_bucket(
    row_id: i64,
    offset: i64,
    prime: i64,
    opts: ShuffleOptions,
) -> Result<i64, HashBridgeError> {
    if prime <= 0 {
        return Err(HashBridgeError::ValueError(
            "prime bucket size must be positive".to_string(),
        ));
    }
    // Step 2: r = (row_id - offset) & MASK64
    let r = mask64(row_id.wrapping_sub(offset));
    // Step 3: salt = ((seed & MASK64) * 64 + slot * 24 + col + 1) & MASK64
    let salt = mask64(opts.seed)
        .wrapping_mul(64)
        .wrapping_add(mask64(opts.slot).wrapping_mul(24))
        .wrapping_add(mask64(opts.col))
        .wrapping_add(1)
        & MASK64;
    // Step 4: x = (r + GAMMA * salt) & MASK64
    let mut x = r.wrapping_add(GAMMA.wrapping_mul(salt));
    // Step 5: SplitMix64 finalizer, each step masked to 64 bits.
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    // Step 6: return offset + (x % prime)
    Ok(offset.wrapping_add((x % (prime as u64)) as i64))
}

// ---------------------------------------------------------------------------
// 2. compute_engram_row_ids
// ---------------------------------------------------------------------------

/// Options for [`compute_engram_row_ids`] (defaults: ngram_size 4,
/// heads_per_ngram 8, dead_current false, shuffled false, shuffle_seed 42,
/// slot 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramOptions {
    pub ngram_size: i64,
    pub heads_per_ngram: i64,
    pub dead_current: bool,
    pub shuffled: bool,
    pub shuffle_seed: i64,
    pub slot: i64,
}

impl Default for EngramOptions {
    fn default() -> Self {
        Self {
            ngram_size: 4,
            heads_per_ngram: 8,
            dead_current: false,
            shuffled: false,
            shuffle_seed: 42,
            slot: 0,
        }
    }
}

/// Python-semantics modulo of a non-negative 64-bit `rolling` value by a
/// possibly-negative `prime`: the result takes the sign of the divisor (this is
/// CPython's `%` behavior for ints). `prime == 0` raises `ZeroDivisionError`.
fn py_mod(rolling: u64, prime: i64) -> Result<i64, HashBridgeError> {
    if prime == 0 {
        // CPython's wording for integer modulo by zero.
        return Err(HashBridgeError::ZeroDivisionError(
            "integer modulo by zero".to_string(),
        ));
    }
    if prime > 0 {
        Ok((rolling % (prime as u64)) as i64)
    } else {
        let p = (prime as i128).unsigned_abs();
        let r = (rolling as u128) % p;
        if r == 0 {
            Ok(0)
        } else {
            // Result lies in (-p, 0), which fits in i64 because p <= 2^63.
            Ok((r as i128 - p as i128) as i64)
        }
    }
}

/// Computes one "row id" per (N-gram order, head) column from a donor token
/// sequence, via a rolling XOR-of-multiples hash reduced modulo per-column
/// primes.
///
/// `n_cols = (ngram_size - 1) * heads_per_ngram`; the result has exactly
/// `n_cols` entries (column index `col = (order - 1) * heads_per_ngram + h`).
///
/// # Errors (in order)
/// 1. `multipliers.len() != ngram_size`
///    -> `ValueError("Expected {ngram_size} multipliers, got {len}")`.
/// 2. `head_offsets.len() != n_cols || head_primes.len() != n_cols`
///    -> `ValueError("Expected {n_cols} head offsets/primes")`.
/// 3. `ngram_size == 0` (only reachable when both validations pass, i.e.
///    `n_cols == 0` with empty lists)
///    -> `IndexError("list assignment index out of range")` at the initial
///    window write `toks[0] = ...`, deterministically for every donor content,
///    `dead_current` and `shuffled` value.
/// 4. A zero `head_primes[col]` -> `ZeroDivisionError` at the modulo
///    (fire before any shuffle check for that column).
/// 5. `shuffled == true` with a non-positive `head_primes[col]`
///    -> `ValueError` from [`shuffle_in_bucket`].
///
/// No `IndexError` is possible for any `ngram_size >= 1` with validations
/// passing.
#[allow(clippy::too_many_arguments)]
pub fn compute_engram_row_ids(
    donor_token_ids: &[i64],
    token_map: &[i64],
    pad_mapped: i64,
    multipliers: &[i64],
    head_offsets: &[i64],
    head_primes: &[i64],
    opts: EngramOptions,
) -> Result<Vec<i64>, HashBridgeError> {
    let ngram_size = opts.ngram_size;
    let heads = opts.heads_per_ngram;
    // n_cols = (ngram_size - 1) * heads_per_ngram. Computed in i128 so the
    // validation comparisons and the interpolated error message match
    // Python's arbitrary-precision arithmetic exactly (e.g. negative n_cols).
    let n_cols: i128 = (ngram_size as i128 - 1) * (heads as i128);

    // Validation 1: multiplier count (fires first, always).
    if (multipliers.len() as i128) != (ngram_size as i128) {
        return Err(HashBridgeError::ValueError(format!(
            "Expected {} multipliers, got {}",
            ngram_size,
            multipliers.len()
        )));
    }
    // Validation 2: head list lengths.
    if (head_offsets.len() as i128) != n_cols || (head_primes.len() as i128) != n_cols {
        return Err(HashBridgeError::ValueError(format!(
            "Expected {} head offsets/primes",
            n_cols
        )));
    }

    // Step B — causal token window. With ngram_size == 0 the window is empty
    // and the initial write `toks[0] = ...` is out of range. Negative
    // ngram_size always failed validation 1, so here
    // ngram_size >= 1 unless it is exactly 0.
    if ngram_size == 0 {
        return Err(HashBridgeError::IndexError(
            "list assignment index out of range".to_string(),
        ));
    }
    let ngram = ngram_size as usize;
    let n_ds = donor_token_ids.len() as i64;

    // Step A — token canonicalization: out-of-range donor ids are dead;
    // otherwise the mapped value is returned verbatim (a mapped -1 is itself
    // dead downstream; other negative mapped values pass through unchanged).
    let canonicalize = |tid: i64| -> i64 {
        if tid < 0 || tid >= (token_map.len() as i64) {
            DEAD_TOKEN
        } else {
            token_map[tid as usize]
        }
    };

    // `blocked` starts as `dead_current or (n_ds <= 0)` and is monotone.
    let mut blocked = opts.dead_current || n_ds <= 0;
    let mut toks: Vec<i64> = vec![0; ngram];

    // Newest token (shift 0): toks[0] is the most recent donor token.
    if blocked {
        toks[0] = pad_mapped;
    } else {
        let c = canonicalize(donor_token_ids[(n_ds - 1) as usize]);
        if c == DEAD_TOKEN {
            blocked = true;
            toks[0] = pad_mapped;
        } else {
            toks[0] = c;
        }
    }
    // Older shifts: deadness propagates from newer to older positions.
    for shift in 1..ngram {
        let idx = n_ds - 1 - shift as i64;
        let (dead, c) = if idx < 0 {
            (true, DEAD_TOKEN)
        } else {
            let c = canonicalize(donor_token_ids[idx as usize]);
            (c == DEAD_TOKEN, c)
        };
        if dead {
            blocked = true;
        }
        toks[shift] = if blocked { pad_mapped } else { c };
    }

    // Steps C+D — rolling XOR-of-multiples hash and per-column row ids.
    // Multipliers are masked to 64 bits (negative multipliers become their
    // two's-complement 64-bit pattern).
    let mults: Vec<u64> = multipliers.iter().map(|&m| mask64(m)).collect();
    let mut out: Vec<i64> = vec![0; head_offsets.len()];
    let mut rolling: u64 = mask64(toks[0]).wrapping_mul(mults[0]);
    for order in 1..ngram {
        let term = mask64(toks[order]).wrapping_mul(mults[order]);
        rolling ^= term; // XOR-accumulator, not a multiply chain.
        if heads <= 0 {
            continue; // per-head inner loop never executes
        }
        for h in 0..heads {
            // Validations guarantee col < n_cols == head_offsets.len().
            let col = ((order as i128 - 1) * (heads as i128) + h as i128) as usize;
            let prime = head_primes[col];
            let offset = head_offsets[col];
            // Base row id; `rolling` already includes toks[0..=order].
            let mut rid = py_mod(rolling, prime)?.wrapping_add(offset);
            if opts.shuffled {
                // The *unshuffled* rid is passed as row_id, so the
                // bucket-relative position fed in is `rolling % prime`.
                rid = shuffle_in_bucket(
                    rid,
                    offset,
                    prime,
                    ShuffleOptions {
                        seed: opts.shuffle_seed,
                        slot: opts.slot,
                        col: col as i64,
                    },
                )?;
            }
            out[col] = rid;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 3. CausalCrossTokenizerBridge
// ---------------------------------------------------------------------------

/// Strictly causal bridge: given a recipient-model token prefix and a
/// position, produces the donor-model token ids for the UTF-8 byte suffix
/// ending at that position, using only tokens at or before `pos`.
pub struct CausalCrossTokenizerBridge {
    /// Public per spec; validated `>= 1` at construction.
    pub window_tokens: i64,
    recipient_decode_piece: Box<dyn Fn(i64) -> Vec<u8>>,
    recipient_is_control: Box<dyn Fn(i64) -> bool>,
    donor_encode_utf8: Box<dyn Fn(&[u8]) -> Vec<i64>>,
}

impl fmt::Debug for CausalCrossTokenizerBridge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The stored callables are not inspectable; show the public attribute.
        f.debug_struct("CausalCrossTokenizerBridge")
            .field("window_tokens", &self.window_tokens)
            .finish_non_exhaustive()
    }
}

impl CausalCrossTokenizerBridge {
    /// Builds a bridge from the three tokenizer callables and the window size.
    ///
    /// # Errors
    /// - `window_tokens < 1` -> `ValueError("window_tokens must be >= 1")`.
    pub fn new(
        recipient_decode_piece: impl Fn(i64) -> Vec<u8> + 'static,
        recipient_is_control: impl Fn(i64) -> bool + 'static,
        donor_encode_utf8: impl Fn(&[u8]) -> Vec<i64> + 'static,
        window_tokens: i64,
    ) -> Result<Self, HashBridgeError> {
        if window_tokens < 1 {
            return Err(HashBridgeError::ValueError(
                "window_tokens must be >= 1".to_string(),
            ));
        }
        Ok(Self {
            window_tokens,
            recipient_decode_piece: Box::new(recipient_decode_piece),
            recipient_is_control: Box::new(recipient_is_control),
            donor_encode_utf8: Box::new(donor_encode_utf8),
        })
    }

    /// Returns `(is_dead, donor_ids)`. `is_dead` is `true`
    /// exactly when no donor ids could be produced. Only
    /// `recipient_prefix[..=pos]` is ever read (strictly causal).
    pub fn donor_suffix_ids(&self, recipient_prefix: &[i64], pos: i64) -> (bool, Vec<i64>) {
        let n = recipient_prefix.len() as i64;
        // 1. pos out of range.
        if pos < 0 || pos >= n {
            return (true, Vec::new());
        }
        // 2. The current token itself being a control token is dead.
        if (self.recipient_is_control)(recipient_prefix[pos as usize]) {
            return (true, Vec::new());
        }
        // 3. Candidate window start: at most `window_tokens` tokens incl. pos.
        let mut start = pos.saturating_sub(self.window_tokens - 1).max(0);
        // 4. Scan k from pos downward to start: the window begins just after
        //    the nearest control token at or before pos (control tokens
        //    themselves are excluded from the byte window).
        let mut k = pos;
        while k >= start {
            if (self.recipient_is_control)(recipient_prefix[k as usize]) {
                start = k + 1;
                break;
            }
            k -= 1;
        }
        // 5. Defensive guard (unreachable with deterministic callables).
        if start > pos {
            return (true, Vec::new());
        }
        // 6. Concatenate the decoded pieces in order.
        let mut raw: Vec<u8> = Vec::new();
        for k in start..=pos {
            raw.extend_from_slice(&(self.recipient_decode_piece)(recipient_prefix[k as usize]));
        }
        // 7. Empty byte window is dead.
        if raw.is_empty() {
            return (true, Vec::new());
        }
        // 8. Donor encoding of the exact byte string.
        (false, (self.donor_encode_utf8)(&raw))
    }
}

// ---------------------------------------------------------------------------
// 4. match_shared_vocabulary
// ---------------------------------------------------------------------------

/// A vocabulary piece: `(token_id, raw_bytes, is_control)`.
pub type VocabPiece = (i64, Vec<u8>, bool);

/// Finds exact byte-identical, non-control vocabulary pieces shared between a
/// donor and a recipient tokenizer.
///
/// Control pieces and empty byte strings are excluded; duplicate byte strings
/// within one vocabulary resolve to the first-listed token id; the result is
/// sorted by `(donor_id, recipient_id)`. Full sort-key ties (distinct byte
/// strings sharing both token ids) have no defined order; this implementation
/// breaks them deterministically by raw bytes — do not rely on any particular
/// order for such ties.
pub fn match_shared_vocabulary(
    donor_pieces: &[VocabPiece],
    recipient_pieces: &[VocabPiece],
) -> Vec<(i64, i64, Vec<u8>)> {
    fn first_occurrence(pieces: &[VocabPiece]) -> HashMap<Vec<u8>, i64> {
        let mut map = HashMap::new();
        for (id, raw, is_control) in pieces {
            if *is_control || raw.is_empty() {
                continue;
            }
            // First occurrence in iteration order wins.
            map.entry(raw.clone()).or_insert(*id);
        }
        map
    }
    let donor_first = first_occurrence(donor_pieces);
    let recip_first = first_occurrence(recipient_pieces);
    let mut shared: Vec<Vec<u8>> = donor_first
        .keys()
        .filter(|raw| recip_first.contains_key(*raw))
        .cloned()
        .collect();
    shared.sort_by(|a, b| {
        let ka = (donor_first[a], recip_first[a]);
        let kb = (donor_first[b], recip_first[b]);
        ka.cmp(&kb).then_with(|| a.cmp(b))
    });
    shared
        .into_iter()
        .map(|raw| (donor_first[&raw], recip_first[&raw], raw))
        .collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(ngram_size: i64, heads_per_ngram: i64) -> EngramOptions {
        EngramOptions {
            ngram_size,
            heads_per_ngram,
            ..EngramOptions::default()
        }
    }

    fn engram(
        donor: &[i64],
        token_map: &[i64],
        pad: i64,
        mults: &[i64],
        offsets: &[i64],
        primes: &[i64],
        o: EngramOptions,
    ) -> Result<Vec<i64>, HashBridgeError> {
        compute_engram_row_ids(donor, token_map, pad, mults, offsets, primes, o)
    }

    // -- 1. shuffle_in_bucket ------------------------------------------------

    #[test]
    fn shuffle_rejects_non_positive_prime() {
        for prime in [0, -1, -5, i64::MIN] {
            let err = shuffle_in_bucket(5, 100, prime, ShuffleOptions::default()).unwrap_err();
            assert_eq!(err.error_type(), "ValueError");
            assert_eq!(err.message(), "prime bucket size must be positive");
            assert_eq!(
                err.to_string(),
                "ValueError: prime bucket size must be positive"
            );
        }
    }

    #[test]
    fn shuffle_known_values() {
        // Known-answer values for the scrambler.
        let d = ShuffleOptions::default();
        assert_eq!(shuffle_in_bucket(5, 100, 7, d).unwrap(), 101);
        assert_eq!(shuffle_in_bucket(0, 0, 1, d).unwrap(), 0);
        assert_eq!(shuffle_in_bucket(-1, 0, 10, d).unwrap(), 0); // negative row_id wraps
        assert_eq!(shuffle_in_bucket(123, 1000, 97, d).unwrap(), 1079);
        assert_eq!(
            shuffle_in_bucket(
                123,
                1000,
                97,
                ShuffleOptions {
                    seed: 7,
                    slot: 3,
                    col: 2
                }
            )
            .unwrap(),
            1048
        );
        assert_eq!(
            shuffle_in_bucket(
                5,
                100,
                7,
                ShuffleOptions {
                    seed: 42,
                    slot: 0,
                    col: 1
                }
            )
            .unwrap(),
            106
        );
        assert_eq!(
            shuffle_in_bucket(
                5,
                100,
                7,
                ShuffleOptions {
                    seed: 42,
                    slot: 2,
                    col: 0
                }
            )
            .unwrap(),
            105
        );
        // seed is masked to 64 bits: -1 == 0xFFFF...F.
        assert_eq!(
            shuffle_in_bucket(
                5,
                100,
                7,
                ShuffleOptions {
                    seed: -1,
                    slot: 0,
                    col: 0
                }
            )
            .unwrap(),
            105
        );
    }

    #[test]
    fn shuffle_bucket_bounds_and_determinism() {
        let cases = [
            (0, 0, 1, 42, 0, 0),
            (5, 100, 7, 42, 0, 0),
            (-1, 0, 10, 42, 0, 0),
            (-100, 50, 3, 7, 1, 2),
            (123, 1000, 97, 42, 0, 0),
            (i64::MAX, -5, 13, -1, 4, 9),
            (i64::MIN, 0, 1000, 42, 0, 0),
        ];
        for (row_id, offset, prime, seed, slot, col) in cases {
            let o = ShuffleOptions { seed, slot, col };
            let a = shuffle_in_bucket(row_id, offset, prime, o).unwrap();
            let b = shuffle_in_bucket(row_id, offset, prime, o).unwrap();
            assert_eq!(a, b, "determinism");
            assert!(a >= offset && a < offset + prime, "bucket bounds: {}", a);
        }
    }

    // -- 2. compute_engram_row_ids: degenerate-dimension grid ----------------

    #[test]
    fn degenerate_grid_negative_ngram_size() {
        // ValueError at the multiplier-length check, always, before any hashing.
        let cases: Vec<(i64, i64, Vec<i64>, &str)> = vec![
            (-1, 0, vec![], "Expected -1 multipliers, got 0"),
            (-1, 3, vec![1, 2], "Expected -1 multipliers, got 2"),
            (-3, 2, vec![1], "Expected -3 multipliers, got 1"),
            (-3, 0, vec![7, 7, 7], "Expected -3 multipliers, got 3"),
        ];
        for (ngram, heads, mults, msg) in cases {
            let err = engram(
                &[1, 2, 3],
                &[9, 9, 9],
                0,
                &mults,
                &[],
                &[],
                opts(ngram, heads),
            )
            .unwrap_err();
            assert_eq!(
                err.error_type(),
                "ValueError",
                "ngram={} heads={}",
                ngram,
                heads
            );
            assert_eq!(err.message(), msg, "ngram={} heads={}", ngram, heads);
        }
    }

    #[test]
    fn degenerate_grid_ngram_zero_heads_zero_index_error() {
        // ngram_size=0, heads=0, n_cols=0: validations pass with empty lists,
        // then IndexError at the initial window write — deterministically for
        // every donor content, dead_current and shuffled value.
        for donor in [&[][..], &[1, 2, 3][..], &[0][..]] {
            for dead_current in [false, true] {
                for shuffled in [false, true] {
                    let o = EngramOptions {
                        ngram_size: 0,
                        heads_per_ngram: 0,
                        dead_current,
                        shuffled,
                        ..EngramOptions::default()
                    };
                    let err = engram(donor, &[5, 6], 7, &[], &[], &[], o).unwrap_err();
                    assert_eq!(err.error_type(), "IndexError");
                    assert_eq!(err.message(), "list assignment index out of range");
                    assert_eq!(
                        err.to_string(),
                        "IndexError: list assignment index out of range"
                    );
                }
            }
        }
    }

    #[test]
    fn degenerate_grid_ngram_zero_validation_order() {
        // Validations fire before the IndexError.
        // Non-empty multipliers -> multiplier ValueError first.
        let err = engram(&[1], &[1], 0, &[5], &[], &[], opts(0, 0)).unwrap_err();
        assert_eq!(err.error_type(), "ValueError");
        assert_eq!(err.message(), "Expected 0 multipliers, got 1");
        // Non-empty head lists -> head-list ValueError.
        let err = engram(&[1], &[1], 0, &[], &[1], &[2], opts(0, 0)).unwrap_err();
        assert_eq!(err.error_type(), "ValueError");
        assert_eq!(err.message(), "Expected 0 head offsets/primes");
    }

    #[test]
    fn degenerate_grid_ngram_zero_heads_positive() {
        // n_cols is negative -> head-list ValueError with the negative number
        // interpolated; never reaches the hash. Multiplier check fires first
        // if multipliers is non-empty.
        let err = engram(&[1], &[1], 0, &[], &[], &[], opts(0, 3)).unwrap_err();
        assert_eq!(err.error_type(), "ValueError");
        assert_eq!(err.message(), "Expected -3 head offsets/primes");
        let err = engram(&[1], &[1], 0, &[], &[], &[], opts(0, 1)).unwrap_err();
        assert_eq!(err.message(), "Expected -1 head offsets/primes");
        // Multiplier check first when multipliers is non-empty.
        let err = engram(&[1], &[1], 0, &[9], &[], &[], opts(0, 3)).unwrap_err();
        assert_eq!(err.message(), "Expected 0 multipliers, got 1");
    }

    #[test]
    fn degenerate_grid_ngram_one_returns_empty() {
        // n_cols == 0; window has one slot; both order loops empty; rolling is
        // computed and discarded. Requires len(multipliers)==1, empty head lists.
        for heads in [0, 1, 5] {
            let out = engram(&[1, 2, 3], &[9, 9, 9], 4, &[7], &[], &[], opts(1, heads)).unwrap();
            assert_eq!(out, Vec::<i64>::new(), "heads={}", heads);
        }
        // Validations still enforced.
        let err = engram(&[1], &[1], 0, &[], &[], &[], opts(1, 0)).unwrap_err();
        assert_eq!(err.message(), "Expected 1 multipliers, got 0");
        let err = engram(&[1], &[1], 0, &[7], &[1], &[2], opts(1, 0)).unwrap_err();
        assert_eq!(err.message(), "Expected 0 head offsets/primes");
        // dead_current / shuffled do not change the empty result.
        let o = EngramOptions {
            ngram_size: 1,
            heads_per_ngram: 2,
            dead_current: true,
            shuffled: true,
            ..EngramOptions::default()
        };
        assert_eq!(
            engram(&[1], &[1], 3, &[7], &[], &[], o).unwrap(),
            Vec::<i64>::new()
        );
    }

    #[test]
    fn degenerate_grid_heads_zero_returns_empty() {
        // ngram_size >= 2, heads_per_ngram == 0 -> n_cols == 0 -> [].
        let out = engram(
            &[1, 2, 3],
            &[9, 9, 9],
            4,
            &[1, 2, 3, 4],
            &[],
            &[],
            opts(4, 0),
        )
        .unwrap();
        assert_eq!(out, Vec::<i64>::new());
        let out = engram(&[1, 2], &[9, 9], 4, &[1, 2], &[], &[], opts(2, 0)).unwrap();
        assert_eq!(out, Vec::<i64>::new());
    }

    #[test]
    fn degenerate_grid_negative_heads() {
        // Follows from the general validation rule: n_cols negative ->
        // head-list ValueError.
        let err = engram(&[1, 2], &[9, 9], 0, &[1, 2], &[], &[], opts(2, -3)).unwrap_err();
        assert_eq!(err.error_type(), "ValueError");
        assert_eq!(err.message(), "Expected -3 head offsets/primes");
    }

    #[test]
    fn degenerate_grid_normal_operation() {
        // ngram_size >= 2, heads positive -> n_cols-element list.
        let out = engram(
            &[0, 1, 2],
            &[5, 6, 7],
            0,
            &[1, 2],
            &[0, 0, 0],
            &[5, 5, 5],
            opts(2, 3),
        )
        .unwrap();
        assert_eq!(out.len(), 3);
        for &v in &out {
            assert!((0..5).contains(&v));
        }
    }

    // -- 2b. dead-token propagation -------------------------------------------

    #[test]
    fn dead_token_newest_poisons_older_positions() {
        // token_map[2] == -1 (dead). Newest donor token is id 2 -> dead, so
        // the whole window becomes pad_mapped (deadness propagates newest ->
        // oldest). toks = [7,7,7,7]; rolling per order: 7, 7^7=0, 0^7=7, 7^7=0.
        let out = engram(
            &[0, 1, 3, 2],
            &[10, 11, -1, 13],
            7,
            &[1, 1, 1, 1],
            &[100, 200, 300],
            &[1000, 1000, 1000],
            opts(4, 1),
        )
        .unwrap();
        assert_eq!(out, vec![100, 207, 300]);
    }

    #[test]
    fn dead_token_older_keeps_newer_ids() {
        // Newest token (id 3 -> 13) is alive and keeps its mapped id; the
        // older dead token (id 2 -> -1) and everything older become pad.
        // toks = [13, 7]; rolling = 13^7 = 10; rid = 10 % 1000 + 100.
        let out = engram(
            &[2, 3],
            &[10, 11, -1, 13],
            7,
            &[1, 1],
            &[100],
            &[1000],
            opts(2, 1),
        )
        .unwrap();
        assert_eq!(out, vec![110]);
        // Contrast: both dead -> toks = [7,7] -> rolling = 0 -> rid = offset.
        let out = engram(
            &[2, 2],
            &[10, 11, -1, 13],
            7,
            &[1, 1],
            &[100],
            &[1000],
            opts(2, 1),
        )
        .unwrap();
        assert_eq!(out, vec![100]);
    }

    #[test]
    fn dead_token_out_of_range_and_negative_donor_ids() {
        // Negative newest donor id -> dead -> all pad: toks=[7,7], rolling=0.
        let out = engram(
            &[99, -5],
            &[10, 11, -1, 13],
            7,
            &[1, 1],
            &[50],
            &[13],
            opts(2, 1),
        )
        .unwrap();
        assert_eq!(out, vec![50]);
        // Out-of-range older donor id -> dead from that position outward:
        // toks=[11,7], rolling = 11^7 = 12, rid = 12 % 13 + 50.
        let out = engram(
            &[99, 1],
            &[10, 11, -1, 13],
            7,
            &[1, 1],
            &[50],
            &[13],
            opts(2, 1),
        )
        .unwrap();
        assert_eq!(out, vec![62]);
    }

    #[test]
    fn dead_token_dead_current_and_empty_sequence() {
        // dead_current=True -> every slot pad: toks=[5,5],
        // rolling = (5*2)^(5*3) = 10^15 = 5, rid = 5 % 97 + 1000.
        let o = EngramOptions {
            dead_current: true,
            ..opts(2, 1)
        };
        let out = engram(
            &[0, 1, 2, 3],
            &[10, 11, -1, 13],
            5,
            &[2, 3],
            &[1000],
            &[97],
            o,
        )
        .unwrap();
        assert_eq!(out, vec![1005]);
        // Empty donor sequence -> same all-pad window.
        let out = engram(
            &[],
            &[10, 11, -1, 13],
            5,
            &[2, 3],
            &[1000],
            &[97],
            opts(2, 1),
        )
        .unwrap();
        assert_eq!(out, vec![1005]);
    }

    #[test]
    fn dead_token_mapped_values_verbatim() {
        // A token_map entry of -5 (negative but != DEAD_TOKEN) passes through
        // unchanged: toks=[-5,-5]; rolling = (-5 * 1) ^ (-5 * 2) mod 2^64
        // = 0xFFFF...FB ^ 0xFFFF...F6 = 13; rid = 13 % 100 + 7.
        let out = engram(&[0, 0], &[-5], 0, &[1, 2], &[7], &[100], opts(2, 1)).unwrap();
        assert_eq!(out, vec![20]);
        // A token_map entry equal to -1 is itself treated as dead:
        // toks=[3,3] (pad), rolling = 3^3 = 0, rid = 0 % 9 + 42.
        let out = engram(&[0, 0], &[-1], 3, &[1, 1], &[42], &[9], opts(2, 1)).unwrap();
        assert_eq!(out, vec![42]);
    }

    // -- 2c. pad participation in the hash ------------------------------------

    #[test]
    fn pad_mapped_participates_in_hash() {
        // All-pad window (dead_current). pad=0 -> rolling stays 0 -> every rid
        // equals its offset (pad is not skipped, it is hashed as its value).
        let out = engram(
            &[],
            &[],
            0,
            &[1, 2, 3],
            &[10, 20, 30, 40],
            &[7, 7, 7, 7],
            EngramOptions {
                dead_current: true,
                ..opts(3, 2)
            },
        )
        .unwrap();
        assert_eq!(out, vec![10, 20, 30, 40]);
        // pad=1 -> toks=[1,1,1]; order1 rolling = 1^2 = 3 (cols 0,1),
        // order2 rolling = 3^3 = 0 (cols 2,3). Columns are grouped by order.
        let out = engram(
            &[],
            &[],
            1,
            &[1, 2, 3],
            &[10, 20, 30, 40],
            &[7, 7, 7, 7],
            EngramOptions {
                dead_current: true,
                ..opts(3, 2)
            },
        )
        .unwrap();
        assert_eq!(out, vec![13, 23, 30, 40]);
    }

    #[test]
    fn pad_value_changes_output() {
        // Same everything except pad_mapped: different pad -> different hash.
        let base = EngramOptions {
            dead_current: true,
            ..opts(2, 1)
        };
        let a = engram(&[], &[], 5, &[2, 3], &[1000], &[97], base).unwrap();
        let b = engram(&[], &[], 6, &[2, 3], &[1000], &[97], base).unwrap();
        assert_eq!(a, vec![1005]);
        assert_ne!(a, b);
    }

    // -- 2d. modulo / prime edge cases ----------------------------------------

    #[test]
    fn zero_prime_raises_zero_division() {
        // ZeroDivisionError at the modulo, on both shuffled and unshuffled
        // paths (the modulo happens before any shuffle call).
        for shuffled in [false, true] {
            let o = EngramOptions {
                shuffled,
                ..opts(2, 1)
            };
            let err = engram(&[0], &[1], 0, &[1, 1], &[0], &[0], o).unwrap_err();
            assert_eq!(err.error_type(), "ZeroDivisionError");
            assert_eq!(err.message(), "integer modulo by zero");
        }
    }

    #[test]
    fn negative_prime_python_mod_semantics() {
        // Unshuffled: Python `%` takes the sign of the divisor.
        // toks=[5,5], multipliers [1,0] -> rolling = 5^0 = 5; 5 % -3 == -1.
        let out = engram(
            &[],
            &[],
            5,
            &[1, 0],
            &[100],
            &[-3],
            EngramOptions {
                dead_current: true,
                ..opts(2, 1)
            },
        )
        .unwrap();
        assert_eq!(out, vec![99]);
        // 6 % -3 == 0 -> rid == offset.
        let out = engram(
            &[],
            &[],
            6,
            &[1, 0],
            &[100],
            &[-3],
            EngramOptions {
                dead_current: true,
                ..opts(2, 1)
            },
        )
        .unwrap();
        assert_eq!(out, vec![100]);
        // Shuffled: non-positive prime is rejected by shuffle_in_bucket.
        let o = EngramOptions {
            dead_current: true,
            shuffled: true,
            ..opts(2, 1)
        };
        let err = engram(&[], &[], 5, &[1, 0], &[100], &[-3], o).unwrap_err();
        assert_eq!(err.error_type(), "ValueError");
        assert_eq!(err.message(), "prime bucket size must be positive");
    }

    #[test]
    fn negative_multipliers_are_masked() {
        // multipliers[0] = -1 -> 0xFFFF...F. toks=[2,2]:
        // rolling = (2 * 0xFFFF...F) ^ (2 * 1) = 0xFFFF...FE ^ 2 = 0xFFFF...FC
        // = 18446744073709551612; % 1000 = 612; rid = 612 + 5.
        let out = engram(&[0, 0], &[2], 0, &[-1, 1], &[5], &[1000], opts(2, 1)).unwrap();
        assert_eq!(out, vec![617]);
    }

    // -- 2e. shuffled path / 24-column invariants ------------------------------

    #[test]
    fn shuffled_matches_known_values() {
        // Same all-pad window as pad_mapped_participates_in_hash (pad=1):
        // unshuffled [13, 23, 30, 40]; shuffled applies shuffle_in_bucket with
        // the unshuffled rid as row_id and col as the column index.
        let o = EngramOptions {
            dead_current: true,
            shuffled: true,
            ..opts(3, 2)
        };
        let out = engram(&[], &[], 1, &[1, 2, 3], &[10, 20, 30, 40], &[7, 7, 7, 7], o).unwrap();
        assert_eq!(out, vec![15, 20, 31, 46]);
        // Deterministic.
        let out2 = engram(&[], &[], 1, &[1, 2, 3], &[10, 20, 30, 40], &[7, 7, 7, 7], o).unwrap();
        assert_eq!(out, out2);
    }

    #[test]
    fn rolling_hash_and_shuffled_control_invariants() {
        // Usage shape: ngram_size=4, heads=8 -> 24
        // columns; every result (shuffled and unshuffled) lies within
        // [offset, offset+prime) per column; shuffled != unshuffled; results
        // are deterministic.
        let token_map = [3, 1, 4, 1, 5, 9, 2, 6];
        let donor = [0, 1, 2, 3, 4, 5, 6, 7];
        let mults = [11, 22, 33, 44];
        let offsets: Vec<i64> = (0..24).map(|i| 1000 + i * 7).collect();
        let primes: Vec<i64> = (0..24).map(|i| 101 + i * 2).collect();

        let unshuffled = engram(
            &donor,
            &token_map,
            77,
            &mults,
            &offsets,
            &primes,
            opts(4, 8),
        )
        .unwrap();
        assert_eq!(unshuffled.len(), 24);
        assert_eq!(
            unshuffled,
            vec![
                1009, 1014, 1019, 1024, 1029, 1145, 1152, 1159, 1149, 1152, 1155, 1158, 1161, 1164,
                1167, 1170, 1124, 1125, 1126, 1266, 1269, 1272, 1275, 1278
            ]
        );
        for col in 0..24 {
            assert!(
                unshuffled[col] >= offsets[col] && unshuffled[col] < offsets[col] + primes[col],
                "unshuffled col {} out of bucket",
                col
            );
        }

        let shuffled_opts = EngramOptions {
            shuffled: true,
            ..opts(4, 8)
        };
        let shuffled = engram(
            &donor,
            &token_map,
            77,
            &mults,
            &offsets,
            &primes,
            shuffled_opts,
        )
        .unwrap();
        assert_eq!(
            shuffled,
            vec![
                1012, 1075, 1028, 1023, 1041, 1114, 1044, 1118, 1083, 1163, 1155, 1155, 1199, 1174,
                1153, 1204, 1153, 1187, 1130, 1163, 1265, 1180, 1195, 1274
            ]
        );
        for col in 0..24 {
            assert!(
                shuffled[col] >= offsets[col] && shuffled[col] < offsets[col] + primes[col],
                "shuffled col {} out of bucket",
                col
            );
        }
        assert!(unshuffled.iter().zip(shuffled.iter()).any(|(a, b)| a != b));
        // Determinism.
        let again = engram(
            &donor,
            &token_map,
            77,
            &mults,
            &offsets,
            &primes,
            shuffled_opts,
        )
        .unwrap();
        assert_eq!(shuffled, again);
    }

    // -- 3. CausalCrossTokenizerBridge ----------------------------------------

    fn mini_bridge(window_tokens: i64) -> CausalCrossTokenizerBridge {
        // Tiny test tokenizer: id 0 = control, 1 -> b"a", 2 -> b"b",
        // 3 -> b"ab", 9 -> b"" (empty piece); donor encoder = byte ids.
        CausalCrossTokenizerBridge::new(
            |id| match id {
                1 => b"a".to_vec(),
                2 => b"b".to_vec(),
                3 => b"ab".to_vec(),
                _ => Vec::new(),
            },
            |id| id == 0,
            |bytes| bytes.iter().map(|&b| b as i64).collect(),
            window_tokens,
        )
        .unwrap()
    }

    #[test]
    fn bridge_rejects_bad_window_tokens() {
        for wt in [0, -1, -8] {
            let err =
                CausalCrossTokenizerBridge::new(|_| Vec::new(), |_| false, |_| Vec::new(), wt)
                    .unwrap_err();
            assert_eq!(err.error_type(), "ValueError");
            assert_eq!(err.message(), "window_tokens must be >= 1");
        }
    }

    #[test]
    fn bridge_window_tokens_is_public() {
        assert_eq!(mini_bridge(8).window_tokens, 8);
        assert_eq!(mini_bridge(3).window_tokens, 3);
    }

    #[test]
    fn bridge_pos_out_of_range_is_dead() {
        let b = mini_bridge(8);
        assert_eq!(b.donor_suffix_ids(&[1, 2], -1), (true, vec![]));
        assert_eq!(b.donor_suffix_ids(&[1, 2], 2), (true, vec![]));
        assert_eq!(b.donor_suffix_ids(&[], 0), (true, vec![]));
    }

    #[test]
    fn bridge_control_at_pos_is_dead() {
        let b = mini_bridge(8);
        assert_eq!(b.donor_suffix_ids(&[1, 0], 1), (true, vec![]));
        assert_eq!(b.donor_suffix_ids(&[0], 0), (true, vec![]));
    }

    #[test]
    fn bridge_control_truncates_window() {
        let b = mini_bridge(8);
        // Nearest control at or before pos is index 1 -> window starts at 2.
        assert_eq!(b.donor_suffix_ids(&[1, 0, 2], 2), (false, vec![98]));
        // Control exactly at the initial window start is excluded too
        // (window_tokens=2, pos=2 -> start=1; control at index 1).
        let b2 = mini_bridge(2);
        assert_eq!(b2.donor_suffix_ids(&[1, 0, 2], 2), (false, vec![98]));
        // A control *before* the window start is outside the scan range
        // (pos down to start) and does not truncate the window.
        assert_eq!(b2.donor_suffix_ids(&[0, 1, 2], 2), (false, vec![97, 98]));
    }

    #[test]
    fn bridge_window_tokens_bounds_window() {
        let b = mini_bridge(1);
        // window_tokens=1 -> only the token at pos itself.
        assert_eq!(b.donor_suffix_ids(&[1, 2], 1), (false, vec![98]));
        let b2 = mini_bridge(2);
        assert_eq!(b2.donor_suffix_ids(&[1, 2, 1], 2), (false, vec![98, 97]));
    }

    #[test]
    fn bridge_empty_byte_window_is_dead() {
        let b = mini_bridge(8);
        // id 9 decodes to empty bytes.
        assert_eq!(b.donor_suffix_ids(&[9], 0), (true, vec![]));
        assert_eq!(b.donor_suffix_ids(&[1, 9], 1), (false, vec![97]));
    }

    #[test]
    fn bridge_byte_equivalence() {
        // Two different recipient tokenizations decoding to identical bytes at
        // the same boundary yield identical donor ids.
        let b = mini_bridge(8);
        let via_two_pieces = b.donor_suffix_ids(&[1, 2], 1); // b"a" + b"b"
        let via_one_piece = b.donor_suffix_ids(&[3], 0); // b"ab"
        assert_eq!(via_two_pieces, (false, vec![97, 98]));
        assert_eq!(via_two_pieces, via_one_piece);
    }

    #[test]
    fn bridge_is_strictly_causal() {
        // Tokens after pos never influence the result.
        let b = mini_bridge(8);
        let a = b.donor_suffix_ids(&[1, 2, 0], 1);
        let c = b.donor_suffix_ids(&[1, 2, 2], 1);
        let d = b.donor_suffix_ids(&[1, 2, 9], 1);
        assert_eq!(a, (false, vec![97, 98]));
        assert_eq!(a, c);
        assert_eq!(a, d);
    }

    // -- 4. match_shared_vocabulary -------------------------------------------

    #[test]
    fn shared_vocab_basic_matching() {
        // Duplicate byte pieces resolve
        // to the first-listed id, control and unshared pieces are dropped,
        // output sorted by donor id.
        let donor: Vec<VocabPiece> = vec![
            (10, b" sequence".to_vec(), false),
            (11, b" sequence".to_vec(), false), // duplicate -> first (10) wins
            (12, b"<s>".to_vec(), true),        // control -> dropped
            (13, b"dnl".to_vec(), false),       // unshared
            (5, b"abc".to_vec(), false),
        ];
        let recipient: Vec<VocabPiece> = vec![
            (500, b" sequence".to_vec(), false),
            (501, b" sequence".to_vec(), false), // duplicate -> 500 wins
            (502, b"</s>".to_vec(), true),       // control -> dropped
            (503, b"up".to_vec(), false),        // unshared
            (900, b"abc".to_vec(), false),
            (504, b"".to_vec(), false), // empty -> excluded
        ];
        let out = match_shared_vocabulary(&donor, &recipient);
        assert_eq!(
            out,
            vec![(5, 900, b"abc".to_vec()), (10, 500, b" sequence".to_vec()),]
        );
    }

    #[test]
    fn shared_vocab_edge_cases() {
        assert_eq!(match_shared_vocabulary(&[], &[]), Vec::new());
        let donor: Vec<VocabPiece> = vec![(1, b"x".to_vec(), false)];
        let recipient: Vec<VocabPiece> = vec![(2, b"y".to_vec(), false)];
        assert_eq!(match_shared_vocabulary(&donor, &recipient), Vec::new());
        // Control-only and empty-only vocabularies share nothing.
        let donor: Vec<VocabPiece> = vec![(1, b"x".to_vec(), true), (2, b"".to_vec(), false)];
        let recipient: Vec<VocabPiece> = vec![(3, b"x".to_vec(), false)];
        assert_eq!(match_shared_vocabulary(&donor, &recipient), Vec::new());
        // Sorted by (donor_id, recipient_id), not by insertion order.
        let donor: Vec<VocabPiece> = vec![(7, b"b".to_vec(), false), (3, b"a".to_vec(), false)];
        let recipient: Vec<VocabPiece> =
            vec![(70, b"b".to_vec(), false), (30, b"a".to_vec(), false)];
        let out = match_shared_vocabulary(&donor, &recipient);
        assert_eq!(out, vec![(3, 30, b"a".to_vec()), (7, 70, b"b".to_vec())]);
    }
}
