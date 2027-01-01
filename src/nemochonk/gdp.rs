//! GDP delta-product mixer (C3 owner): conv1d, softplus decay, beta and three
//! Householder factors, 24 QK heads x 128 / 24 V heads x 64, Mamba2 output gate.
//!
//! The public shape is frozen by `super`; C3 adds the weight fields and the
//! recurrence here. The numeric contract is `docs/kernel-specs.md` §7.4.
//!
//! Layout readings (no oracle exists for this model):
//! - key/value factors are stored head-major, factor-minor, `[h][i][:]`, which
//!   matches the documented `w_beta[3h + i]` row order;
//! - the recurrent state stores `S^T`, one independent row of `qk_dim` per
//!   `(value head, value index)`, so the three factors apply per row in
//!   ascending `i` and rows never read each other.

use anyhow::{Result, ensure};

use super::NemoConfig;

/// L2-normalization floor of the delta factors (`1e-6`, §7.4).
const DELTA_EPS: f32 = 1e-6;

/// GDP mixer weights for one block.
///
/// Shapes are relative to [`NemoConfig`]; `hh = gdp_householder`,
/// `nk = gdp_qk_heads`, `nh = gdp_v_heads`, `dk = gdp_qk_dim`, `dv = gdp_v_dim`.
/// The large projections are [`Rows4`] (four-row interleaved, a permutation of
/// row-major); the small ones are row-major `[rows, cols]`.
#[derive(Debug, Default, Clone)]
pub struct GdpW {
    /// `wq`: `[nk * dk, dim]`.
    pub wq: Proj,
    /// `wk`: `[hh * nk * dk, dim]`, factor `(h, i)` at rows `(h * hh + i) * dk`.
    pub wk: Proj,
    /// `wv`: `[hh * nh * dv, dim]`, factor `(h, i)` at rows `(h * hh + i) * dv`.
    pub wv: Proj,
    /// `q_conv1d`: `[nk * dk, kernel]`, channel `c` taps at `c * kernel`.
    pub conv_q: Vec<f32>,
    /// `k_conv1d`: `[hh * nk * dk, kernel]`.
    pub conv_k: Vec<f32>,
    /// `v_conv1d`: `[hh * nh * dv, kernel]`.
    pub conv_v: Vec<f32>,
    /// `w_decay`: `[nh, dim]`.
    pub w_decay: Vec<f32>,
    /// `A_log`: `[nh]`.
    pub a_log: Vec<f32>,
    /// `dt_bias`: `[nh]`.
    pub dt_bias: Vec<f32>,
    /// `w_beta`: `[hh * nh, dim]`, row `h * hh + i`.
    pub w_beta: Vec<f32>,
    /// `o_norm`: `[nh * dv]`.
    pub o_norm: Vec<f32>,
    /// `wo_gate`: `[nh * dv, dim]`.
    pub wo_gate: Proj,
    /// `wo`: `[dim, nh * dv]`.
    pub wo: Proj,
}

/// GDP recurrent state.
///
/// `ssm` is `[nh][dv][dk]` (see the module note on the `S^T` layout); `conv` is
/// the `kernel - 1` deep history of the three convolution streams,
/// concatenated `[q | k | v]` and oldest-first within each stream.
#[derive(Debug, Default, Clone)]
pub struct GdpState {
    /// Recurrent SSM state.
    pub ssm: Vec<f32>,
    /// Short-convolution ring buffer (kernel 4).
    pub conv: Vec<f32>,
}

/// One GDP mixer applied to `x` (`[dim]`), advancing `st`.
pub fn forward(cfg: &NemoConfig, w: &GdpW, x: &[f32], st: &mut GdpState) -> Result<Vec<f32>> {
    ensure!(cfg.dim > 0, "nemochonk: GDP needs a non-zero dim");
    ensure!(
        x.len() == cfg.dim,
        "nemochonk: GDP input has {} values, expected {}",
        x.len(),
        cfg.dim
    );
    // q, k, v and the gate all read the same activation: one dispatch.
    let [q, k, v, gate] = Proj::matvec_multi([&w.wq, &w.wk, &w.wv, &w.wo_gate], x);
    let mut o = forward_state(cfg, w, x, q, k, v, st)?;
    gate_and_norm(cfg, w, &mut o, &gate);
    Ok(w.wo.matvec(&o))
}

/// `T` independent GDP mixers over one shared state, in token order.
///
/// The per-token glue (convolution, decay/beta, head norms, output gate) is
/// independent across tokens and runs as flat pool dispatches over all `T`
/// tokens at once; only the delta-product recurrence is sequential in the
/// token dimension, and it runs as one dispatch: every participant owns a
/// block of state rows and walks the tokens in order, since a row's update
/// depends only on its own state and the per-token read-only vectors. Every
/// per-row operation keeps [`forward_state`]'s exact order.
pub fn forward_batch<const T: usize>(
    cfg: &NemoConfig,
    w: &GdpW,
    xs: &[&[f32]; T],
    st: &mut GdpState,
) -> Result<[Vec<f32>; T]> {
    let d = gdp_dims(cfg, w, st, cfg.dim)?;
    for x in xs {
        ensure!(
            x.len() == cfg.dim,
            "nemochonk: GDP input has {} values, expected {}",
            x.len(),
            cfg.dim
        );
    }
    let GdpDims {
        dim,
        nk,
        nh,
        dk,
        dv,
        hh,
        kernel,
        qw,
        kw,
        vw,
        ow,
        hist,
    } = d;

    // q, k, v and the gate all read the same activations: one dispatch.
    let [q, k, v, gates] = Proj::matvec_tokens_multi([&w.wq, &w.wk, &w.wv, &w.wo_gate], xs);

    let mut arena = crate::core::arena::F32Arena::take();
    let per = nh + hh * nh;
    let kh = hh * nk;
    let mut parts = arena.split(&[
        T * qw,                  // q conv output
        T * kw,                  // k conv output
        T * vw,                  // v conv output
        T * per,                 // decay then beta, token-major
        T * (kh + nk) * dk,      // khat then qhat, token-major
        (st.ssm.len() / dk) * T, // recurrence output, row-major transposed
        T * ow,                  // gated and normalized output, token-major
    ]);
    let os_flat = parts.pop().unwrap();
    let ot = parts.pop().unwrap();
    let kq = parts.pop().unwrap();
    let db = parts.pop().unwrap();
    let v_out = parts.pop().unwrap();
    let k_out = parts.pop().unwrap();
    let q_out = parts.pop().unwrap();

    // Convolution: every (token, channel) is independent given the history,
    // so the whole group runs as one dispatch per stream and the history is
    // advanced once at the end instead of once per token.
    crate::core::stage("gdp.conv", || {
        let (q_hist, rest) = st.conv.split_at_mut(hist * qw);
        let (k_hist, v_hist) = rest.split_at_mut(hist * kw);
        conv_batch::<T>(q_hist, &w.conv_q, &q, q_out, kernel);
        conv_batch::<T>(k_hist, &w.conv_k, &k, k_out, kernel);
        conv_batch::<T>(v_hist, &w.conv_v, &v, v_out, kernel);
    });

    // decay (nh per token) then beta (hh * nh per token): one flat task space.
    crate::core::stage("gdp.decay", || {
        crate::core::for_each_row_mut(db, |i, out| {
            let (t, r) = (i / per, i % per);
            if r < nh {
                let h = r;
                let z = dot(&w.w_decay[h * dim..(h + 1) * dim], xs[t]) + w.dt_bias[h];
                *out = (-(w.a_log[h].exp()) * softplus(z)).exp();
            } else {
                let r = r - nh;
                *out = sigmoid(dot(&w.w_beta[r * dim..(r + 1) * dim], xs[t]));
            }
        });
    });

    // Head norms: khat for every (token, factor), qhat for every (token, head).
    crate::core::stage("gdp.heads_norm", || {
        crate::core::for_each_chunk_mut(kq, dk, |g, out| {
            let (t, r) = (g / (kh + nk), g % (kh + nk));
            let src = if r < kh {
                &k_out[t * kw + r * dk..][..dk]
            } else {
                &q_out[t * qw + (r - kh) * dk..][..dk]
            };
            let n2: f32 = src.iter().map(|x| x * x).sum();
            let inv = 1.0 / (n2 + DELTA_EPS).sqrt();
            // The query read-out carries the dk^-1/2 scale (#127).
            let q_scale = if r < kh {
                1.0
            } else {
                (dk as f32).sqrt().recip()
            };
            for (o, &x) in out.iter_mut().zip(src) {
                *o = x * inv * q_scale;
            }
        });
    });

    // Recurrence: one dispatch, token loop inside a participant's row block.
    const ROWS: usize = 8;
    crate::core::stage("gdp.recur", || {
        let mut pairs: Vec<(&mut [f32], &mut [f32])> = st
            .ssm
            .chunks_mut(ROWS * dk)
            .zip(ot.chunks_mut(ROWS * T))
            .collect();
        crate::core::for_each_row_mut(&mut pairs, |g, (s8, o8)| {
            let rem = (s8.len() / dk).min(ROWS);
            let mut hs = [0usize; ROWS];
            let mut khs = [0usize; ROWS];
            let mut es = [0usize; ROWS];
            for r in 0..rem {
                let row = g * ROWS + r;
                hs[r] = row / dv;
                khs[r] = (row / dv) % nk;
                es[r] = row % dv;
            }
            for t in 0..T {
                for r in 0..rem {
                    let dcy = db[t * per + hs[r]];
                    for j in 0..dk {
                        s8[r * dk + j] *= dcy;
                    }
                }
                for i in 0..hh {
                    let mut a = [0.0f32; ROWS];
                    for j in 0..dk {
                        for r in 0..rem {
                            let kv = kq[(t * (kh + nk) + khs[r] * hh + i) * dk + j];
                            a[r] = s8[r * dk + j].mul_add(kv, a[r]);
                        }
                    }
                    let mut coeff = [0.0f32; ROWS];
                    for r in 0..rem {
                        let f = hs[r] * hh + i;
                        coeff[r] = db[t * per + nh + f] * (v_out[t * vw + f * dv + es[r]] - a[r]);
                    }
                    for j in 0..dk {
                        for r in 0..rem {
                            let kv = kq[(t * (kh + nk) + khs[r] * hh + i) * dk + j];
                            s8[r * dk + j] = kv.mul_add(coeff[r], s8[r * dk + j]);
                        }
                    }
                }
                for r in 0..rem {
                    let mut a = 0.0f32;
                    for j in 0..dk {
                        let qv = kq[(t * (kh + nk) + kh + khs[r]) * dk + j];
                        a = s8[r * dk + j].mul_add(qv, a);
                    }
                    o8[r * T + t] = a;
                }
            }
        });
    });

    // Output gate and per-head norm: the gate multiplies before the norm
    // statistic is taken (#127), then the norm and head weight apply.
    crate::core::stage("gdp.gate", || {
        crate::core::for_each_row_mut(ot, |idx, v| {
            *v *= silu(gates[idx % T][idx / T]);
        });
        crate::core::for_each_row_mut(os_flat, |idx, out| {
            let (t, he) = (idx / ow, idx % ow);
            let h = he / dv;
            let e = he % dv;
            let mut ss = 0.0f32;
            for e2 in 0..dv {
                let val = ot[(h * dv + e2) * T + t];
                ss += val * val;
            }
            let scale = 1.0 / (ss / dv as f32 + cfg.norm_eps).sqrt();
            *out = ot[(h * dv + e) * T + t] * scale * w.o_norm[h * dv + e];
        });
    });

    let refs: [&[f32]; T] = std::array::from_fn(|t| &os_flat[t * ow..(t + 1) * ow]);
    Ok(crate::core::stage("gdp.wo", || w.wo.matvec_tokens(&refs)))
}

/// Causal depthwise convolution of `T` tokens for one stream, written to the
/// flat `[T][width]` output; the history advances by `T` tokens once.
fn conv_batch<const T: usize>(
    hist: &mut [f32],
    w: &[f32],
    xs: &[Vec<f32>],
    out: &mut [f32],
    kernel: usize,
) {
    let width = xs[0].len();
    let taps = kernel - 1;
    // A chunk never spans two tokens.
    let chunk = if width % 128 == 0 { 128 } else { width };
    crate::core::for_each_chunk_mut(out, chunk, |g, block| {
        let base = g * chunk;
        let t = base / width;
        let c0 = base % width;
        for (j, o) in block.iter_mut().enumerate() {
            let c = c0 + j;
            let mut acc = 0.0f32;
            for tt in 0..taps {
                // hist[tt] is x_{t - taps + tt}: oldest first.
                let idx = t as isize + tt as isize - taps as isize;
                let val = if idx >= 0 {
                    xs[idx as usize][c]
                } else {
                    hist[(t + tt) * width + c]
                };
                acc = val.mul_add(w[c * kernel + tt], acc);
            }
            *o = silu(xs[t][c].mul_add(w[c * kernel + taps], acc));
        }
    });
    // hist[tt] = x_{T - taps + tt}; older entries shift down. Ascending tt is
    // safe in place: new[tt] reads old[T + tt] > tt, which is never written.
    for tt in 0..taps {
        let idx = T as isize - taps as isize + tt as isize;
        if idx >= 0 {
            hist[tt * width..(tt + 1) * width].copy_from_slice(&xs[idx as usize]);
        } else {
            hist.copy_within((T + tt) * width..(T + tt + 1) * width, tt * width);
        }
    }
}

/// Shapes of one GDP mixer, shared by the single-token and grouped paths.
struct GdpDims {
    dim: usize,
    nk: usize,
    nh: usize,
    dk: usize,
    dv: usize,
    hh: usize,
    kernel: usize,
    qw: usize,
    kw: usize,
    vw: usize,
    ow: usize,
    hist: usize,
}

/// Validates the GDP weights and state for an input of `x_len` values, sizing
/// the state buffers on first use.
fn gdp_dims(cfg: &NemoConfig, w: &GdpW, st: &mut GdpState, x_len: usize) -> Result<GdpDims> {
    let dim = cfg.dim;
    let nk = cfg.gdp_qk_heads;
    let nh = cfg.gdp_v_heads;
    let dk = cfg.gdp_qk_dim;
    let dv = cfg.gdp_v_dim;
    let hh = cfg.gdp_householder;
    let kernel = cfg.gdp_conv_kernel;
    ensure!(
        dim > 0 && nk > 0 && nh > 0 && dk > 0 && dv > 0 && hh > 0 && kernel > 0,
        "nemochonk: GDP needs non-zero dim, heads, head dims, householder and conv kernel"
    );
    ensure!(
        x_len == dim,
        "nemochonk: GDP input has {x_len} values, expected {dim}"
    );
    ensure!(
        nh % nk == 0,
        "nemochonk: GDP has {nh} value heads, not a multiple of {nk} qk heads"
    );

    let qw = nk * dk;
    let kw = hh * nk * dk;
    let vw = hh * nh * dv;
    let ow = nh * dv;

    expect_len("wq", w.wq.len(), qw * dim)?;
    expect_len("wk", w.wk.len(), kw * dim)?;
    expect_len("wv", w.wv.len(), vw * dim)?;
    expect_len("q_conv1d", w.conv_q.len(), qw * kernel)?;
    expect_len("k_conv1d", w.conv_k.len(), kw * kernel)?;
    expect_len("v_conv1d", w.conv_v.len(), vw * kernel)?;
    expect_len("w_decay", w.w_decay.len(), nh * dim)?;
    expect_len("A_log", w.a_log.len(), nh)?;
    expect_len("dt_bias", w.dt_bias.len(), nh)?;
    expect_len("w_beta", w.w_beta.len(), hh * nh * dim)?;
    expect_len("o_norm", w.o_norm.len(), ow)?;
    expect_len("wo_gate", w.wo_gate.len(), ow * dim)?;
    expect_len("wo", w.wo.len(), dim * ow)?;

    let ssm_len = nh * dv * dk;
    let hist = kernel - 1;
    let conv_len = hist * (qw + kw + vw);
    if st.ssm.is_empty() {
        st.ssm = vec![0.0; ssm_len];
    }
    if st.conv.is_empty() {
        st.conv = vec![0.0; conv_len];
    }
    ensure!(
        st.ssm.len() == ssm_len,
        "nemochonk: GDP ssm state has {} values, expected {ssm_len}",
        st.ssm.len()
    );
    ensure!(
        st.conv.len() == conv_len,
        "nemochonk: GDP conv state has {} values, expected {conv_len}",
        st.conv.len()
    );
    Ok(GdpDims {
        dim,
        nk,
        nh,
        dk,
        dv,
        hh,
        kernel,
        qw,
        kw,
        vw,
        ow,
        hist,
    })
}

/// The stateful half of a GDP mixer: convolution history, decay/beta and the
/// delta-product recurrence, from the projected q/k/v. Returns the value-mix
/// vector before the output gate.
fn forward_state(
    cfg: &NemoConfig,
    w: &GdpW,
    x: &[f32],
    q_raw: Vec<f32>,
    k_raw: Vec<f32>,
    v_raw: Vec<f32>,
    st: &mut GdpState,
) -> Result<Vec<f32>> {
    let d = gdp_dims(cfg, w, st, x.len())?;
    let GdpDims {
        dim,
        nk,
        nh,
        dk,
        dv,
        hh,
        kernel,
        qw,
        kw,
        vw,
        ow,
        hist,
    } = d;

    let (q, k, v) = crate::core::stage("gdp.conv", || {
        let (q_hist, rest) = st.conv.split_at_mut(hist * qw);
        let (k_hist, v_hist) = rest.split_at_mut(hist * kw);
        (
            conv_stream(q_hist, &w.conv_q, &q_raw, kernel),
            conv_stream(k_hist, &w.conv_k, &k_raw, kernel),
            conv_stream(v_hist, &w.conv_v, &v_raw, kernel),
        )
    });

    let decay: Vec<f32> = crate::core::stage("gdp.decay", || {
        // Rows are independent and keep their exact dot order, so dispatching
        // them is bit-identical to the sequential map.
        let mut out = vec![0.0f32; nh];
        crate::core::for_each_row_mut(&mut out, |h, o| {
            let z = dot(&w.w_decay[h * dim..(h + 1) * dim], x) + w.dt_bias[h];
            *o = (-(w.a_log[h].exp()) * softplus(z)).exp();
        });
        out
    });
    let beta: Vec<f32> = crate::core::stage("gdp.beta", || {
        let mut out = vec![0.0f32; hh * nh];
        crate::core::for_each_row_mut(&mut out, |r, o| {
            *o = sigmoid(dot(&w.w_beta[r * dim..(r + 1) * dim], x));
        });
        out
    });
    let (khat, qhat) = crate::core::stage("gdp.heads_norm", || {
        let khat: Vec<f32> = (0..hh * nk)
            .flat_map(|f| l2_normalize(&k[f * dk..(f + 1) * dk], DELTA_EPS))
            .collect();
        let q_scale = (dk as f32).sqrt().recip();
        let qhat: Vec<f32> = (0..nk)
            .flat_map(|h| l2_normalize(&q[h * dk..(h + 1) * dk], DELTA_EPS))
            .map(|v| v * q_scale)
            .collect();
        (khat, qhat)
    });

    // Every `(head, value index)` row is independent: decay, the three factors
    // in ascending order, then the query read-out. Eight rows run interleaved
    // so one row's fma latency is hidden by the other seven; each row keeps
    // its exact operation order, so the result is bit-identical.
    const ROWS: usize = 8;
    let mut o: Vec<f32> = vec![0.0; st.ssm.len() / dk];
    crate::core::stage("gdp.recur", || {
        let mut pairs: Vec<(&mut [f32], &mut [f32])> = st
            .ssm
            .chunks_mut(ROWS * dk)
            .zip(o.chunks_mut(ROWS))
            .collect();
        crate::core::for_each_row_mut(&mut pairs, |g, (s8, o8)| {
            let (s8, o8) = (&mut **s8, &mut **o8);
            if s8.len() < ROWS * dk {
                // Sub-tile tail (small test configs): one row at a time.
                for (r, out_r) in o8.iter_mut().enumerate() {
                    let s = &mut s8[r * dk..(r + 1) * dk];
                    let row = g * ROWS + r;
                    let h = row / dv;
                    let e = row % dv;
                    let kh = h % nk;
                    for sv in s.iter_mut() {
                        *sv *= decay[h];
                    }
                    for i in 0..hh {
                        let f = kh * hh + i;
                        delta_update_row(
                            s,
                            &khat[f * dk..(f + 1) * dk],
                            beta[h * hh + i],
                            v[(h * hh + i) * dv + e],
                        );
                    }
                    *out_r = dot(s, &qhat[kh * dk..(kh + 1) * dk]);
                }
                return;
            }
            let mut rest = s8;
            let (s0, rest) = rest.split_at_mut(dk);
            let (s1, rest) = rest.split_at_mut(dk);
            let (s2, rest) = rest.split_at_mut(dk);
            let (s3, rest) = rest.split_at_mut(dk);
            let (s4, rest) = rest.split_at_mut(dk);
            let (s5, rest) = rest.split_at_mut(dk);
            let (s6, rest) = rest.split_at_mut(dk);
            let (s7, _) = rest.split_at_mut(dk);
            let mut rows: [&mut [f32]; ROWS] = [s0, s1, s2, s3, s4, s5, s6, s7];
            let mut hs = [0usize; ROWS];
            let mut khs = [0usize; ROWS];
            let mut es = [0usize; ROWS];
            for r in 0..ROWS {
                let row = g * ROWS + r;
                hs[r] = row / dv;
                khs[r] = (row / dv) % nk;
                es[r] = row % dv;
            }
            for r in 0..ROWS {
                let dcy = decay[hs[r]];
                for sv in rows[r].iter_mut() {
                    *sv *= dcy;
                }
            }
            for i in 0..hh {
                let k: [&[f32]; ROWS] = std::array::from_fn(|r| {
                    let f = khs[r] * hh + i;
                    &khat[f * dk..(f + 1) * dk]
                });
                let mut a = [0.0f32; ROWS];
                for j in 0..dk {
                    for (r, ar) in a.iter_mut().enumerate() {
                        *ar = rows[r][j].mul_add(k[r][j], *ar);
                    }
                }
                let coeff: [f32; ROWS] = std::array::from_fn(|r| {
                    beta[hs[r] * hh + i] * (v[(hs[r] * hh + i) * dv + es[r]] - a[r])
                });
                for j in 0..dk {
                    for (r, row) in rows.iter_mut().enumerate() {
                        row[j] = k[r][j].mul_add(coeff[r], row[j]);
                    }
                }
            }
            let q: [&[f32]; ROWS] = std::array::from_fn(|r| &qhat[khs[r] * dk..(khs[r] + 1) * dk]);
            let mut a = [0.0f32; ROWS];
            for j in 0..dk {
                for (r, ar) in a.iter_mut().enumerate() {
                    *ar = rows[r][j].mul_add(q[r][j], *ar);
                }
            }
            o8.copy_from_slice(&a);
        });
    });
    Ok(o)
}

/// The output half of a GDP mixer: SiLU gate, then per-head RMS norm and
/// head weight — gate first, since it changes the norm statistic.
fn gate_and_norm(cfg: &NemoConfig, w: &GdpW, o: &mut [f32], gate: &[f32]) {
    let nh = cfg.gdp_v_heads;
    let dv = cfg.gdp_v_dim;
    for (v, g) in o.iter_mut().zip(gate) {
        *v *= silu(*g);
    }
    let eps = cfg.norm_eps;
    for h in 0..nh {
        let row = &mut o[h * dv..(h + 1) * dv];
        let scale = rms_scale(row, eps);
        for (v, n) in row.iter_mut().zip(&w.o_norm[h * dv..(h + 1) * dv]) {
            *v = *v * scale * n;
        }
    }
}

/// One generalized Householder factor on a state row:
/// `row <- row (I - beta k k^T) + beta v k^T = row + beta (v - row . k) k`.
#[inline]
fn delta_update_row(row: &mut [f32], khat: &[f32], beta: f32, v: f32) {
    let coeff = beta * (v - dot(row, khat));
    for (r, k) in row.iter_mut().zip(khat) {
        *r = k.mul_add(coeff, *r);
    }
}

/// Causal depthwise convolution (kernel `kernel`) followed by SiLU, updating
/// the oldest-first history.
fn conv_stream(hist: &mut [f32], w: &[f32], x: &[f32], kernel: usize) -> Vec<f32> {
    let width = x.len();
    let taps = kernel - 1;
    let mut out = vec![0.0f32; width];
    // Tap-outer loop: each channel still accumulates its taps in ascending
    // order (bit-identical), but the loads are unit-stride instead of
    // striding `width` apart, so the hardware prefetcher can cover them.
    for t in 0..taps {
        for c in 0..width {
            out[c] = hist[t * width + c].mul_add(w[c * kernel + t], out[c]);
        }
    }
    for c in 0..width {
        out[c] = x[c].mul_add(w[c * kernel + taps], out[c]);
        out[c] = silu(out[c]);
    }
    if taps > 0 {
        hist.copy_within(width.., 0);
        hist[(taps - 1) * width..].copy_from_slice(x);
    }
    out
}

/// Four-row-interleaved f32 matrix.
///
/// Element `(4g + r, j)` lives at `data[(g * cols + j) * 4 + r]`: the four rows
/// of a group are one NEON lane vector, so a dot runs four rows per FMA while
/// every row keeps its own ascending accumulator. Rows past the end are zero
/// padded. It is a pure permutation of a row-major matrix.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Rows4 {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Rows4 {
    /// Interleaves a row-major `[rows, cols]` matrix.
    pub fn from_rows(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(
            data.len(),
            rows * cols,
            "nemochonk: Rows4 needs rows * cols values"
        );
        let groups = rows.div_ceil(4);
        let mut out = vec![0.0f32; groups * cols * 4];
        for r in 0..rows {
            for j in 0..cols {
                out[((r / 4) * cols + j) * 4 + r % 4] = data[r * cols + j];
            }
        }
        Self {
            rows,
            cols,
            data: out,
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0 || self.cols == 0
    }

    pub fn fill(&mut self, v: f32) {
        self.data.fill(v);
    }

    /// Row-major copy (reference and tests).
    pub fn to_rows(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            for j in 0..self.cols {
                out[r * self.cols + j] = self.data[((r / 4) * self.cols + j) * 4 + r % 4];
            }
        }
        out
    }

    fn group(&self, g: usize) -> &[f32] {
        &self.data[g * self.cols * 4..][..self.cols * 4]
    }
}

/// How a packed projection is dotted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedMode {
    /// Quantized-activation kernels (`NEMO_PACKED=1`): fast, approximate.
    Q8,
    /// Dequantize each row on the fly, then the exact ascending dot
    /// (`NEMO_PACKED=exact`): bit-identical to the f32 path.
    Exact,
}

/// Whether dense projections stay in their GGUF block encoding, and how they
/// are dotted. Default is `Exact` (bit-identical to the f32 path, fewer
/// streamed bytes); `NEMO_PACKED=0`/`off` keeps the f32 path, `1` selects the
/// approximate Q8 kernels.
pub fn packed_mode() -> Option<PackedMode> {
    static MODE: std::sync::OnceLock<Option<PackedMode>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("NEMO_PACKED").as_deref() {
        Ok("1") => Some(PackedMode::Q8),
        Ok("0") | Ok("off") => None,
        _ => Some(PackedMode::Exact),
    })
}

pub fn packed_enabled() -> bool {
    packed_mode().is_some()
}

/// Which dense projection families stay packed, from `NEMO_PACKED_SCOPE`:
/// `gdp`, `attn` (GDP + attention) or `ffn`/`all` (GDP + attention + dense
/// FFN and shared expert). Default is `all`. The dense FFN and shared expert
/// only pack in `Q8` mode (the loader gates them on it), so `Exact` packs
/// GDP + attention either way.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PackedScope {
    pub gdp: bool,
    pub attn: bool,
    pub ffn: bool,
}

/// Whether packed rows use the Q8_K activation kernels
/// (`NEMO_PACKED_Q8K=1`): one weight row decoded once for every token of a
/// group instead of one quantized dot per token.
pub fn packed_q8k() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NEMO_PACKED_Q8K").as_deref() == Ok("1"))
}

/// Whether a GGML type has a Q8_K multi-token row kernel here.
pub(crate) fn has_q8k_kernel(ty: crate::quant::GgmlType) -> bool {
    matches!(
        ty,
        crate::quant::GgmlType::Q4K | crate::quant::GgmlType::Q5K | crate::quant::GgmlType::Q6K
    )
}

/// One K-quant weight row against `n` token-major Q8_K activation runs.
pub(crate) fn kquant_row_multi(
    ty: crate::quant::GgmlType,
    row: &[u8],
    q: &[crate::q8k::Q8K],
    n: usize,
    out: &mut [f32],
    scratch: &mut [f32],
) {
    let r = match ty {
        crate::quant::GgmlType::Q4K => crate::q8k::dot_q4_k_q8_k_row_multi(row, q, n, out, scratch),
        crate::quant::GgmlType::Q5K => crate::q8k::dot_q5_k_q8_k_row_multi(row, q, n, out, scratch),
        crate::quant::GgmlType::Q6K => crate::q8k::dot_q6_k_q8_k_row_multi(row, q, n, out, scratch),
        _ => unreachable!("no Q8_K row kernel for this type"),
    };
    r.expect("K-quant multi row");
}

/// Token-major Q8_K blocks of a group of activations, or `None` when the Q8_K
/// kernels are off.
pub(crate) fn q8k_blocks<const T: usize>(xs: &[&[f32]; T]) -> Option<Vec<crate::q8k::Q8K>> {
    if !packed_q8k() {
        return None;
    }
    let flat: Vec<f32> = xs.iter().flat_map(|x| x.iter().copied()).collect();
    Some(crate::q8k::quantize_q8_k_blocks(&flat).expect("K-quant row width"))
}

pub fn packed_scope() -> PackedScope {
    static SCOPE: std::sync::OnceLock<PackedScope> = std::sync::OnceLock::new();
    *SCOPE.get_or_init(|| {
        if packed_mode().is_none() {
            return PackedScope::default();
        }
        match std::env::var("NEMO_PACKED_SCOPE").as_deref() {
            Ok("gdp") => PackedScope {
                gdp: true,
                attn: false,
                ffn: false,
            },
            Ok("attn") => PackedScope {
                gdp: true,
                attn: true,
                ffn: false,
            },
            _ => PackedScope {
                gdp: true,
                attn: true,
                ffn: true,
            },
        }
    })
}

/// One large GDP projection: exact f32 rows, or the checkpoint's packed GGML
/// blocks.
#[derive(Debug, Clone, PartialEq)]
pub enum Proj {
    F32(Rows4),
    Packed(PackedW),
}

impl Default for Proj {
    fn default() -> Self {
        Self::F32(Rows4::default())
    }
}

/// A dense projection kept in its GGML block encoding, with the activation
/// quantized per call.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedW {
    ty: crate::quant::GgmlType,
    data: Vec<u8>,
    rows: usize,
    cols: usize,
    mode: PackedMode,
}

impl PackedW {
    pub fn new(
        ty: crate::quant::GgmlType,
        data: Vec<u8>,
        rows: usize,
        cols: usize,
        mode: PackedMode,
    ) -> Self {
        Self {
            ty,
            data,
            rows,
            cols,
            mode,
        }
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn cols(&self) -> usize {
        self.cols
    }

    pub(crate) fn mode(&self) -> PackedMode {
        self.mode
    }

    pub(crate) fn ty(&self) -> crate::quant::GgmlType {
        self.ty
    }

    fn row_bytes(&self) -> usize {
        self.data.len() / self.rows
    }

    pub(crate) fn row(&self, r: usize) -> &[u8] {
        &self.data[r * self.row_bytes()..][..self.row_bytes()]
    }

    /// Encoded rows from `r` to the end.
    pub(crate) fn rows_from(&self, r: usize) -> &[u8] {
        &self.data[r * self.row_bytes()..]
    }

    /// One row against a pre-quantized activation.
    pub(crate) fn q8_row(&self, r: usize, qx: &crate::cpu_moe::QuantX, x: &[f32]) -> f32 {
        crate::cpu_moe::dot_q8(self.ty, self.row(r), qx, x)
    }

    /// One row dequantized into `out` (the exact path).
    pub(crate) fn dequant_row(&self, r: usize, out: &mut [f32]) {
        lm_loader::ggml::dequant(self.ty, self.row(r), &mut out[..self.cols])
            .expect("packed row dequantizes");
    }

    /// Reorders row blocks `[i][h]` into `[h][i]`, the inverse of the
    /// converter's head-major layout.
    pub fn permute_blocks(&self, rows_per_head: usize, heads: usize, hh: usize) -> Self {
        let block = rows_per_head * self.row_bytes();
        let mut data = vec![0u8; self.data.len()];
        for i in 0..hh {
            for h in 0..heads {
                let src = (i * heads + h) * block;
                let dst = (h * hh + i) * block;
                data[dst..dst + block].copy_from_slice(&self.data[src..src + block]);
            }
        }
        Self {
            data,
            ..self.clone()
        }
    }
}

impl Proj {
    pub fn rows(&self) -> usize {
        match self {
            Proj::F32(w) => w.rows(),
            Proj::Packed(w) => w.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Proj::F32(w) => w.cols(),
            Proj::Packed(w) => w.cols,
        }
    }

    pub fn len(&self) -> usize {
        self.rows() * self.cols()
    }

    pub fn is_empty(&self) -> bool {
        self.rows() == 0 || self.cols() == 0
    }

    /// Row-major copy (reference and tests).
    pub fn to_rows(&self) -> Vec<f32> {
        match self {
            Proj::F32(w) => w.to_rows(),
            Proj::Packed(p) => (0..p.rows)
                .flat_map(|r| {
                    lm_loader::ggml::dequant_to_vec(p.ty, p.row(r), p.cols)
                        .expect("packed row dequantizes")
                })
                .collect(),
        }
    }

    fn qx(&self, x: &[f32]) -> Option<crate::cpu_moe::QuantX> {
        match self {
            Proj::Packed(p) if p.mode == PackedMode::Q8 => {
                Some(crate::cpu_moe::QuantX::from_f32(x))
            }
            _ => None,
        }
    }

    fn needs_scratch(&self) -> bool {
        matches!(self, Proj::Packed(p) if p.mode == PackedMode::Exact)
    }

    fn group_dot(
        &self,
        g: usize,
        x: &[f32],
        qx: Option<&crate::cpu_moe::QuantX>,
        qk: Option<&[crate::q8k::Q8K]>,
    ) -> [f32; 4] {
        match self {
            Proj::F32(w) => rows4_dot(w.group(g), x),
            Proj::Packed(p) if packed_q8k() && has_q8k_kernel(p.ty) => {
                let q = qk.expect("Q8_K mode quantizes the activation");
                let mut o = [0.0f32; 4];
                with_scratch(9, |s| {
                    let (lanes, obuf) = s.split_at_mut(8);
                    for (r, slot) in o.iter_mut().enumerate() {
                        let row = g * 4 + r;
                        if row < p.rows {
                            kquant_row_multi(p.ty, p.row(row), q, 1, &mut obuf[..1], lanes);
                            *slot = obuf[0];
                        }
                    }
                });
                o
            }
            Proj::Packed(p) => match p.mode {
                PackedMode::Q8 => {
                    let qx = qx.expect("Q8 mode quantizes the activation");
                    let mut o = [0.0f32; 4];
                    for (r, slot) in o.iter_mut().enumerate() {
                        let row = g * 4 + r;
                        if row < p.rows {
                            *slot = crate::cpu_moe::dot_q8(p.ty, p.row(row), qx, x);
                        }
                    }
                    o
                }
                PackedMode::Exact => {
                    #[cfg(target_arch = "aarch64")]
                    {
                        if gdp_fused_decode() {
                            if let Some(o) = fused_dot_qk(p, g, x) {
                                return o;
                            }
                        }
                    }
                    group_dot_exact_chunked::<1>(p, g, &[x])[0]
                }
            },
        }
    }

    fn group_dot_tokens<const T: usize>(
        &self,
        g: usize,
        xs: &[&[f32]; T],
        qxs: &[crate::cpu_moe::QuantX],
    ) -> [[f32; 4]; T] {
        match self {
            Proj::F32(w) => rows4_dot_tokens::<T>(w.group(g), xs),
            Proj::Packed(p) => match p.mode {
                PackedMode::Q8 => std::array::from_fn(|t| {
                    let mut o = [0.0f32; 4];
                    for (r, slot) in o.iter_mut().enumerate() {
                        let row = g * 4 + r;
                        if row < p.rows {
                            *slot = crate::cpu_moe::dot_q8(p.ty, p.row(row), &qxs[t], xs[t]);
                        }
                    }
                    o
                }),
                PackedMode::Exact => group_dot_exact_chunked::<T>(p, g, xs),
            },
        }
    }
}

thread_local! {
    /// Per-thread dequant scratch for the exact packed dots.
    static ROW_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn with_scratch<R>(len: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    ROW_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < len {
            buf.resize(len, 0.0);
        }
        f(&mut buf[..len])
    })
}

/// Token block of the packed tile: a thread's 8-row weight tile (16.9 KB at
/// K=3072) plus this much Q8_K activation (418 KB) stays well inside the 2 MB
/// L2, so the activation block is never evicted mid-sweep. At T <= 128 this is
/// the old single-block walk.
const TILE_TOKENS: usize = 128;

/// Runs the 8x8 SMMLA tile over packed Q6_K rows when the stage applies,
/// filling `out` `[rows][T]` row-major. Returns whether it ran.
fn tile_into<const T: usize>(p: &PackedW, q: &[crate::q8k::Q8K], out: &mut [[f32; T]]) -> bool {
    if !crate::q8k::smmla_enabled() || T == 0 || T % 8 != 0 || p.rows % 8 != 0 {
        return false;
    }
    let tile = match p.ty {
        crate::quant::GgmlType::Q6K => crate::q8k::dot_q6_k_q8_k_tile8,
        crate::quant::GgmlType::Q5K => crate::q8k::dot_q5_k_q8_k_tile8,
        _ => return false,
    };
    let nb = q.len() / T;
    crate::core::stage("gdp.tile", || {
        // Token block outer: each block's activation slice is read once per
        // row sweep instead of the whole [T, K] batch being re-read.
        for t0 in (0..T).step_by(TILE_TOKENS) {
            let n = (T - t0).min(TILE_TOKENS);
            let qt = &q[t0 * nb..(t0 + n) * nb];
            crate::core::for_each_chunk_mut(&mut out[..], 8, |g, o8| {
                with_scratch(8 * n, |tile_buf| {
                    tile(p.rows_from(g * 8), qt, n, tile_buf).expect("checked tile shapes");
                    for (r, row) in o8.iter_mut().enumerate() {
                        row[t0..t0 + n].copy_from_slice(&tile_buf[r * n..(r + 1) * n]);
                    }
                });
            });
        }
    });
    true
}

/// `T` activations through every row of a packed projection in token-major
/// order, or `None` when the type has no Q8_K kernel.
///
/// This is the packed Q8_K entry point: the 8x8 SMMLA tile is tried first and
/// the per-row kernel covers what the tile cannot (a type without a tile, `T`
/// or the row count not a multiple of 8). Both fill the same row-major
/// `[rows][T]` buffer, transposed to token-major once here.
pub(crate) fn packed_tokens<const T: usize>(
    p: &PackedW,
    xs: &[&[f32]; T],
) -> Option<[Vec<f32>; T]> {
    if !packed_q8k() || !has_q8k_kernel(p.ty) || T == 0 {
        return None;
    }
    packed_tokens_q(p, &q8k_blocks(xs)?)
}

/// [`packed_tokens`] with the activations already quantized, so a group of
/// matrices over the same tokens quantizes once.
fn packed_tokens_q<const T: usize>(p: &PackedW, q: &[crate::q8k::Q8K]) -> Option<[Vec<f32>; T]> {
    if !has_q8k_kernel(p.ty) {
        return None;
    }
    let mut out = vec![[0.0f32; T]; p.rows];
    if !tile_into(p, q, &mut out) {
        crate::core::stage("gdp.rows", || {
            crate::core::for_each_row_mut(&mut out, |r, o| {
                with_scratch(9 * T, |s| {
                    let (lanes, obuf) = s.split_at_mut(8 * T);
                    kquant_row_multi(p.ty, p.row(r), q, T, &mut obuf[..T], lanes);
                    o.copy_from_slice(&obuf[..T]);
                });
            });
        });
    }
    Some(std::array::from_fn(|t| out.iter().map(|a| a[t]).collect()))
}

impl Proj {
    /// One activation through every row.
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        let qx = self.qx(x);
        let mut out = vec![0.0f32; self.rows()];
        let qk = q8k_blocks::<1>(&[x]);
        crate::core::stage("gdp.proj", || {
            crate::core::for_each_chunk_mut(&mut out, 4, |g, o| {
                let got = self.group_dot(g, x, qx.as_ref(), qk.as_deref());
                o.copy_from_slice(&got[..o.len()]);
            });
        });
        out
    }

    /// `T` activations through every row, one region.
    pub fn matvec_tokens<const T: usize>(&self, xs: &[&[f32]; T]) -> [Vec<f32>; T] {
        if let Proj::Packed(p) = self {
            if let Some(ys) = packed_tokens(p, xs) {
                return ys;
            }
        }
        let qxs: Vec<crate::cpu_moe::QuantX> = if matches!(self, Proj::Packed(p) if p.mode == PackedMode::Q8)
        {
            xs.iter()
                .map(|x| crate::cpu_moe::QuantX::from_f32(x))
                .collect()
        } else {
            Vec::new()
        };
        let groups = self.rows().div_ceil(4);
        let mut out = vec![[0.0f32; 4]; groups * T];
        crate::core::stage("gdp.proj.tok", || {
            crate::core::for_each_chunk_mut(&mut out, T, |g, chunk| {
                chunk.copy_from_slice(&self.group_dot_tokens::<T>(g, xs, &qxs));
            });
        });
        std::array::from_fn(|t| {
            let mut v = vec![0.0f32; self.rows()];
            for (r, slot) in v.iter_mut().enumerate() {
                *slot = out[(r / 4) * T + t][r % 4];
            }
            v
        })
    }

    /// Several matrices against one activation in one region.
    pub fn matvec_multi<const N: usize>(ms: [&Proj; N], x: &[f32]) -> [Vec<f32>; N] {
        let qx = ms[0].qx(x);
        let groups: [usize; N] = std::array::from_fn(|m| ms[m].rows().div_ceil(4));
        let offsets: [usize; N] = std::array::from_fn(|m| groups[..m].iter().sum());
        let total: usize = groups.iter().sum();
        let mut out = vec![[0.0f32; 4]; total];
        let qk = q8k_blocks::<1>(&[x]);
        crate::core::stage("gdp.proj.multi", || {
            crate::core::for_each_row_mut(&mut out, |idx, o| {
                let m = offsets.iter().rposition(|&off| off <= idx).unwrap_or(0);
                *o = ms[m].group_dot(idx - offsets[m], x, qx.as_ref(), qk.as_deref());
            });
        });
        std::array::from_fn(|m| {
            let mut v = vec![0.0f32; ms[m].rows()];
            for (r, slot) in v.iter_mut().enumerate() {
                *slot = out[offsets[m] + r / 4][r % 4];
            }
            v
        })
    }

    /// Several matrices against `T` activations in one region.
    pub fn matvec_tokens_multi<const T: usize, const N: usize>(
        ms: [&Proj; N],
        xs: &[&[f32]; T],
    ) -> [[Vec<f32>; T]; N] {
        // A packed matrix with a Q8_K kernel leaves the group path whole, so
        // the region below only carries the f32, Q8 and exact modes. The
        // activations are quantized once for all of them.
        let qk = q8k_blocks(xs);
        let mut done: [Option<[Vec<f32>; T]>; N] = std::array::from_fn(|m| match ms[m] {
            Proj::Packed(p) => qk.as_deref().and_then(|q| packed_tokens_q(p, q)),
            Proj::F32(_) => None,
        });
        // Only the packed Q8 group path reads the quantized activations; a
        // matrix already solved by the Q8_K tile must not pay for them.
        let need_qx = (0..N).any(|m| {
            done[m].is_none() && matches!(ms[m], Proj::Packed(p) if p.mode == PackedMode::Q8)
        });
        let qxs: Vec<crate::cpu_moe::QuantX> = if need_qx {
            xs.iter()
                .map(|x| crate::cpu_moe::QuantX::from_f32(x))
                .collect()
        } else {
            Vec::new()
        };
        let groups: [usize; N] = std::array::from_fn(|m| {
            if done[m].is_some() {
                0
            } else {
                ms[m].rows().div_ceil(4)
            }
        });
        let offsets: [usize; N] = std::array::from_fn(|m| groups[..m].iter().sum());
        let total: usize = groups.iter().sum();
        let mut out = vec![[[0.0f32; 4]; T]; total];
        crate::core::stage("gdp.proj.tok.multi", || {
            crate::core::for_each_row_mut(&mut out, |idx, o| {
                let m = offsets.iter().rposition(|&off| off <= idx).unwrap_or(0);
                *o = ms[m].group_dot_tokens::<T>(idx - offsets[m], xs, &qxs);
            });
        });
        std::array::from_fn(|m| match done[m].take() {
            Some(v) => v,
            None => std::array::from_fn(|t| {
                let mut v = vec![0.0f32; ms[m].rows()];
                for (r, slot) in v.iter_mut().enumerate() {
                    *slot = out[offsets[m] + r / 4][t][r % 4];
                }
                v
            }),
        })
    }
}

/// Four row dots as one NEON vector; each lane is one row's ascending
/// `mul_add` accumulator.
#[cfg(target_arch = "aarch64")]
#[inline]
fn rows4_dot(w: &[f32], x: &[f32]) -> [f32; 4] {
    use std::arch::aarch64::*;
    debug_assert_eq!(w.len(), x.len() * 4);
    let mut out = [0.0f32; 4];
    // SAFETY: NEON is baseline on aarch64; each load reads four in-bounds
    // lanes of `w` (x.len() * 4 long).
    unsafe {
        let mut acc = vdupq_n_f32(0.0);
        for (j, &xj) in x.iter().enumerate() {
            acc = vfmaq_f32(acc, vld1q_f32(w[j * 4..].as_ptr()), vdupq_n_f32(xj));
        }
        vst1q_f32(out.as_mut_ptr(), acc);
    }
    out
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn rows4_dot(w: &[f32], x: &[f32]) -> [f32; 4] {
    debug_assert_eq!(w.len(), x.len() * 4);
    let mut a = [0.0f32; 4];
    for (j, &xj) in x.iter().enumerate() {
        for (r, ar) in a.iter_mut().enumerate() {
            *ar = w[j * 4 + r].mul_add(xj, *ar);
        }
    }
    a
}

/// The laneq-tiled inner loop is the default; NEMO_TILED_DOT=0/off keeps the
/// broadcast loop.
fn tiled_dot() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("NEMO_TILED_DOT").as_deref(),
            Ok("0") | Ok("off")
        )
    })
}

/// Laneq-tiled inner loop: per four columns, one weight load per column and
/// one activation load per token, then four lane-FMAs — replacing one broadcast
/// plus one FMA per (token, column). Same FMA operands per element in
/// ascending j, so bit-identical to the broadcast loop.
#[cfg(target_arch = "aarch64")]
unsafe fn rows4_dot_tokens_laneq<const T: usize>(
    w: &[f32],
    xs: &[&[f32]; T],
    acc: &mut [std::arch::aarch64::float32x4_t; T],
) {
    use std::arch::aarch64::*;
    let cols = w.len() / 4;
    let n = cols / 4 * 4;
    let mut j = 0;
    while j < n {
        let w0 = vld1q_f32(w[j * 4..].as_ptr());
        let w1 = vld1q_f32(w[(j + 1) * 4..].as_ptr());
        let w2 = vld1q_f32(w[(j + 2) * 4..].as_ptr());
        let w3 = vld1q_f32(w[(j + 3) * 4..].as_ptr());
        for t in 0..T {
            let xv = vld1q_f32(xs[t][j..].as_ptr());
            acc[t] = vfmaq_laneq_f32::<0>(acc[t], w0, xv);
            acc[t] = vfmaq_laneq_f32::<1>(acc[t], w1, xv);
            acc[t] = vfmaq_laneq_f32::<2>(acc[t], w2, xv);
            acc[t] = vfmaq_laneq_f32::<3>(acc[t], w3, xv);
        }
        j += 4;
    }
    for j in n..cols {
        let wv = vld1q_f32(w[j * 4..].as_ptr());
        for t in 0..T {
            acc[t] = vfmaq_f32(acc[t], wv, vdupq_n_f32(xs[t][j]));
        }
    }
}

/// `T` token dots for one group of four rows: `T` NEON accumulators over the
/// same weight vector, one lane per row.
#[cfg(target_arch = "aarch64")]
#[inline]
fn rows4_dot_tokens<const T: usize>(w: &[f32], xs: &[&[f32]; T]) -> [[f32; 4]; T] {
    use std::arch::aarch64::*;
    let cols = w.len() / 4;
    // SAFETY: NEON is baseline on aarch64; each load reads four in-bounds
    // lanes of `w` (cols * 4 long).
    unsafe {
        let mut acc: [float32x4_t; T] = std::array::from_fn(|_| vdupq_n_f32(0.0));
        if tiled_dot() {
            rows4_dot_tokens_laneq(w, xs, &mut acc);
        } else {
            for j in 0..cols {
                let wv = vld1q_f32(w[j * 4..].as_ptr());
                for (t, a) in acc.iter_mut().enumerate() {
                    *a = vfmaq_f32(*a, wv, vdupq_n_f32(xs[t][j]));
                }
            }
        }
        std::array::from_fn(|t| {
            let mut r = [0.0f32; 4];
            vst1q_f32(r.as_mut_ptr(), acc[t]);
            r
        })
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn rows4_dot_tokens<const T: usize>(w: &[f32], xs: &[&[f32]; T]) -> [[f32; 4]; T] {
    let cols = w.len() / 4;
    let mut acc = [[0.0f32; 4]; T];
    for j in 0..cols {
        for r in 0..4 {
            let wj = w[j * 4 + r];
            for (t, a) in acc.iter_mut().enumerate() {
                a[r] = wj.mul_add(xs[t][j], a[r]);
            }
        }
    }
    acc
}

/// Continuing-accumulator form of `rows4_dot_tokens`: identical per-element
/// ascending-j order, so column chunking preserves bits.
#[cfg(target_arch = "aarch64")]
#[inline]
fn rows4_dot_tokens_into<const T: usize>(w: &[f32], xs: &[&[f32]; T], acc: &mut [[f32; 4]; T]) {
    use std::arch::aarch64::*;
    let cols = w.len() / 4;
    // SAFETY: NEON is baseline on aarch64; each load reads four in-bounds
    // lanes of `w` (cols * 4 long) and of each `acc` row.
    unsafe {
        let mut vacc: [float32x4_t; T] = std::array::from_fn(|t| vld1q_f32(acc[t].as_ptr()));
        if tiled_dot() {
            rows4_dot_tokens_laneq(w, xs, &mut vacc);
        } else {
            for j in 0..cols {
                let wv = vld1q_f32(w[j * 4..].as_ptr());
                for (t, a) in vacc.iter_mut().enumerate() {
                    *a = vfmaq_f32(*a, wv, vdupq_n_f32(xs[t][j]));
                }
            }
        }
        for (t, a) in vacc.iter().enumerate() {
            vst1q_f32(acc[t].as_mut_ptr(), *a);
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn rows4_dot_tokens_into<const T: usize>(w: &[f32], xs: &[&[f32]; T], acc: &mut [[f32; 4]; T]) {
    let cols = w.len() / 4;
    for j in 0..cols {
        for r in 0..4 {
            let wj = w[j * 4 + r];
            for (t, a) in acc.iter_mut().enumerate() {
                a[r] = wj.mul_add(xs[t][j], a[r]);
            }
        }
    }
}

/// Chunked packed-Exact dot: dequant one column block of the group's rows
/// into an L1-resident scratch and accumulate, instead of dequantizing whole
/// rows through a 5*cols scratch per group. Same dequant function, same dot
/// kernel, same accumulation order as the one-shot path, so the bits are
/// unchanged; only the working-set size changes.
fn group_dot_exact_chunked<const T: usize>(
    p: &PackedW,
    g: usize,
    xs: &[&[f32]; T],
) -> [[f32; 4]; T] {
    const CHUNK: usize = 256;
    let cols = p.cols;
    let row_bytes = p.row_bytes();
    let mut acc = [[0.0f32; 4]; T];
    with_scratch(5 * CHUNK, |scratch| {
        let (dst, tmp) = scratch.split_at_mut(4 * CHUNK);
        for c in 0..cols.div_ceil(CHUNK) {
            let j0 = c * CHUNK;
            let n = (cols - j0).min(CHUNK);
            let cb = p.ty.row_bytes(n).expect("chunk aligns to the format block");
            let j0b = p.ty.row_bytes(j0).expect("chunk start aligns");
            for r in 0..4 {
                let row = g * 4 + r;
                if row >= p.rows {
                    break;
                }
                let base = row * row_bytes + j0b;
                lm_loader::ggml::dequant(p.ty, &p.data[base..base + cb], &mut tmp[..n])
                    .expect("chunk dequantizes");
                for j in 0..n {
                    dst[j * 4 + r] = tmp[j];
                }
            }
            let xsc: [&[f32]; T] = std::array::from_fn(|t| &xs[t][j0..j0 + n]);
            rows4_dot_tokens_into::<T>(&dst[..4 * n], &xsc, &mut acc);
        }
    });
    acc
}

/// Whether the output head stays in its Q6_K blocks and is dotted by the
/// fused dequant+FMA kernel. Default on; `NEMO_PACKED_HEAD=0`/`off` keeps
/// the f32 head. Only applies when the head is Q6_K and dim aligns to 256
/// (checked at load); other heads stay f32 either way.
pub(crate) fn packed_head() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("NEMO_PACKED_HEAD").as_deref(),
            Ok("0") | Ok("off")
        )
    })
}

/// Fused Q6_K dequant + dot for one 4-row group of the packed output head.
/// Each 256-value block is dequantized in registers and accumulated with FMA
/// over column lanes (lane l covers columns j % 4 == l), horizontal-added at
/// the end; the activation vectors are loaded once per column group and
/// shared across the four rows. The reduction order differs from the f32
/// head's ascending scalar chain, so logits change at rounding level
/// (measured max rel diff 7e-8; generated tokens unchanged).
/// Requires `p.ty == Q6K` and `p.cols % 256 == 0` (checked at load).
pub(crate) fn head_dot_fused_q6k(p: &PackedW, g: usize, x: &[f32], out: &mut [f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; every load touches in-bounds
        // lanes of the block bytes or of `x` (cols is a multiple of 256).
        unsafe { head_dot_fused_q6k_neon(p, g, x, out) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let nrows = (p.rows - g * 4).min(4);
        with_scratch(p.cols, |scratch| {
            for r in 0..nrows {
                p.dequant_row(g * 4 + r, scratch);
                let mut s = 0.0f32;
                for j in 0..p.cols {
                    s = scratch[j].mul_add(x[j], s);
                }
                out[r] = s;
            }
        });
        for r in nrows..4 {
            out[r] = 0.0;
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn head_dot_fused_q6k_neon(p: &PackedW, g: usize, x: &[f32], out: &mut [f32; 4]) {
    use std::arch::aarch64::*;
    // Group g of 16 outputs within a 128-value half shares scale sc[g]; its
    // quants come from one 16-byte ql run (low or high nibbles) and one
    // 16-byte qh run (one 2-bit field) - the same mapping as the lm-loader
    // NEON dequant, kept in registers here instead of stored.
    const GROUP: [(usize, bool, usize, i8); 8] = [
        (0, false, 0, 0),
        (16, false, 16, 0),
        (32, false, 0, 2),
        (48, false, 16, 2),
        (0, true, 0, 4),
        (16, true, 16, 4),
        (32, true, 0, 6),
        (48, true, 16, 6),
    ];
    let cols = p.cols;
    let row_bytes = p.row_bytes();
    let nrows = (p.rows - g * 4).min(4);
    let mut acc = [vdupq_n_f32(0.0); 4];
    for c in 0..cols / 256 {
        let blk = c * 210;
        for half in 0..2 {
            for grp in 0..8 {
                let (ql_off, hi_nib, qh_off, sh) = GROUP[grp];
                let col = c * 256 + half * 128 + grp * 16;
                let xv0 = vld1q_f32(x.as_ptr().add(col));
                let xv1 = vld1q_f32(x.as_ptr().add(col + 4));
                let xv2 = vld1q_f32(x.as_ptr().add(col + 8));
                let xv3 = vld1q_f32(x.as_ptr().add(col + 12));
                for r in 0..nrows {
                    let b = &p.data[(g * 4 + r) * row_bytes + blk..];
                    let d = half::f16::from_le_bytes([b[208], b[209]]).to_f32();
                    let ql = &b[64 * half..];
                    let qh = &b[128 + 32 * half..];
                    let m = d * (b[192 + 8 * half + grp] as i8) as f32;
                    let qlv = vld1q_u8(ql[ql_off..].as_ptr());
                    let nib = if hi_nib {
                        vshrq_n_u8::<4>(qlv)
                    } else {
                        vandq_u8(qlv, vdupq_n_u8(0xF))
                    };
                    let qhv = vld1q_u8(qh[qh_off..].as_ptr());
                    let hi2 = vandq_u8(vshlq_u8(qhv, vdupq_n_s8(-sh)), vdupq_n_u8(3));
                    let q6 = vorrq_u8(nib, vshlq_n_u8::<4>(hi2));
                    let q = vreinterpretq_s8_u8(vsubq_u8(q6, vdupq_n_u8(32)));
                    let lo16 = vmovl_s8(vget_low_s8(q));
                    let hi16 = vmovl_s8(vget_high_s8(q));
                    let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
                    let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
                    let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
                    let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
                    let mv = vdupq_n_f32(m);
                    acc[r] = vfmaq_f32(acc[r], vmulq_f32(f0, mv), xv0);
                    acc[r] = vfmaq_f32(acc[r], vmulq_f32(f1, mv), xv1);
                    acc[r] = vfmaq_f32(acc[r], vmulq_f32(f2, mv), xv2);
                    acc[r] = vfmaq_f32(acc[r], vmulq_f32(f3, mv), xv3);
                }
            }
        }
    }
    for r in 0..nrows {
        out[r] = vaddvq_f32(acc[r]);
    }
    for r in nrows..4 {
        out[r] = 0.0;
    }
}

/// The fused dequant+dot kernel is the default for the T=1 exact path
/// (Q5_K/Q6_K rows, cols a multiple of 256); NEMO_GDP_FUSED=0/off keeps the
/// chunked scratch path.
#[cfg(target_arch = "aarch64")]
fn gdp_fused_decode() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("NEMO_GDP_FUSED").as_deref(),
            Ok("0") | Ok("off")
        )
    })
}

/// Fused dequant + dot for one 4-row group of the T=1 exact path. Each
/// 16-column half is dequantized in registers with the exact rounding of
/// lm_loader's dequant, then accumulated per row lane in ascending column
/// order with the same FMA operands as dequant-to-scratch +
/// `rows4_dot_tokens_into::<1>`, so the result is bit-identical. Returns None
/// when the type or shape does not apply (caller keeps the scratch path).
#[cfg(target_arch = "aarch64")]
fn fused_dot_qk(p: &PackedW, g: usize, x: &[f32]) -> Option<[f32; 4]> {
    if p.cols % 256 != 0 {
        return None;
    }
    let mut out = [0.0f32; 4];
    // SAFETY: NEON is baseline on aarch64; shapes are checked by the caller
    // (x has p.cols values, the group exists) and every load below stays
    // inside its row's block bytes or `x`.
    unsafe {
        match p.ty {
            crate::quant::GgmlType::Q5K => {
                if gdp_collane() {
                    fused_dot_q5k_collane(p, g, x, &mut out)
                } else {
                    fused_dot_q5k_neon(p, g, x, &mut out)
                }
            }
            crate::quant::GgmlType::Q6K => {
                if gdp_collane() {
                    fused_dot_q6k_collane(p, g, x, &mut out)
                } else {
                    fused_dot_q6k_neon(p, g, x, &mut out)
                }
            }
            _ => return None,
        }
    }
    Some(out)
}

/// Column-lane accumulation for the fused projection dot
/// (`NEMO_GDP_COLLANE=1`, default off): each row accumulates into one vector
/// whose lane l covers columns j % 4 == l, so the 4x4 transpose disappears
/// and the four rows form four independent FMA chains. The per-element
/// operands are unchanged (separate weight multiply/subtract, then FMA with
/// the activation); only the reduction order differs - lanes are
/// horizontal-added at the end instead of one ascending serial chain - so
/// results differ from the default kernel at rounding level, like the
/// output-head kernel.
fn gdp_collane() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NEMO_GDP_COLLANE").as_deref() == Ok("1"))
}

/// 4x4 column transpose: rows `a..d` each hold 4 consecutive columns; the
/// results hold one column across the four rows.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn transpose4x4(
    a: std::arch::aarch64::float32x4_t,
    b: std::arch::aarch64::float32x4_t,
    c: std::arch::aarch64::float32x4_t,
    d: std::arch::aarch64::float32x4_t,
) -> [std::arch::aarch64::float32x4_t; 4] {
    use std::arch::aarch64::*;
    let t0 = vtrn1q_f32(a, b);
    let t1 = vtrn2q_f32(a, b);
    let t2 = vtrn1q_f32(c, d);
    let t3 = vtrn2q_f32(c, d);
    [
        vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)),
        vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)),
        vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)),
        vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)),
    ]
}

/// Dot 16 dequantized columns (4 per row vector in `vs`) into the row-lane
/// accumulator, ascending column order, via `vfmaq_laneq` over one x vector
/// per 4 columns — the same per-element FMA operands as the broadcast loop.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fused_dot16(
    vs: &[[std::arch::aarch64::float32x4_t; 4]; 4],
    x: &[f32],
    col: usize,
    acc: &mut std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    for k in 0..4 {
        let w = transpose4x4(vs[0][k], vs[1][k], vs[2][k], vs[3][k]);
        let xv = vld1q_f32(x.as_ptr().add(col + 4 * k));
        *acc = vfmaq_laneq_f32::<0>(*acc, w[0], xv);
        *acc = vfmaq_laneq_f32::<1>(*acc, w[1], xv);
        *acc = vfmaq_laneq_f32::<2>(*acc, w[2], xv);
        *acc = vfmaq_laneq_f32::<3>(*acc, w[3], xv);
    }
}

/// Fused Q5_K dequant + dot: `v = d1 * q - m1` per element (separate multiply
/// and subtract, `d1 = d * sc`, `m1 = dmin * m`), bit-identical to
/// `lm_loader::ggml::dequant` followed by the scratch dot.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fused_dot_q5k_neon(p: &PackedW, g: usize, x: &[f32], out: &mut [f32; 4]) {
    use std::arch::aarch64::*;
    let cols = p.cols;
    let row_bytes = p.row_bytes();
    let nrows = (p.rows - g * 4).min(4);
    let mut acc = vdupq_n_f32(0.0);
    for c in 0..cols / 256 {
        let blk = c * 176;
        let mut d = [0.0f32; 4];
        let mut dmin = [0.0f32; 4];
        let mut scales = [0usize; 4];
        let mut qh = [0usize; 4];
        let mut qs = [0usize; 4];
        for r in 0..nrows {
            let b = (g * 4 + r) * row_bytes + blk;
            d[r] = half::f16::from_le_bytes([p.data[b], p.data[b + 1]]).to_f32();
            dmin[r] = half::f16::from_le_bytes([p.data[b + 2], p.data[b + 3]]).to_f32();
            scales[r] = b + 4;
            qh[r] = b + 16;
            qs[r] = b + 48;
        }
        for s in 0..8usize {
            let mut d1 = [0.0f32; 4];
            let mut m1 = [0.0f32; 4];
            for r in 0..nrows {
                let (sc, m) = lm_loader::ggml::scale_min_k4(s, &p.data[scales[r]..scales[r] + 12]);
                d1[r] = d[r] * sc as f32;
                m1[r] = dmin[r] * m as f32;
            }
            let sh = vdupq_n_s8(-(s as i8));
            for h in 0..2usize {
                let mut vs = [[vdupq_n_f32(0.0); 4]; 4];
                for r in 0..nrows {
                    let ql = qs[r] + 32 * (s / 2) + 16 * h;
                    let qlv = vld1q_u8(p.data[ql..].as_ptr());
                    let qhi = vld1q_u8(p.data[qh[r] + 16 * h..].as_ptr());
                    let nib = if s & 1 == 0 {
                        qlv
                    } else {
                        vshrq_n_u8::<4>(qlv)
                    };
                    let lo = vandq_u8(nib, vdupq_n_u8(0xF));
                    let hi = vshlq_n_u8(vandq_u8(vshlq_u8(qhi, sh), vdupq_n_u8(1)), 4);
                    let q = vorrq_u8(lo, hi);
                    let lo16 = vmovl_u8(vget_low_u8(q));
                    let hi16 = vmovl_u8(vget_high_u8(q));
                    let f = [
                        vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))),
                        vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))),
                        vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))),
                        vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))),
                    ];
                    let d1v = vdupq_n_f32(d1[r]);
                    let m1v = vdupq_n_f32(m1[r]);
                    for k in 0..4 {
                        vs[r][k] = vsubq_f32(vmulq_f32(d1v, f[k]), m1v);
                    }
                }
                fused_dot16(&vs, x, c * 256 + s * 32 + h * 16, &mut acc);
            }
        }
    }
    vst1q_f32(out.as_mut_ptr(), acc);
}

/// Q6_K group mapping (ql offset, high nibble, qh offset, shift) per 16-column
/// group within a 128-column half — the same mapping as lm_loader's dequant.
#[cfg(target_arch = "aarch64")]
const Q6K_GROUPS: [(usize, bool, usize, i8); 8] = [
    (0, false, 0, 0),
    (16, false, 16, 0),
    (32, false, 0, 2),
    (48, false, 16, 2),
    (0, true, 0, 4),
    (16, true, 16, 4),
    (32, true, 0, 6),
    (48, true, 16, 6),
];

/// Fused Q6_K dequant + dot: `v = m * q` per element with `m = d * sc`
/// (separate multiplies), bit-identical to `lm_loader::ggml::dequant` followed
/// by the scratch dot.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fused_dot_q6k_neon(p: &PackedW, g: usize, x: &[f32], out: &mut [f32; 4]) {
    use std::arch::aarch64::*;
    let cols = p.cols;
    let row_bytes = p.row_bytes();
    let nrows = (p.rows - g * 4).min(4);
    let mut acc = vdupq_n_f32(0.0);
    for c in 0..cols / 256 {
        let blk = c * 210;
        let mut d = [0.0f32; 4];
        let mut ql = [0usize; 4];
        let mut qh = [0usize; 4];
        let mut sc = [0usize; 4];
        for r in 0..nrows {
            let b = (g * 4 + r) * row_bytes + blk;
            ql[r] = b;
            qh[r] = b + 128;
            sc[r] = b + 192;
            d[r] = half::f16::from_le_bytes([p.data[b + 208], p.data[b + 209]]).to_f32();
        }
        for half in 0..2usize {
            for (grp, &(ql_off, hi_nib, qh_off, sh)) in Q6K_GROUPS.iter().enumerate() {
                let shv = vdupq_n_s8(-sh);
                let mut vs = [[vdupq_n_f32(0.0); 4]; 4];
                for r in 0..nrows {
                    let m = d[r] * (p.data[sc[r] + 8 * half + grp] as i8) as f32;
                    let qlv = vld1q_u8(p.data[ql[r] + 64 * half + ql_off..].as_ptr());
                    let nib = if hi_nib {
                        vshrq_n_u8::<4>(qlv)
                    } else {
                        vandq_u8(qlv, vdupq_n_u8(0xF))
                    };
                    let qhv = vld1q_u8(p.data[qh[r] + 32 * half + qh_off..].as_ptr());
                    let hi2 = vandq_u8(vshlq_u8(qhv, shv), vdupq_n_u8(3));
                    let q6 = vorrq_u8(nib, vshlq_n_u8::<4>(hi2));
                    let q = vreinterpretq_s8_u8(vsubq_u8(q6, vdupq_n_u8(32)));
                    let lo16 = vmovl_s8(vget_low_s8(q));
                    let hi16 = vmovl_s8(vget_high_s8(q));
                    let f = [
                        vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),
                        vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))),
                        vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),
                        vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))),
                    ];
                    let mv = vdupq_n_f32(m);
                    for k in 0..4 {
                        vs[r][k] = vmulq_f32(f[k], mv);
                    }
                }
                fused_dot16(&vs, x, c * 256 + half * 128 + grp * 16, &mut acc);
            }
        }
    }
    vst1q_f32(out.as_mut_ptr(), acc);
}

/// Column-lane form of [`fused_dot_q5k_neon`] (see [`gdp_collane`]): same
/// per-row dequant (`v = d1 * q - m1`, separate multiply and subtract) and
/// the same FMA-with-activation operands, but each row accumulates into one
/// vector whose lane l covers columns j % 4 == l - no 4x4 transpose, four
/// independent row chains, activation vectors loaded once per column group
/// and shared across rows. Reduction order differs from the default kernel
/// (lanes horizontal-added at the end), so results differ at rounding level.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fused_dot_q5k_collane(p: &PackedW, g: usize, x: &[f32], out: &mut [f32; 4]) {
    use std::arch::aarch64::*;
    let cols = p.cols;
    let row_bytes = p.row_bytes();
    let nrows = (p.rows - g * 4).min(4);
    let mut acc = [vdupq_n_f32(0.0); 4];
    for c in 0..cols / 256 {
        let blk = c * 176;
        let mut d = [0.0f32; 4];
        let mut dmin = [0.0f32; 4];
        let mut scales = [0usize; 4];
        let mut qh = [0usize; 4];
        let mut qs = [0usize; 4];
        for r in 0..nrows {
            let b = (g * 4 + r) * row_bytes + blk;
            d[r] = half::f16::from_le_bytes([p.data[b], p.data[b + 1]]).to_f32();
            dmin[r] = half::f16::from_le_bytes([p.data[b + 2], p.data[b + 3]]).to_f32();
            scales[r] = b + 4;
            qh[r] = b + 16;
            qs[r] = b + 48;
        }
        for s in 0..8usize {
            let mut d1 = [0.0f32; 4];
            let mut m1 = [0.0f32; 4];
            for r in 0..nrows {
                let (sc, m) = lm_loader::ggml::scale_min_k4(s, &p.data[scales[r]..scales[r] + 12]);
                d1[r] = d[r] * sc as f32;
                m1[r] = dmin[r] * m as f32;
            }
            let sh = vdupq_n_s8(-(s as i8));
            for h in 0..2usize {
                let col = c * 256 + s * 32 + h * 16;
                // SAFETY: col + 16 <= cols; x has cols values.
                let xv0 = vld1q_f32(x.as_ptr().add(col));
                let xv1 = vld1q_f32(x.as_ptr().add(col + 4));
                let xv2 = vld1q_f32(x.as_ptr().add(col + 8));
                let xv3 = vld1q_f32(x.as_ptr().add(col + 12));
                for r in 0..nrows {
                    let ql = qs[r] + 32 * (s / 2) + 16 * h;
                    let qlv = vld1q_u8(p.data[ql..].as_ptr());
                    let qhi = vld1q_u8(p.data[qh[r] + 16 * h..].as_ptr());
                    let nib = if s & 1 == 0 {
                        qlv
                    } else {
                        vshrq_n_u8::<4>(qlv)
                    };
                    let lo = vandq_u8(nib, vdupq_n_u8(0xF));
                    let hi = vshlq_n_u8(vandq_u8(vshlq_u8(qhi, sh), vdupq_n_u8(1)), 4);
                    let q = vorrq_u8(lo, hi);
                    let lo16 = vmovl_u8(vget_low_u8(q));
                    let hi16 = vmovl_u8(vget_high_u8(q));
                    let f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
                    let f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16)));
                    let f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
                    let f3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16)));
                    let d1v = vdupq_n_f32(d1[r]);
                    let m1v = vdupq_n_f32(m1[r]);
                    acc[r] = vfmaq_f32(acc[r], vsubq_f32(vmulq_f32(d1v, f0), m1v), xv0);
                    acc[r] = vfmaq_f32(acc[r], vsubq_f32(vmulq_f32(d1v, f1), m1v), xv1);
                    acc[r] = vfmaq_f32(acc[r], vsubq_f32(vmulq_f32(d1v, f2), m1v), xv2);
                    acc[r] = vfmaq_f32(acc[r], vsubq_f32(vmulq_f32(d1v, f3), m1v), xv3);
                }
            }
        }
    }
    for r in 0..nrows {
        out[r] = vaddvq_f32(acc[r]);
    }
    for r in nrows..4 {
        out[r] = 0.0;
    }
}

/// Column-lane form of [`fused_dot_q6k_neon`] (see [`gdp_collane`]): same
/// per-row dequant (`v = m * q`, separate multiplies) and FMA operands, lane
/// l of each row's accumulator covering columns j % 4 == l.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fused_dot_q6k_collane(p: &PackedW, g: usize, x: &[f32], out: &mut [f32; 4]) {
    use std::arch::aarch64::*;
    let cols = p.cols;
    let row_bytes = p.row_bytes();
    let nrows = (p.rows - g * 4).min(4);
    let mut acc = [vdupq_n_f32(0.0); 4];
    for c in 0..cols / 256 {
        let blk = c * 210;
        let mut d = [0.0f32; 4];
        let mut ql = [0usize; 4];
        let mut qh = [0usize; 4];
        let mut sc = [0usize; 4];
        for r in 0..nrows {
            let b = (g * 4 + r) * row_bytes + blk;
            ql[r] = b;
            qh[r] = b + 128;
            sc[r] = b + 192;
            d[r] = half::f16::from_le_bytes([p.data[b + 208], p.data[b + 209]]).to_f32();
        }
        for half in 0..2usize {
            for (grp, &(ql_off, hi_nib, qh_off, sh)) in Q6K_GROUPS.iter().enumerate() {
                let shv = vdupq_n_s8(-sh);
                let col = c * 256 + half * 128 + grp * 16;
                // SAFETY: col + 16 <= cols; x has cols values.
                let xv0 = vld1q_f32(x.as_ptr().add(col));
                let xv1 = vld1q_f32(x.as_ptr().add(col + 4));
                let xv2 = vld1q_f32(x.as_ptr().add(col + 8));
                let xv3 = vld1q_f32(x.as_ptr().add(col + 12));
                for r in 0..nrows {
                    let m = d[r] * (p.data[sc[r] + 8 * half + grp] as i8) as f32;
                    let qlv = vld1q_u8(p.data[ql[r] + 64 * half + ql_off..].as_ptr());
                    let nib = if hi_nib {
                        vshrq_n_u8::<4>(qlv)
                    } else {
                        vandq_u8(qlv, vdupq_n_u8(0xF))
                    };
                    let qhv = vld1q_u8(p.data[qh[r] + 32 * half + qh_off..].as_ptr());
                    let hi2 = vandq_u8(vshlq_u8(qhv, shv), vdupq_n_u8(3));
                    let q6 = vorrq_u8(nib, vshlq_n_u8::<4>(hi2));
                    let q = vreinterpretq_s8_u8(vsubq_u8(q6, vdupq_n_u8(32)));
                    let lo16 = vmovl_s8(vget_low_s8(q));
                    let hi16 = vmovl_s8(vget_high_s8(q));
                    let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
                    let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
                    let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
                    let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
                    let mv = vdupq_n_f32(m);
                    acc[r] = vfmaq_f32(acc[r], vmulq_f32(f0, mv), xv0);
                    acc[r] = vfmaq_f32(acc[r], vmulq_f32(f1, mv), xv1);
                    acc[r] = vfmaq_f32(acc[r], vmulq_f32(f2, mv), xv2);
                    acc[r] = vfmaq_f32(acc[r], vmulq_f32(f3, mv), xv3);
                }
            }
        }
    }
    for r in 0..nrows {
        out[r] = vaddvq_f32(acc[r]);
    }
    for r in nrows..4 {
        out[r] = 0.0;
    }
}

/// Token-major transpose of `xs`: `xt[j * T + t] = xs[t][j]`, dispatched over
/// column chunks so the grouped dot kernels read unit-stride vectors.
pub(crate) fn transpose_tokens<const T: usize>(xs: &[&[f32]; T], cols: usize) -> Vec<f32> {
    let mut xt = vec![0.0f32; cols * T];
    crate::core::for_each_chunk_mut(&mut xt, T * 32, |g, chunk| {
        let j0 = g * 32;
        for (jj, c) in chunk.chunks_mut(T).enumerate() {
            let j = j0 + jj;
            for (t, v) in c.iter_mut().enumerate() {
                *v = xs[t][j];
            }
        }
    });
    xt
}

/// `T` token chains over one f32 row against the token-major `xt`. Each chain
/// keeps its own ascending-`j` accumulator; the NEON form uses separate
/// multiply and add (not FMA) to stay bit-identical to the scalar loop.
pub(crate) fn row_dot_tokens<const T: usize>(w: &[f32], xt: &[f32], out: &mut [f32; T]) {
    #[cfg(target_arch = "aarch64")]
    {
        if T <= 16 && T % 4 == 0 {
            use std::arch::aarch64::*;
            debug_assert_eq!(xt.len(), w.len() * T);
            // SAFETY: NEON is baseline on aarch64; every load reads four
            // in-bounds lanes of `xt` (`w.len() * T` long) and every store
            // four in-bounds lanes of `out` (`T` long, a multiple of four).
            unsafe {
                let mut acc = [vdupq_n_f32(0.0); 4];
                for j in 0..w.len() {
                    let wv = vdupq_n_f32(w[j]);
                    let x = xt[j * T..].as_ptr();
                    for g in 0..T / 4 {
                        acc[g] = vaddq_f32(acc[g], vmulq_f32(wv, vld1q_f32(x.add(4 * g))));
                    }
                }
                for g in 0..T / 4 {
                    vst1q_f32(out.as_mut_ptr().add(4 * g), acc[g]);
                }
            }
            return;
        }
    }
    for t in 0..T {
        let mut a = 0.0f32;
        for j in 0..w.len() {
            a += w[j] * xt[j * T + t];
        }
        out[t] = a;
    }
}

/// Four rows x `T` tokens of a row-major matrix against the token-major `xt`,
/// one NEON accumulator per (row, token-group) with lane = token. Each chain
/// keeps its own ascending-`j` mul-then-add rounding, bit-identical to the
/// scalar loop; sharing every `xt` load across the four rows quarters the
/// activation traffic.
#[cfg(target_arch = "aarch64")]
pub(crate) fn rows4_dot_tokens_xt<const T: usize>(
    w: &[f32],
    cols: usize,
    r0: usize,
    xt: &[f32],
    out: &mut [[f32; T]; 4],
) {
    use std::arch::aarch64::*;
    debug_assert!(T <= 16 && T % 4 == 0);
    debug_assert_eq!(xt.len(), cols * T);
    debug_assert!((r0 + 4) * cols <= w.len());
    // SAFETY: NEON is baseline on aarch64; every load reads four in-bounds
    // lanes of `xt` (`cols * T` long) and every store four in-bounds lanes of
    // one `out` row (`T` long, a multiple of four).
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
        for j in 0..cols {
            let x = xt[j * T..].as_ptr();
            let mut xv = [vdupq_n_f32(0.0); 4];
            for g in 0..T / 4 {
                xv[g] = vld1q_f32(x.add(4 * g));
            }
            for r in 0..4 {
                let wr = vdupq_n_f32(w[(r0 + r) * cols + j]);
                for g in 0..T / 4 {
                    acc[r][g] = vaddq_f32(acc[r][g], vmulq_f32(wr, xv[g]));
                }
            }
        }
        for r in 0..4 {
            for g in 0..T / 4 {
                vst1q_f32(out[r].as_mut_ptr().add(4 * g), acc[r][g]);
            }
        }
    }
}

/// One 4-row group of the packed-exact multi-token dot over transposed
/// activations (`xt[j * T + t]`): chunked dequant into an interleaved
/// `[j*4+r]` scratch, then an unfused lanes=tokens NEON dot — `vmulq` +
/// `vaddq`, ascending j, accumulators live across chunks. Each output element
/// keeps the scalar chain's round(mul) then round(add) order, so this is
/// bit-identical to per-token scalar dots over the dequantized rows.
/// Requires `r0 + 4 <= p.rows` and `p.cols` aligned to the format block.
#[cfg(target_arch = "aarch64")]
pub(crate) fn rows4_exact_dot_tokens_xt<const T: usize>(
    p: &PackedW,
    r0: usize,
    xt: &[f32],
    out: &mut [[f32; T]; 4],
) {
    use std::arch::aarch64::*;
    const CHUNK: usize = 256;
    debug_assert!(T <= 16 && T % 4 == 0);
    debug_assert!(r0 + 4 <= p.rows);
    debug_assert_eq!(xt.len(), p.cols * T);
    let cols = p.cols;
    let row_bytes = p.row_bytes();
    // SAFETY: NEON is baseline on aarch64; every load reads in-bounds lanes
    // (`xt` is `cols * T` long, `dst` holds `4 * CHUNK` values) and every
    // store writes four in-bounds lanes of one `out` row (`T` a multiple of
    // four).
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
        with_scratch(5 * CHUNK, |scratch| {
            let (dst, tmp) = scratch.split_at_mut(4 * CHUNK);
            for c in 0..cols.div_ceil(CHUNK) {
                let j0 = c * CHUNK;
                let n = (cols - j0).min(CHUNK);
                let cb = p.ty.row_bytes(n).expect("chunk aligns to the format block");
                let j0b = p.ty.row_bytes(j0).expect("chunk start aligns");
                for r in 0..4 {
                    let base = (r0 + r) * row_bytes + j0b;
                    lm_loader::ggml::dequant(p.ty, &p.data[base..base + cb], &mut tmp[..n])
                        .expect("chunk dequantizes");
                    for j in 0..n {
                        dst[j * 4 + r] = tmp[j];
                    }
                }
                for j in 0..n {
                    let x = xt[(j0 + j) * T..].as_ptr();
                    let mut xv = [vdupq_n_f32(0.0); 4];
                    for g in 0..T / 4 {
                        xv[g] = vld1q_f32(x.add(4 * g));
                    }
                    for r in 0..4 {
                        let wr = vdupq_n_f32(dst[j * 4 + r]);
                        for g in 0..T / 4 {
                            acc[r][g] = vaddq_f32(acc[r][g], vmulq_f32(wr, xv[g]));
                        }
                    }
                }
            }
        });
        for r in 0..4 {
            for g in 0..T / 4 {
                vst1q_f32(out[r].as_mut_ptr().add(4 * g), acc[r][g]);
            }
        }
    }
}

/// Four rows of a packed-exact projection against one activation: the decode
/// (T=1) form of [`rows4_exact_dot_tokens_xt`]. Per 256-column chunk the four
/// rows are dequantized with `lm_loader::dequant` and scattered to
/// column-major `dst[j*4+r]`, then one row-lane accumulator vector walks the
/// columns ascending with separate multiply and add — bit-identical to the
/// scalar per-row `dot` chain in attention.rs, four rows at a time.
#[cfg(target_arch = "aarch64")]
pub(crate) fn rows4_exact_dot_x(p: &PackedW, r0: usize, x: &[f32], out: &mut [f32; 4]) {
    use std::arch::aarch64::*;
    const CHUNK: usize = 256;
    debug_assert!(r0 + 4 <= p.rows);
    debug_assert_eq!(x.len(), p.cols);
    let cols = p.cols;
    let row_bytes = p.row_bytes();
    // SAFETY: NEON is baseline on aarch64; every load reads in-bounds lanes
    // (`x` is `cols` long, `dst` holds `4 * CHUNK` values) and the store
    // writes four in-bounds lanes of `out`.
    unsafe {
        // The accumulator is declared inside the closure and returned by
        // value: captured by reference it would live on the stack and cost a
        // load+store roundtrip per column (the T>1 form amortizes that over
        // the token lanes; T=1 cannot).
        let acc = with_scratch(8 * CHUNK, |scratch| {
            let (dst, tmps) = scratch.split_at_mut(4 * CHUNK);
            let (t0, rest) = tmps.split_at_mut(CHUNK);
            let (t1, rest) = rest.split_at_mut(CHUNK);
            let (t2, t3) = rest.split_at_mut(CHUNK);
            let mut acc = vdupq_n_f32(0.0);
            let xp = x.as_ptr();
            for c in 0..cols.div_ceil(CHUNK) {
                let j0 = c * CHUNK;
                let n = (cols - j0).min(CHUNK);
                let cb = p.ty.row_bytes(n).expect("chunk aligns to the format block");
                let j0b = p.ty.row_bytes(j0).expect("chunk start aligns");
                for (r, t) in [&mut t0[..n], &mut t1[..n], &mut t2[..n], &mut t3[..n]]
                    .into_iter()
                    .enumerate()
                {
                    let base = (r0 + r) * row_bytes + j0b;
                    lm_loader::ggml::dequant(p.ty, &p.data[base..base + cb], t)
                        .expect("chunk dequantizes");
                }
                // Transpose the four row buffers to column-major dst four
                // columns at a time; the scalar tail covers n % 4.
                let mut j = 0;
                while j + 4 <= n {
                    // SAFETY: j + 4 <= n <= CHUNK, so each load reads four
                    // in-bounds lanes of its row buffer and each store four
                    // in-bounds lanes of dst.
                    let w = transpose4x4(
                        vld1q_f32(t0.as_ptr().add(j)),
                        vld1q_f32(t1.as_ptr().add(j)),
                        vld1q_f32(t2.as_ptr().add(j)),
                        vld1q_f32(t3.as_ptr().add(j)),
                    );
                    for (l, wl) in w.iter().enumerate() {
                        vst1q_f32(dst.as_mut_ptr().add((j + l) * 4), *wl);
                    }
                    j += 4;
                }
                while j < n {
                    dst[j * 4] = t0[j];
                    dst[j * 4 + 1] = t1[j];
                    dst[j * 4 + 2] = t2[j];
                    dst[j * 4 + 3] = t3[j];
                    j += 1;
                }
                let dp = dst.as_ptr();
                for j in 0..n {
                    // SAFETY: j < n <= CHUNK, so j*4+4 <= 4*CHUNK = dst len;
                    // j0 + j < cols = x len.
                    let wv = vld1q_f32(dp.add(j * 4));
                    acc = vaddq_f32(acc, vmulq_f32(wv, vdupq_n_f32(*xp.add(j0 + j))));
                }
            }
            acc
        });
        vst1q_f32(out.as_mut_ptr(), acc);
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        s = x.mul_add(y, s);
    }
    s
}

fn l2_normalize(x: &[f32], eps: f32) -> Vec<f32> {
    let n2: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (n2 + eps).sqrt();
    x.iter().map(|v| v * inv).collect()
}

fn rms_scale(x: &[f32], eps: f32) -> f32 {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    1.0 / (mean + eps).sqrt()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `log(1 + exp(x))`, stable above 20.
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn expect_len(name: &str, got: usize, want: usize) -> Result<()> {
    ensure!(
        got == want,
        "nemochonk: GDP {name} has {got} values, expected {want}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic weights in `[-1, 1]` without a rand dependency.
    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        }

        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.f32() * scale).collect()
        }

        fn byte(&mut self) -> u8 {
            (self.f32().to_bits() >> 24) as u8
        }
    }

    /// Small but non-degenerate: 2 qk heads, 4 value heads, 3x2 head dims,
    /// 3 factors, kernel 4, width 5.
    fn cfg() -> NemoConfig {
        NemoConfig {
            dim: 5,
            gdp_qk_heads: 2,
            gdp_v_heads: 4,
            gdp_qk_dim: 3,
            gdp_v_dim: 2,
            gdp_conv_kernel: 4,
            gdp_householder: 3,
            norm_eps: 1e-5,
            ..Default::default()
        }
    }

    fn weights(c: &NemoConfig, rng: &mut Lcg) -> GdpW {
        let dim = c.dim;
        let qw = c.gdp_qk_heads * c.gdp_qk_dim;
        let kw = c.gdp_householder * qw;
        let vw = c.gdp_householder * c.gdp_v_heads * c.gdp_v_dim;
        let ow = c.gdp_v_heads * c.gdp_v_dim;
        let kern = c.gdp_conv_kernel;
        GdpW {
            wq: Proj::F32(Rows4::from_rows(qw, dim, rng.vec(qw * dim, 0.5))),
            wk: Proj::F32(Rows4::from_rows(kw, dim, rng.vec(kw * dim, 0.5))),
            wv: Proj::F32(Rows4::from_rows(vw, dim, rng.vec(vw * dim, 0.5))),
            conv_q: rng.vec(qw * kern, 0.5),
            conv_k: rng.vec(kw * kern, 0.5),
            conv_v: rng.vec(vw * kern, 0.5),
            w_decay: rng.vec(c.gdp_v_heads * dim, 0.5),
            a_log: rng.vec(c.gdp_v_heads, 0.5),
            dt_bias: rng.vec(c.gdp_v_heads, 0.5),
            w_beta: rng.vec(c.gdp_householder * c.gdp_v_heads * dim, 0.5),
            o_norm: (0..ow).map(|i| 0.5 + 0.1 * i as f32).collect(),
            wo_gate: Proj::F32(Rows4::from_rows(ow, dim, rng.vec(ow * dim, 0.5))),
            wo: Proj::F32(Rows4::from_rows(dim, ow, rng.vec(dim * ow, 0.5))),
        }
    }

    /// Independent f64 implementation of the §7.4 recurrence: explicit
    /// matrix form `S <- S (I - beta k k^T) + beta v k^T` on `[dv, dk]`
    /// state blocks, f64 convolution and f64 norms. The output chain follows
    /// the model reference: the gate multiplies before the gated RMSNorm, and
    /// the read-out carries the `dk^-1/2` scale.
    struct Reference {
        ssm: Vec<f64>,
        conv: [Vec<f64>; 3],
        widths: [usize; 3],
    }

    impl Reference {
        fn new(c: &NemoConfig) -> Self {
            let qw = c.gdp_qk_heads * c.gdp_qk_dim;
            let kw = c.gdp_householder * qw;
            let vw = c.gdp_householder * c.gdp_v_heads * c.gdp_v_dim;
            let widths = [qw, kw, vw];
            let hist = c.gdp_conv_kernel - 1;
            Self {
                ssm: vec![0.0; c.gdp_v_heads * c.gdp_v_dim * c.gdp_qk_dim],
                conv: [
                    vec![0.0; hist * qw],
                    vec![0.0; hist * kw],
                    vec![0.0; hist * vw],
                ],
                widths,
            }
        }

        fn step(&mut self, c: &NemoConfig, w: &GdpW, x: &[f32]) -> Vec<f64> {
            let dim = c.dim;
            let nk = c.gdp_qk_heads;
            let nh = c.gdp_v_heads;
            let dk = c.gdp_qk_dim;
            let dv = c.gdp_v_dim;
            let hh = c.gdp_householder;
            let x: Vec<f64> = x.iter().map(|&v| v as f64).collect();

            let q = mv64(&w.wq.to_rows(), dim, &x);
            let k = mv64(&w.wk.to_rows(), dim, &x);
            let v = mv64(&w.wv.to_rows(), dim, &x);
            let ws = [&w.conv_q, &w.conv_k, &w.conv_v];
            let xs = [q, k, v];
            let mut conv = [Vec::new(), Vec::new(), Vec::new()];
            for s in 0..3 {
                conv[s] = conv64(
                    &mut self.conv[s],
                    ws[s],
                    &xs[s],
                    self.widths[s],
                    c.gdp_conv_kernel,
                );
            }
            let [q, k, v] = conv;

            let mut g = vec![0.0f64; nh];
            for h in 0..nh {
                let z: f64 = (0..dim)
                    .map(|j| w.w_decay[h * dim + j] as f64 * x[j])
                    .sum::<f64>()
                    + w.dt_bias[h] as f64;
                let sp = if z > 20.0 { z } else { z.exp().ln_1p() };
                g[h] = (-(w.a_log[h] as f64).exp() * sp).exp();
            }

            let mut o = vec![0.0f64; nh * dv];
            for h in 0..nh {
                let base = h * dv * dk;
                for e in &mut self.ssm[base..base + dv * dk] {
                    *e *= g[h];
                }
                for i in 0..hh {
                    let f = (h % nk) * hh + i;
                    let n2: f64 = k[f * dk..(f + 1) * dk].iter().map(|v| v * v).sum();
                    let inv = 1.0 / (n2 + 1e-6).sqrt();
                    let kh: Vec<f64> = k[f * dk..(f + 1) * dk].iter().map(|&v| v * inv).collect();
                    let z: f64 = (0..dim)
                        .map(|j| w.w_beta[(h * hh + i) * dim + j] as f64 * x[j])
                        .sum();
                    let beta = 1.0 / (1.0 + (-z).exp());
                    for j in 0..dv {
                        let row = &mut self.ssm[base + j * dk..base + (j + 1) * dk];
                        let proj: f64 = row.iter().zip(&kh).map(|(a, b)| a * b).sum();
                        let coeff = beta * (v[(h * hh + i) * dv + j] as f64 - proj);
                        for (r, kk) in row.iter_mut().zip(&kh) {
                            *r += kk * coeff;
                        }
                    }
                }
                for j in 0..dv {
                    let row = &self.ssm[base + j * dk..base + (j + 1) * dk];
                    let qh = &q[(h % nk) * dk..(h % nk + 1) * dk];
                    let n2: f64 = qh.iter().map(|v| v * v).sum();
                    let inv = 1.0 / (n2 + 1e-6).sqrt();
                    o[h * dv + j] = row.iter().zip(qh).map(|(a, &b)| a * b * inv).sum::<f64>()
                        * (dk as f64).powf(-0.5);
                }
            }

            let gate = mv64(&w.wo_gate.to_rows(), dim, &x);
            let mut o: Vec<f64> = o
                .iter()
                .zip(&gate)
                .map(|(o, &g)| o * (g / (1.0 + (-g).exp())))
                .collect();

            let eps = c.norm_eps as f64;
            for h in 0..nh {
                let row = &mut o[h * dv..(h + 1) * dv];
                let ms: f64 = row.iter().map(|v| v * v).sum::<f64>() / dv as f64;
                let scale = 1.0 / (ms + eps).sqrt();
                for (j, v) in row.iter_mut().enumerate() {
                    *v = *v * scale * w.o_norm[h * dv + j] as f64;
                }
            }

            mv64(&w.wo.to_rows(), o.len(), &o)
        }
    }

    fn mv64(w: &[f32], cols: usize, x: &[f64]) -> Vec<f64> {
        w.chunks(cols)
            .map(|row| row.iter().zip(x).map(|(&a, &b)| a as f64 * b).sum())
            .collect()
    }

    fn conv64(hist: &mut [f64], w: &[f32], x: &[f64], width: usize, kernel: usize) -> Vec<f64> {
        let taps = kernel - 1;
        let mut out = vec![0.0; width];
        for (c, o) in out.iter_mut().enumerate() {
            let mut acc = 0.0;
            for t in 0..taps {
                acc += hist[t * width + c] * w[c * kernel + t] as f64;
            }
            acc += x[c] * w[c * kernel + taps] as f64;
            *o = acc / (1.0 + (-acc).exp());
        }
        if taps > 0 {
            hist.copy_within(width.., 0);
            hist[(taps - 1) * width..].copy_from_slice(x);
        }
        out
    }

    #[test]
    fn batch_matches_per_token_at_real_head_geometry() {
        let c = NemoConfig {
            dim: 8,
            gdp_qk_heads: 24,
            gdp_v_heads: 24,
            gdp_qk_dim: 8,
            gdp_v_dim: 64,
            gdp_conv_kernel: 4,
            gdp_householder: 3,
            norm_eps: 1e-5,
            ..Default::default()
        };
        let mut rng = Lcg::new(9);
        let w = weights(&c, &mut rng);
        let xs: Vec<Vec<f32>> = (0..4).map(|_| rng.vec(c.dim, 1.0)).collect();
        let mut st = GdpState::default();
        let single: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| forward(&c, &w, x, &mut st).unwrap())
            .collect();
        let mut st2 = GdpState::default();
        let refs: [&[f32]; 4] = std::array::from_fn(|t| xs[t].as_slice());
        let batch = forward_batch::<4>(&c, &w, &refs, &mut st2).unwrap();
        for t in 0..4 {
            assert_eq!(single[t], batch[t], "token {t}");
        }
        assert_eq!(st.ssm, st2.ssm, "ssm state");
        assert_eq!(st.conv, st2.conv, "conv state");
    }

    #[test]
    fn batch_matches_per_token() {
        let c = cfg();
        let mut rng = Lcg::new(7);
        let w = weights(&c, &mut rng);
        let xs: Vec<Vec<f32>> = (0..4).map(|_| rng.vec(c.dim, 1.0)).collect();
        let mut st = GdpState::default();
        let single: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| forward(&c, &w, x, &mut st).unwrap())
            .collect();
        let mut st2 = GdpState::default();
        let refs: [&[f32]; 4] = std::array::from_fn(|t| xs[t].as_slice());
        let batch = forward_batch::<4>(&c, &w, &refs, &mut st2).unwrap();
        for t in 0..4 {
            assert_eq!(single[t], batch[t], "token {t}");
        }
        assert_eq!(st.ssm, st2.ssm, "ssm state");
        assert_eq!(st.conv, st2.conv, "conv state");
    }

    #[test]
    fn recurrence_matches_f64_reference() {
        let c = cfg();
        let mut rng = Lcg::new(7);
        let w = weights(&c, &mut rng);
        let mut st = GdpState::default();
        let mut reference = Reference::new(&c);
        for t in 0..8 {
            let x = rng.vec(c.dim, 1.0);
            let got = forward(&c, &w, &x, &mut st).unwrap();
            let want = reference.step(&c, &w, &x);
            for (g, r) in got.iter().zip(&want) {
                let err = (*g as f64 - r).abs();
                assert!(
                    err <= 1e-4 * r.abs() + 1e-6,
                    "token {t}: {g} vs {r} (err {err})"
                );
            }
        }
    }

    #[test]
    fn householder_factor_spectrum_and_involution() {
        // Exactly normalized: the 1e-6 floor is a stability detail tested elsewhere.
        let k = l2_normalize(&[0.3, -0.7, 0.2, 0.5], 0.0);
        let norm = dot(&k, &k).sqrt();
        let k: Vec<f32> = k.iter().map(|v| v / norm).collect();
        let apply = |row: &[f32], beta: f32| {
            let mut r = row.to_vec();
            delta_update_row(&mut r, &k, beta, 0.0);
            r
        };

        // Along k the eigenvalue is 1 - beta; the orthogonal complement is fixed.
        for &beta in &[0.25f32, 0.5, 2.0] {
            let r = apply(&k, beta);
            for j in 0..k.len() {
                assert!((r[j] - (1.0 - beta) * k[j]).abs() < 1e-6, "beta {beta}");
            }
        }
        let mut w = vec![1.0, 1.0, 1.0, 1.0];
        let proj = dot(&w, &k);
        for j in 0..w.len() {
            w[j] -= proj * k[j];
        }
        let r = apply(&w, 0.5);
        for j in 0..w.len() {
            assert!((r[j] - w[j]).abs() < 1e-6);
        }

        // beta = 2 is a true Householder reflector: orthogonal and involutive.
        let mut e = vec![0.0; k.len()];
        e[1] = 1.0;
        let p = apply(&e, 2.0);
        let pp = apply(&p, 2.0);
        for j in 0..k.len() {
            assert!((pp[j] - e[j]).abs() < 1e-6, "not involutive");
        }
        assert!((dot(&p, &p) - dot(&e, &e)).abs() < 1e-6, "not orthogonal");

        // beta in (0, 1) is a contraction: the norm never grows.
        let p = apply(&e, 0.5);
        assert!(dot(&p, &p) <= dot(&e, &e) + 1e-6, "not a contraction");
    }

    #[test]
    fn householder_order_is_recorded() {
        let ks = [
            l2_normalize(&[1.0, 0.2, -0.3], DELTA_EPS),
            l2_normalize(&[-0.4, 0.9, 0.1], DELTA_EPS),
            l2_normalize(&[0.2, -0.1, 0.8], DELTA_EPS),
        ];
        let vs = [0.7f32, -0.2, 0.4];
        let betas = [0.3f32, 0.6, 0.8];
        let mut ascending = vec![0.5f32, -0.3, 0.2];
        let mut descending = ascending.clone();
        for i in 0..3 {
            delta_update_row(&mut ascending, &ks[i], betas[i], vs[i]);
        }
        for i in (0..3).rev() {
            delta_update_row(&mut descending, &ks[i], betas[i], vs[i]);
        }
        assert!(
            ascending
                .iter()
                .zip(&descending)
                .any(|(a, b)| (a - b).abs() > 1e-4),
            "factor order did not change the result: {ascending:?} vs {descending:?}"
        );
    }

    #[test]
    fn conv_is_causal_with_window_kernel() {
        let kernel = 4;
        let width = 3;
        let w: Vec<f32> = (0..width * kernel).map(|i| 0.1 + i as f32 * 0.05).collect();
        let run = |tokens: &[Vec<f32>]| {
            let mut hist = vec![0.0f32; (kernel - 1) * width];
            let mut last = Vec::new();
            for t in tokens {
                last = conv_stream(&mut hist, &w, t, kernel);
            }
            last
        };
        let toks: Vec<Vec<f32>> = vec![
            vec![1.0, 2.0, 3.0],
            vec![-1.0, 0.5, 2.0],
            vec![0.2, -0.3, 0.7],
            vec![0.9, 0.1, -0.4],
        ];
        // One token older than the window must not change the last output.
        let y1 = run(&toks);
        let mut shifted = vec![vec![5.0, -2.0, 1.0]];
        shifted.extend(toks.clone());
        let y2 = run(&shifted);
        for j in 0..width {
            assert!((y1[j] - y2[j]).abs() < 1e-6, "conv is not causal");
        }

        // Chunked convolution equals the per-token sliding window.
        let seq: Vec<Vec<f32>> = (0..6)
            .map(|t| vec![t as f32 + 0.5, 1.0 - t as f32, (t as f32) * 0.3 - 1.0])
            .collect();
        let mut hist = vec![0.0f32; (kernel - 1) * width];
        for t in 0..seq.len() {
            let got = conv_stream(&mut hist, &w, &seq[t], kernel);
            for c in 0..width {
                let mut want = 0.0f32;
                for tap in 0..kernel {
                    let idx = t as isize - (kernel - 1 - tap) as isize;
                    let xv = if idx < 0 { 0.0 } else { seq[idx as usize][c] };
                    want += xv * w[c * kernel + tap];
                }
                let want = silu(want);
                assert!((got[c] - want).abs() < 1e-6, "token {t} channel {c}");
            }
        }
    }

    #[test]
    fn state_rewind_is_exact() {
        let c = cfg();
        let mut rng = Lcg::new(3);
        let w = weights(&c, &mut rng);
        let x0 = rng.vec(c.dim, 1.0);
        let x1 = rng.vec(c.dim, 1.0);
        let x2 = rng.vec(c.dim, 1.0);
        let mut st = GdpState::default();
        forward(&c, &w, &x0, &mut st).unwrap();
        let saved = st.clone();
        let y1 = forward(&c, &w, &x1, &mut st).unwrap();
        let y2 = forward(&c, &w, &x2, &mut st).unwrap();

        st = saved.clone();
        assert_eq!(forward(&c, &w, &x1, &mut st).unwrap(), y1);
        assert_eq!(forward(&c, &w, &x2, &mut st).unwrap(), y2);

        let mut replay = saved;
        forward(&c, &w, &x1, &mut replay).unwrap();
        forward(&c, &w, &x2, &mut replay).unwrap();
        assert_eq!(st.ssm, replay.ssm);
        assert_eq!(st.conv, replay.conv);
    }

    #[test]
    fn zero_value_update_is_a_contraction() {
        let c = cfg();
        let mut rng = Lcg::new(11);
        let mut w = weights(&c, &mut rng);
        let vw = c.gdp_householder * c.gdp_v_heads * c.gdp_v_dim;
        w.wv = Proj::F32(Rows4::from_rows(vw, c.dim, vec![0.0; vw * c.dim]));
        let mut st = GdpState::default();
        let mut prev = f64::INFINITY;
        for _ in 0..6 {
            let x = rng.vec(c.dim, 1.0);
            forward(&c, &w, &x, &mut st).unwrap();
            let norm = st
                .ssm
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt();
            assert!(norm <= prev + 1e-5, "state norm grew: {norm} > {prev}");
            prev = norm;
        }
    }

    #[test]
    fn zero_key_stays_finite() {
        let c = cfg();
        let mut rng = Lcg::new(5);
        let mut w = weights(&c, &mut rng);
        let kw = c.gdp_householder * c.gdp_qk_heads * c.gdp_qk_dim;
        w.wk = Proj::F32(Rows4::from_rows(kw, c.dim, vec![0.0; kw * c.dim]));
        w.conv_k.fill(0.0);
        let mut st = GdpState::default();
        for _ in 0..3 {
            let x = rng.vec(c.dim, 1.0);
            let y = forward(&c, &w, &x, &mut st).unwrap();
            assert!(y.iter().all(|v| v.is_finite()), "zero k produced {y:?}");
            assert!(st.ssm.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn rejects_bad_shapes() {
        let c = cfg();
        let mut rng = Lcg::new(1);
        let w = weights(&c, &mut rng);
        let mut st = GdpState::default();
        assert!(forward(&c, &w, &[0.0; 2], &mut st).is_err());
        let mut bad = weights(&c, &mut rng);
        let ow = c.gdp_v_heads * c.gdp_v_dim;
        bad.wo = Proj::F32(Rows4::from_rows(c.dim, ow + 4, vec![0.0; c.dim * (ow + 4)]));
        assert!(forward(&c, &bad, &vec![0.0; c.dim], &mut st).is_err());
        let mut bad_state = GdpState {
            ssm: vec![0.0; 1],
            conv: Vec::new(),
        };
        assert!(forward(&c, &w, &vec![0.0; c.dim], &mut bad_state).is_err());
    }

    /// Bit-identity contract of the packed-Exact path: a packed projection
    /// must dot to the same bits as the f32 projection the default load path
    /// builds. Synthetic weights use F32/BF16 encodings, which need no
    /// quantizer, so this pins the machinery (dispatch, interleave layout,
    /// accumulation order) without one; the real quant types are pinned by
    /// `packed_exact_matches_f32_on_real_gguf_projections` below.
    #[test]
    fn packed_exact_matches_f32_projection_synthetic() {
        let mut rng = Lcg::new(77);
        let (rows, cols) = (8, 256);
        let w = rng.vec(rows * cols, 1.0);
        let x = rng.vec(cols, 1.0);
        let x1 = rng.vec(cols, 1.0);
        let x2 = rng.vec(cols, 1.0);
        let x3 = rng.vec(cols, 1.0);
        let xs: [&[f32]; 4] = [&x, &x1, &x2, &x3];

        let f32_bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        // BF16 rows round-trip exactly through the encode/decode pair, so
        // both sides must be built from the same BF16-rounded values.
        let wq: Vec<f32> = w
            .iter()
            .map(|v| f32::from_bits((v.to_bits() >> 16) << 16))
            .collect();
        let bf_bytes: Vec<u8> = wq
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();

        for (ty, f32w, bytes, label) in [
            (crate::quant::GgmlType::F32, w.clone(), f32_bytes, "f32"),
            (crate::quant::GgmlType::Bf16, wq, bf_bytes, "bf16"),
        ] {
            let f32_proj = Proj::F32(Rows4::from_rows(rows, cols, f32w));
            let packed = Proj::Packed(PackedW::new(ty, bytes, rows, cols, PackedMode::Exact));
            for g in 0..rows / 4 {
                let a = f32_proj.group_dot(g, &x, None, None);
                let b = packed.group_dot(g, &x, None, None);
                assert_eq!(
                    a.map(f32::to_bits),
                    b.map(f32::to_bits),
                    "{label} group_dot g={g}"
                );
                let ta = f32_proj.group_dot_tokens::<4>(g, &xs, &[]);
                let tb = packed.group_dot_tokens::<4>(g, &xs, &[]);
                for t in 0..4 {
                    assert_eq!(
                        ta[t].map(f32::to_bits),
                        tb[t].map(f32::to_bits),
                        "{label} group_dot_tokens g={g} t={t}"
                    );
                }
            }
        }
    }

    /// Real-data pin of the same contract on the actual quant types (Q4_K,
    /// Q5_K, ...): packed-Exact projections must dot to the same bits as the
    /// f32 projections built from the same tensor. Row permutation is skipped
    /// on both sides (it is an orthogonal layout transform each representation
    /// applies at load), so both sides stay in GGUF row order. Tensors over
    /// 32 MiB are skipped to keep the test fast.
    ///
    /// `NEMO_TEST_CKPT=<model.gguf> cargo test --release packed_exact_matches_f32_on_real_gguf -- --ignored --nocapture`
    #[test]
    #[ignore = "needs a real NemoChonk GGUF in NEMO_TEST_CKPT"]
    fn packed_exact_matches_f32_on_real_gguf_projections() {
        let Ok(path) = std::env::var("NEMO_TEST_CKPT") else {
            eprintln!("NEMO_TEST_CKPT is unset; skipping the real-GGUF packed test");
            return;
        };
        let g = lm_loader::Gguf::open(std::path::Path::new(&path)).expect("open the real GGUF");
        let mut rng = Lcg::new(99);
        let mut names: Vec<&String> = g.tensors.keys().collect();
        names.sort();
        let mut per_type: std::collections::HashMap<u8, usize> = std::collections::HashMap::new();
        let mut checked = 0usize;
        for name in names {
            let info = &g.tensors[name];
            let ty = info.ty;
            let k_typed = matches!(
                ty,
                crate::quant::GgmlType::Q4K
                    | crate::quant::GgmlType::Q5K
                    | crate::quant::GgmlType::Q6K
            );
            let encodable = k_typed
                || matches!(
                    ty,
                    crate::quant::GgmlType::Bf16 | crate::quant::GgmlType::F32
                );
            // The converter pads shapes with trailing unit dims (rank 4), so
            // collapse those before reading the matrix shape. ggml order:
            // dims[0] is the contiguous (row-length) dimension.
            let shape: Vec<u64> = info.dims.iter().copied().filter(|&d| d > 1).collect();
            if !encodable || shape.len() != 2 || info.nbytes > 32 << 20 {
                continue;
            }
            let (cols, rows) = (shape[0] as usize, shape[1] as usize);
            if rows % 4 != 0 || (k_typed && cols % 256 != 0) {
                continue;
            }
            let seen = per_type.entry(ty as u8).or_insert(0);
            if *seen >= 2 {
                continue;
            }
            *seen += 1;

            let raw = g.read_tensor_all(info).expect("read tensor").into_owned();
            let f32w = g.dequant_tensor(info).expect("dequant tensor");
            let f32_proj = Proj::F32(Rows4::from_rows(rows, cols, f32w));
            let packed = Proj::Packed(PackedW::new(ty, raw, rows, cols, PackedMode::Exact));
            let x = rng.vec(cols, 1.0);
            let x1 = rng.vec(cols, 1.0);
            let x2 = rng.vec(cols, 1.0);
            let x3 = rng.vec(cols, 1.0);
            let xs: [&[f32]; 4] = [&x, &x1, &x2, &x3];
            for gi in 0..(rows / 4).min(64) {
                let a = f32_proj.group_dot(gi, &x, None, None);
                let b = packed.group_dot(gi, &x, None, None);
                assert_eq!(
                    a.map(f32::to_bits),
                    b.map(f32::to_bits),
                    "{name} group_dot g={gi}"
                );
                let ta = f32_proj.group_dot_tokens::<4>(gi, &xs, &[]);
                let tb = packed.group_dot_tokens::<4>(gi, &xs, &[]);
                for t in 0..4 {
                    assert_eq!(
                        ta[t].map(f32::to_bits),
                        tb[t].map(f32::to_bits),
                        "{name} group_dot_tokens g={gi} t={t}"
                    );
                }
            }
            checked += 1;
        }
        assert!(checked > 0, "no projection tensors matched the filter");
        eprintln!("checked {checked} real projection tensors");
    }

    /// The chunked packed-Exact dot must be bit-identical to the f32 path,
    /// across multiple column chunks (cols=768 exercises three 256-column
    /// chunks and the accumulator carry between them).
    #[test]
    fn chunked_packed_matches_f32() {
        let mut rng = Lcg::new(79);
        let (rows, cols) = (8, 768);
        let w = rng.vec(rows * cols, 1.0);
        let x = rng.vec(cols, 1.0);
        let x1 = rng.vec(cols, 1.0);
        let x2 = rng.vec(cols, 1.0);
        let x3 = rng.vec(cols, 1.0);
        let xs: [&[f32]; 4] = [&x, &x1, &x2, &x3];

        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let p = PackedW::new(
            crate::quant::GgmlType::F32,
            bytes,
            rows,
            cols,
            PackedMode::Exact,
        );
        let f32_proj = Proj::F32(Rows4::from_rows(rows, cols, w));

        for g in 0..rows / 4 {
            let chunked = group_dot_exact_chunked::<4>(&p, g, &xs);
            let f32d = f32_proj.group_dot_tokens::<4>(g, &xs, &[]);
            for t in 0..4 {
                assert_eq!(
                    f32d[t].map(f32::to_bits),
                    chunked[t].map(f32::to_bits),
                    "chunked vs f32 g={g} t={t}"
                );
            }
            let chunked_dot = group_dot_exact_chunked::<1>(&p, g, &[&x])[0];
            let f32_dot = f32_proj.group_dot(g, &x, None, None);
            assert_eq!(
                f32_dot.map(f32::to_bits),
                chunked_dot.map(f32::to_bits),
                "chunked vs f32 group_dot g={g}"
            );
        }
    }

    /// The fused Q6_K head dot must agree with dequant-then-dot within
    /// rounding-level tolerance (FMA + column-lane reduction order differs
    /// from the ascending scalar chain by design). The tolerance scales with
    /// the sum of |w*x| so cancellation-heavy rows do not flake.
    #[test]
    fn fused_head_dot_close_to_dequant_then_dot() {
        let mut rng = Lcg::new(91);
        let (rows, cols) = (8, 512);
        let blocks = rows * (cols / 256);
        let mut data = vec![0u8; blocks * 210];
        for b in data.chunks_exact_mut(210) {
            for x in &mut b[..208] {
                *x = ((rng.f32() + 1.0) * 127.5) as u8;
            }
            b[208..210].copy_from_slice(&[0x00, 0x3C]); // d = f16 1.0
        }
        let p = PackedW::new(
            crate::quant::GgmlType::Q6K,
            data,
            rows,
            cols,
            PackedMode::Exact,
        );
        let x = rng.vec(cols, 1.0);
        let row_bytes = p.row_bytes();
        let mut row_buf = vec![0.0f32; cols];
        for g in 0..rows / 4 {
            let mut got = [0.0f32; 4];
            head_dot_fused_q6k(&p, g, &x, &mut got);
            for r in 0..4 {
                let row = g * 4 + r;
                lm_loader::ggml::dequant(
                    p.ty,
                    &p.data[row * row_bytes..(row + 1) * row_bytes],
                    &mut row_buf,
                )
                .expect("row dequantizes");
                let (mut want, mut abs_sum) = (0.0f32, 0.0f32);
                for j in 0..cols {
                    want += row_buf[j] * x[j];
                    abs_sum += (row_buf[j] * x[j]).abs();
                }
                let tol = 1e-4 * abs_sum + 1e-6;
                assert!(
                    (got[r] - want).abs() <= tol,
                    "g={g} r={r}: fused {} vs ref {} (tol {tol})",
                    got[r],
                    want
                );
            }
        }
    }

    /// Real-GGUF check of the fused head kernel on the actual Q6_K
    /// `output.weight`: sample row groups against the f32 dequantized rows.
    #[test]
    #[ignore]
    fn fused_head_dot_close_on_real_gguf_head() {
        let Ok(path) = std::env::var("NEMO_TEST_CKPT") else {
            eprintln!("NEMO_TEST_CKPT is unset; skipping the real-GGUF fused head test");
            return;
        };
        let g = lm_loader::Gguf::open(std::path::Path::new(&path)).expect("open the real GGUF");
        let info = g.tensor("output.weight").expect("output.weight present");
        let shape: Vec<u64> = info.dims.iter().copied().filter(|&d| d > 1).collect();
        assert_eq!(shape.len(), 2, "output.weight is a matrix");
        let (cols, rows) = (shape[0] as usize, shape[1] as usize);
        assert_eq!(info.ty, crate::quant::GgmlType::Q6K, "head is Q6_K");
        assert_eq!(cols % 256, 0, "dim aligns to Q6_K blocks");
        let raw = g.read_tensor_all(info).expect("read tensor").into_owned();
        let f32w = g.dequant_tensor(info).expect("dequant tensor");
        let p = PackedW::new(info.ty, raw, rows, cols, PackedMode::Exact);
        let mut rng = Lcg::new(93);
        let x = rng.vec(cols, 1.0);
        let mut groups: Vec<usize> = (0..64).collect();
        groups.extend((64..rows / 4).step_by(7919));
        groups.push(rows / 4);
        let mut max_rel = 0.0f32;
        for gi in groups {
            if gi * 4 >= rows {
                continue;
            }
            let mut got = [0.0f32; 4];
            head_dot_fused_q6k(&p, gi, &x, &mut got);
            for r in 0..4 {
                let row = gi * 4 + r;
                if row >= rows {
                    break;
                }
                let (mut want, mut abs_sum) = (0.0f32, 0.0f32);
                for j in 0..cols {
                    let w = f32w[row * cols + j];
                    want += w * x[j];
                    abs_sum += (w * x[j]).abs();
                }
                let tol = 1e-4 * abs_sum + 1e-6;
                let diff = (got[r] - want).abs();
                max_rel = max_rel.max(diff / abs_sum.max(1e-6));
                assert!(
                    diff <= tol,
                    "g={gi} r={r}: fused {} vs ref {} (tol {tol})",
                    got[r],
                    want
                );
            }
        }
        eprintln!("fused head max rel diff vs dequant-then-dot: {max_rel:e}");
    }

    /// The laneq-tiled inner loop must be bit-identical to the broadcast loop
    /// it replaces: same FMA operands per element, ascending j.
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn laneq_tiled_dot_bit_identical_to_broadcast() {
        use std::arch::aarch64::*;
        let mut rng = Lcg::new(89);
        let t_count = 4;
        for cols in [68usize, 67] {
            // 68: exact tiles of 4; 67: tail of 3
            let w: Vec<f32> = (0..cols * 4).map(|_| rng.f32()).collect();
            let xs_vec: Vec<Vec<f32>> = (0..t_count).map(|_| rng.vec(cols, 1.0)).collect();
            let xs: Vec<&[f32]> = xs_vec.iter().map(|x| x.as_slice()).collect();
            let xs_arr: &[&[f32]; 4] = &[xs[0], xs[1], xs[2], xs[3]];
            let init: Vec<[f32; 4]> = (0..t_count)
                .map(|_| rng.vec(4, 1.0).try_into().unwrap())
                .collect();

            // Broadcast loop (the current kernel's inner loop).
            let mut acc_b: [float32x4_t; 4] =
                std::array::from_fn(|t| unsafe { vld1q_f32(init[t].as_ptr()) });
            unsafe {
                for j in 0..cols {
                    let wv = vld1q_f32(w[j * 4..].as_ptr());
                    for (t, a) in acc_b.iter_mut().enumerate() {
                        *a = vfmaq_f32(*a, wv, vdupq_n_f32(xs_arr[t][j]));
                    }
                }
            }
            // Laneq-tiled loop.
            let mut acc_t: [float32x4_t; 4] =
                std::array::from_fn(|t| unsafe { vld1q_f32(init[t].as_ptr()) });
            unsafe { rows4_dot_tokens_laneq::<4>(&w, xs_arr, &mut acc_t) };

            for t in 0..t_count {
                let mut rb = [0.0f32; 4];
                let mut rt = [0.0f32; 4];
                unsafe {
                    vst1q_f32(rb.as_mut_ptr(), acc_b[t]);
                    vst1q_f32(rt.as_mut_ptr(), acc_t[t]);
                }
                assert_eq!(
                    rb.map(f32::to_bits),
                    rt.map(f32::to_bits),
                    "cols={cols} t={t}"
                );
            }
        }
    }

    /// The fused T=1 dequant+dot must be bit-identical to the chunked scratch
    /// path on synthetic Q5_K and Q6_K rows (two 256-value blocks, two groups).
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn fused_dot_qk_bit_identical_to_chunked() {
        let (rows, cols) = (8usize, 512usize);
        let mut rng = Lcg::new(31);
        let x = rng.vec(cols, 1.0);
        let xs: [&[f32]; 1] = [&x];

        // Q5_K: 176 bytes per row per 256-value block.
        let mut data = vec![0u8; rows * 2 * 176];
        for r in 0..rows {
            for c in 0..2 {
                let b = r * 2 * 176 + c * 176;
                let (d, dmin) = if c == 0 {
                    (1.5f32, 0.25f32)
                } else {
                    (-0.75, 0.5)
                };
                data[b..b + 2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
                data[b + 2..b + 4].copy_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
                for i in 4..176 {
                    data[b + i] = rng.byte();
                }
            }
        }
        let p = PackedW::new(
            crate::quant::GgmlType::Q5K,
            data,
            rows,
            cols,
            PackedMode::Exact,
        );
        for g in 0..2 {
            let reference = group_dot_exact_chunked::<1>(&p, g, &xs)[0];
            let fused = fused_dot_qk(&p, g, &x).expect("Q5_K fused path applies");
            for r in 0..4 {
                assert_eq!(
                    fused[r].to_bits(),
                    reference[r].to_bits(),
                    "Q5_K g={g} row={r}"
                );
            }
        }

        // Q6_K: 210 bytes per row per 256-value block.
        let mut data = vec![0u8; rows * 2 * 210];
        for r in 0..rows {
            for c in 0..2 {
                let b = r * 2 * 210 + c * 210;
                for i in 0..208 {
                    data[b + i] = rng.byte();
                }
                let d = if c == 0 { 0.75f32 } else { 1.25 };
                data[b + 208..b + 210].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
            }
        }
        let p = PackedW::new(
            crate::quant::GgmlType::Q6K,
            data,
            rows,
            cols,
            PackedMode::Exact,
        );
        for g in 0..2 {
            let reference = group_dot_exact_chunked::<1>(&p, g, &xs)[0];
            let fused = fused_dot_qk(&p, g, &x).expect("Q6_K fused path applies");
            for r in 0..4 {
                assert_eq!(
                    fused[r].to_bits(),
                    reference[r].to_bits(),
                    "Q6_K g={g} row={r}"
                );
            }
        }
    }

    /// Column-lane accumulation changes the reduction order, so compare with
    /// a tolerance instead of bit-exactly (same situation as the output-head
    /// kernel, which documents ~7e-8 max rel diff).
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn fused_dot_collane_close_to_chunked() {
        let (rows, cols) = (8usize, 512usize);
        let mut rng = Lcg::new(31);
        let x = rng.vec(cols, 1.0);
        let xs: [&[f32]; 1] = [&x];

        let mut data = vec![0u8; rows * 2 * 176];
        for r in 0..rows {
            for c in 0..2 {
                let b = r * 2 * 176 + c * 176;
                let (d, dmin) = if c == 0 {
                    (1.5f32, 0.25f32)
                } else {
                    (-0.75, 0.5)
                };
                data[b..b + 2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
                data[b + 2..b + 4].copy_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
                for i in 4..176 {
                    data[b + i] = rng.byte();
                }
            }
        }
        let p = PackedW::new(
            crate::quant::GgmlType::Q5K,
            data,
            rows,
            cols,
            PackedMode::Exact,
        );
        check_collane_close(&p, &x, &xs, "Q5_K");

        let mut data = vec![0u8; rows * 2 * 210];
        for r in 0..rows {
            for c in 0..2 {
                let b = r * 2 * 210 + c * 210;
                for i in 0..208 {
                    data[b + i] = rng.byte();
                }
                let d = if c == 0 { 0.75f32 } else { 1.25 };
                data[b + 208..b + 210].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
            }
        }
        let p = PackedW::new(
            crate::quant::GgmlType::Q6K,
            data,
            rows,
            cols,
            PackedMode::Exact,
        );
        check_collane_close(&p, &x, &xs, "Q6_K");
    }

    #[cfg(target_arch = "aarch64")]
    fn check_collane_close(p: &PackedW, x: &[f32], xs: &[&[f32]; 1], ty: &str) {
        let mut worst = 0.0f64;
        for g in 0..p.rows() / 4 {
            let reference = group_dot_exact_chunked::<1>(p, g, xs)[0];
            let mut out = [0.0f32; 4];
            // SAFETY: test fixture shapes satisfy the kernel's preconditions.
            unsafe {
                match p.ty {
                    crate::quant::GgmlType::Q5K => fused_dot_q5k_collane(p, g, x, &mut out),
                    crate::quant::GgmlType::Q6K => fused_dot_q6k_collane(p, g, x, &mut out),
                    _ => unreachable!(),
                }
            }
            for r in 0..4 {
                let denom = reference[r].abs().max(out[r].abs()).max(1e-6) as f64;
                let rel = ((out[r] - reference[r]) as f64).abs() / denom;
                worst = worst.max(rel);
            }
        }
        assert!(worst < 1e-5, "{ty} collane max rel diff {worst:e}");
    }
}
