use std::sync::Arc;

use crate::bitext::View;
use crate::counts::{JumpCounts, LexCounts, NULL};
use crate::model::{Hyper, Params};
use crate::priors::DirPriors;

/// What one chain needs besides the corpus view.
#[derive(Clone, Debug)]
pub struct ChainConfig {
    pub seed: u64,
    pub hyper: Hyper,
    /// Iterations of Model 1, 2, 3.
    pub iters: [usize; 3],
    /// 0-based sampler index within the direction.
    pub sampler: u32,
    /// Prior counts of the chain's direction, in the view's ids.
    pub priors: Option<Arc<DirPriors>>,
    /// Add up the normalised conditionals of every sweep of the last model ([`Chain::acc`]).
    pub accumulate: bool,
}

impl ChainConfig {
    /// The weight constants of the chain's direction.
    pub fn params(&self, view: &View<'_>) -> Params {
        Params::with_priors(&self.hyper, view.tgt.n_types() - 1, self.priors.clone())
            .for_corpus(view.tgt.n_tokens(), view.len())
    }
}

/// The state of one chain.
#[derive(Clone, Debug)]
pub struct Chain {
    /// a_j per target token of the view (same offsets as the view's target side); [`EPS`] =
    /// NULL.
    pub align: Vec<u16>,
    pub lex: LexCounts,
    /// Jump counts; consistent with `align` once a Model 2 or 3 sweep has run.
    pub jump: JumpCounts,
    /// R(e, n), `FERT_CATS` per source id; empty unless Model 3 is active.
    pub ratio: Vec<f32>,
    /// The last model that ran (1 if none did: the random start is scored with Model 1).
    pub model: u8,
    /// With [`ChainConfig::accumulate`]: per sampled target token the sum of its normalised
    /// conditionals (I + 1 values, ε last) over the sweeps of the last model, at the offsets
    /// of [`acc_offsets`]; otherwise empty.
    pub acc: Vec<f32>,
}

/// Start of each sentence's accumulator block: J · (I + 1) values for a sentence with both
/// sides non-empty, none otherwise (K + 1 offsets).
pub fn acc_offsets(view: &View<'_>) -> Vec<usize> {
    let mut off = Vec::with_capacity(view.len() + 1);
    let mut at = 0usize;
    off.push(0);
    for k in 0..view.len() {
        let (i, j) = (view.src.line_len(k), view.tgt.line_len(k));
        if i > 0 && j > 0 {
            at += j * (i + 1);
        }
        off.push(at);
    }
    off
}

/// Add w · (1 / Σw) to `acc` (Σw summed left to right, as the decode pass).
#[inline]
pub fn accumulate_into(acc: &mut [f32], w: &[f32]) {
    let total: f32 = w.iter().sum();
    let inv = 1.0 / total;
    for (a, &x) in acc.iter_mut().zip(w) {
        *a += x * inv;
    }
}

/// Fraction of target tokens currently aligned to NULL.
pub fn null_fraction(view: &View<'_>, ch: &Chain) -> f64 {
    let n = view.tgt.n_tokens();
    if n == 0 {
        0.0
    } else {
        f64::from(ch.lex.total(NULL)) / n as f64
    }
}
