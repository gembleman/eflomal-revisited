use std::fs::File;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::Arc;

use fs4::FileExt;
use memmap2::MmapMut;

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
    pub accumulate: Storage,
    pub spill_dir: Option<Arc<Path>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    Memory,
    Disk,
    None,
}

impl Storage {
    pub fn name(self) -> &'static str {
        match self {
            Storage::Memory => "memory",
            Storage::Disk => "disk",
            Storage::None => "none",
        }
    }
}

#[derive(Debug)]
pub enum Acc {
    Memory(Vec<f32>),
    Disk { map: MmapMut, _file: File },
}

impl Default for Acc {
    fn default() -> Self {
        Acc::Memory(Vec::new())
    }
}

impl Acc {
    pub fn zeroed(len: usize, storage: Storage, spill_dir: Option<&Path>) -> std::io::Result<Acc> {
        if storage != Storage::Disk || len == 0 {
            return Ok(Acc::Memory(vec![0.0; len]));
        }
        let dir = spill_dir.ok_or_else(|| std::io::Error::other("no spill directory"))?;
        let file = tempfile::tempfile_in(dir)?;
        file.allocate(4 * len as u64)?;
        let map = unsafe { MmapMut::map_mut(&file)? };
        Ok(Acc::Disk { map, _file: file })
    }

    pub fn storage(&self) -> Storage {
        match self {
            Acc::Memory(v) if v.is_empty() => Storage::None,
            Acc::Memory(_) => Storage::Memory,
            Acc::Disk { .. } => Storage::Disk,
        }
    }
}

impl Deref for Acc {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        match self {
            Acc::Memory(v) => v,
            Acc::Disk { map, .. } => bytemuck::cast_slice(map),
        }
    }
}

impl DerefMut for Acc {
    fn deref_mut(&mut self) -> &mut [f32] {
        match self {
            Acc::Memory(v) => v,
            Acc::Disk { map, .. } => bytemuck::cast_slice_mut(map),
        }
    }
}

impl PartialEq for Acc {
    fn eq(&self, other: &Acc) -> bool {
        **self == **other
    }
}

impl ChainConfig {
    /// The weight constants of the chain's direction.
    pub fn params(&self, view: &View<'_>) -> Params {
        Params::with_priors(&self.hyper, view.tgt.n_types() - 1, self.priors.clone())
            .for_corpus(view.tgt.n_tokens(), view.len())
    }
}

/// The state of one chain.
#[derive(Debug)]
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
    pub acc: Acc,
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
