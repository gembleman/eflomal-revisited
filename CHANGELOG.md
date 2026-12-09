# Changelog

## Unreleased

- The default sampler is the exact sequential Gibbs sampler of the paper (§2.3); the block-parallel
  sampler is an opt-in approximation (`--block-sampler`, Python `exact=False`; `--exact` is gone).
- Links are decoded as in Eq. 22: the argmax of the normalised conditional averaged over all samplers
  and all sweeps of the last model; the extra final pass is gone. Above `--accumulate-limit` a default
  run warns and averages each sampler's final-state conditional only (the chain's end state, not Eq. 22;
  `--accumulate` refuses, `--no-accumulate` always does so).
- A corpus whose Eq. 22 accumulator exceeds `--accumulate-limit` no longer falls back by default: the
  accumulators go to one unnamed temporary file per chain in `--spill-dir` (Python `spill_dir`, default
  the system temporary directory), memory-mapped, with the same arithmetic and byte-identical output,
  so private memory stays bounded. This needs the accumulator size plus 1 GiB free and a directory that
  is not a Linux tmpfs; otherwise the final-state warning and `--accumulate` error remain.
- Rust API: `exact: bool` is `sampler: Sampler`, `accumulate: Option<bool>` is
  `estimator: Option<Estimator>` (`Eq22` / `FinalState`), plus `spill_dir`; `Trained.decoding` reports
  the sampler, estimator, sweeps per chain, samplers and accumulator storage (memory / disk / none)
  that were used, `eflomalr` prints it unless `-q`, Python has `Model.training_decoding` and
  `Alignments.decoding` (`None` for `align --fast`).
- Scores are −mean ln of the Eq. 22 probability of the chosen link (never negative) and are no longer
  appended to the Pharaoh text: `train --scores` writes `PREFIX.<dir>.scores`, `align --scores` writes
  `OUTPUT.scores`, Python has `Alignments.score(i)` and `Alignments.write_scores(path)`. `--score-model`
  / `score_model` are removed.
- `align --fast`: ties give the lowest position as in the plain recursion; one J x (I+1) matrix per
  pair instead of four, and a pair needing more than 256 MB is an error naming its line.
- `eflomal_core::oracle` is now test-only (the plain reference sampler); its production items moved:
  `ChainConfig`, `Chain`, `acc_offsets`, `accumulate_into`, `null_fraction` to `chain`; the count
  builders to `counts`; `last_model` to `model`; `chain_of` to `rng`.

## 0.1.0 (2026-11-21)

First public release.

- eflomal's models (IBM Model 1, HMM-like jumps, fertility) trained by collapsed Gibbs sampling,
  with eflomal's defaults, iteration schedule, NULL prior, priors files and makepriors.
- Deterministic for a seed at any thread count; parallel within each sampler as well as across
  samplers and directions; `--exact` for the sequential sampler.
- Symmetrisation byte-identical to fast_align's `atools`.
- Saved models: `align` (sampling with the model as priors) and `align --fast` (exact HMM decode,
  independent of the batch).
- `--segment auto` prefix stemming chosen from the corpus size (default); `estimate` reports the
  choice and the measurements behind it.
- Python package `eflomalr` (abi3, Python ≥ 3.9) with the same command line as the native binary.
