# Part 3D: Complexity-Calibrated Scores (plan fixed on 2026-12-04, before the run; results added after)

## 1. Purpose

The event-level GAE scores follow the particle multiplicity N. When we match the background to the
signal in N, the scores move to chance (AUC 0.46 to 0.50). A reviewer can ask a different question: does
a direct complexity correction of the score make a useful detector? Serrà et al. (2020) used such a
correction for likelihood scores on images. This study tests a correction of that type.

This document gives the method and the predictions. We wrote it before we calculated a calibrated
score. Section 6 gives the results.

## 2. Inputs

- The published checkpoints of the event-level GAE (seeds 0, 1, 2):
  `huggingface.co/Viverun/lhco-rnd-event-gae`. They give the same test AUC values as the paper.
- The frozen Part 2 test set: 5,000 background and 5,000 signal events.
- The validation slice: the last 20,000 events of the background training sample. The kNN and GMM
  scorers do not use these events. The training used them only for early stopping.
- The fit set: the first 180,000 events of the background training sample. The kNN and GMM scorers
  use their latents as the reference.

The Kaggle kernel `scripts/kaggle/part3d_complexity.py` calculates these values:

- the latents and the Chamfer scores of the test events and of the validation events,
- N, HT and the leading pT of every test, validation and fit event.

The kernel does not calculate an AUC. The script `scripts/part3d_complexity_calibrated.py` calculates
the scores and the AUC values locally.

## 3. Scores

The raw scores are the Part 2 scores: Chamfer, latent kNN (k = 20) and latent GMM (8 components, full
covariance). We fit kNN and GMM on the 180,000 fit latents, as in Part 2.

1. **N-calibrated score (primary).** Make 20 quantile bins of N from the validation events. For a test
   event in bin b, the calibrated score is the fraction of validation events in bin b with a raw score
   that is less than or equal to the raw score of the test event. An event outside the range of the
   validation events goes to the nearest end bin. This score is the percentile of the raw score in
   background events with the same N.
2. **(N, HT)-calibrated score (secondary).** Make 8 quantile bins of N from the validation events. In
   each N bin, make 8 quantile bins of HT from the validation events of that bin. Then calibrate as in
   item 1, in the 64 cells.
3. **N-stratified kNN.** Make 10 quantile bins of N from the fit events. For a test event, calculate
   the kNN score (k = 20) only with the fit latents in the same N bin. Use the latent standardization
   of Part 2 (mean and standard deviation of all fit latents).

We apply items 1 and 2 to Chamfer, kNN and GMM, and item 3 to kNN only. Thus there are seven scores.
For each score, a higher value means "more anomalous".

The evaluation is the same as in Part 2:

- the seed-averaged AUC on the test set,
- a 98.3% percentile-bootstrap interval (1,000 resamples of test events),
- the minimum AUC in 10 quantile bins of HT, N and leading pT,
- the gate, with the bar 0.811 (mean pT per particle).

## 4. Predictions

- **P1.** Suppose that complexity causes the inversion, and that the latent holds signal information
  that complexity hides. Then the N-calibrated kNN and GMM scores have an AUC of 0.55 or more.
- **P2 (expected result).** At fixed N, the AUC of kNN and GMM is 0.42 to 0.51 (Figure 3 of the paper).
  After matching in N, it is 0.46 to 0.50. Thus we expect N-calibrated kNN and GMM AUC values of 0.45 to
  0.50, and no score that passes the gate.
- There is no prediction for the Chamfer rows and for the N-stratified kNN.

## 5. Rules

- We do not use test labels to select a bin count, a score or a sign.
- We stop and do not calculate an AUC if one of these checks fails:
  - the recalculated Chamfer test scores differ from the stored test scores by more than 1e-4,
  - the recalculated latents of the first 2,048 fit events differ from `latents_fit.npy` by more
    than 1e-3,
  - the h5 rows of the test events are different from the stored rows.
- We report all seven scores, whatever the result.
- We refit the GMM locally. Thus the raw GMM AUC can be slightly different from the paper. The results
  table gives the raw AUC of each score next to the calibrated AUC.

## 6. Results (calculated on 2026-12-04)

**Result: the prediction P1 failed and the expected result P2 occurred. No calibrated score passes the
gate.** A complexity calibration moves the scores towards chance, but not above it.

- Raw files: `results/part3/complexity_calibrated.md` and `results/part3/complexity_calibrated.json`.
- Kaggle inputs: `results/part3/kaggle/part3d/out/part3d_inputs.npz` (kernel
  `hidden-vertex-part3d-complexity`, version 1).

### 6.1 Checks

All checks of Section 5 passed for the three seeds:

- The recalculated Chamfer test scores are equal to the stored scores (maximum difference 0.0).
- The recalculated latents of the first 2,048 fit events are equal to `latents_fit.npy` (maximum
  difference 0.0).
- The recalculated raw kNN and GMM test AUC values are equal to the stored values for each seed.

### 6.2 AUC values

The table gives the seed-averaged test AUC, the 98.3% interval and the minimum within-bin AUC over the
bins of HT, N and leading pT.

| Score | Raw AUC | N-calibrated | (N, HT)-calibrated |
|---|---|---|---|
| Chamfer | 0.428 | 0.451 (0.438-0.464), min. 0.355 | 0.431 (0.417-0.443), min. 0.379 |
| kNN | 0.401 | 0.462 (0.451-0.474), min. 0.376 | 0.460 (0.449-0.471), min. 0.413 |
| GMM | 0.436 | 0.496 (0.486-0.507), min. 0.404 | 0.482 (0.471-0.493), min. 0.428 |
| kNN, N-stratified | - | 0.455 (0.444-0.467), min. 0.356 | - |

The bar is 0.811 (mean pT per particle). The per-seed AUC values of the calibrated scores are in the
range 0.424 to 0.510.

### 6.3 Interpretation

- P1 failed: the N-calibrated kNN and GMM AUC values are 0.462 and 0.496, not 0.55 or more.
- P2 occurred: the N-calibrated kNN and GMM AUC values are in the range 0.45 to 0.50.
- The calibrated values are near the matched values of Part 3C (0.461 and 0.495). This is as expected:
  both methods remove the dependence on N. What remains is the ranking of events at fixed N, and at
  fixed N the kNN score is below chance.
- Thus a complexity correction of the Serrà type does not make a detector from these latents. The
  latents do not hold signal information that complexity hides.

### 6.4 Deviations

- We added this study after an internal review of the paper and after all other results were known.
  Section 4 used these results to set the expected range P2.
- There were no other deviations from Sections 3 to 5.
