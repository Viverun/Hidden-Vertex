# Part 3E: A Second Signal Model, Three-Prong Decays (plan fixed on 2026-12-04, before the run; results added after)

## 1. Purpose

All earlier results use one signal: W' -> XY with X -> qq and Y -> qq (two-prong jets). The signal
events have fewer particles than the background events, and the event-level GAE scores follow the
particle multiplicity N. This study uses a second official signal of the LHCO 2020 R&D dataset, with
three-prong decays (X -> qqq, Y -> qqq). It asks two questions:

1. Do the conclusions transfer to a second signal?
2. Does the complexity explanation predict the GAE scores for a signal with a different multiplicity?

This document gives the method and the predictions. We wrote it before we calculated a value from the
three-prong signal events. We looked only at the structure of the file: 100,000 events, 2,101 columns,
and the label 1 for all events. Section 6 gives the results.

## 2. Inputs

- Signal: `events_anomalydetection_Z_XY_qqq.h5` from Zenodo record 6466204 (the official R&D record;
  MD5 54e123a86143b668f9cb76905152a124). We use the first 5,000 events in file sequence. The file is
  not in git.
- Background: the 5,000 background events of the frozen Part 2 test set. Their latents and Chamfer
  scores come from `results/part3/kaggle/part3d/out/part3d_inputs.npz` (Part 3D).
- Reference: the 20,000 validation background events of Part 3D (latents, Chamfer scores, N and HT).
- Models: the published event-level GAE checkpoints (seeds 0, 1, 2). We do not retrain a model.

The script `scripts/part3e_three_prong.py` calculates, for each signal event, the latents and the
Chamfer scores of the three checkpoints, and N, HT and the leading pT from the full event. It writes
them to `results/part3/three_prong_inputs.npz`. Then it calculates the scores and the AUC values.

## 3. Scores

1. **Particle baselines** with the signs of the paper: mean pT per particle, HT, leading pT and -N.
   We do not change a sign for the new signal.
2. **Raw event-level GAE scores**: Chamfer, latent kNN (k = 20) and latent GMM (8 components), fitted on
   the 180,000 fit latents as in Part 2.
3. **Calibrated scores** as in Part 3D: the percentile of the raw score among the validation events in
   the same N bin (20 quantile bins) or the same nested (N, HT) cell (8 x 8).
4. **Complexity proxy** for each raw score: the median raw score of the validation events in the same
   N bin (20 quantile bins of the validation events). This proxy depends only on N. If the GAE scores
   follow N only, the proxy and the raw score have approximately the same AUC.

The evaluation is the same as in Part 2: seed-averaged AUC, a 98.3% bootstrap interval for the model
scores and a 95% interval for the baselines (1,000 resamples), and the minimum AUC in 10 quantile bins
of HT, N and leading pT. For the gate, the bar is the best particle baseline on this test set.

The study does not include the node-level GAE, the jet-feature scores, the WNAE or the bump hunt.

## 4. Predictions

- **P1 (complexity explanation).** For the kNN and GMM scores, the raw AUC on the three-prong test set
  lies between the AUC of the complexity proxy of the same score and 0.5, with a margin of 0.02 on both
  sides. (A score that follows N plus other variation is on the same side of 0.5 as the proxy, but
  nearer to 0.5. If the signal has more particles than the background, the proxy AUC is above 0.5, and
  P1 then predicts a raw AUC above 0.5.)
- **P2.** The N-calibrated kNN and GMM scores have an AUC from 0.45 to 0.55. (The calibrated scores
  hold no information about this signal at fixed N.)
- **P3.** No score passes the gate.
- There is no prediction for the Chamfer score, for the particle baselines and for the sign of the raw
  GAE AUC values.

We also calculate the proxy AUC for the two-prong signal of the paper. This is not a prediction,
because the two-prong results are known. It shows how well the proxy works where the answer is known.

## 5. Rules

- We do not use test labels to select a bin count, a score, a sign or the signal events.
- We stop and do not calculate an AUC if one of these checks fails:
  - The recalculated raw kNN scores of the background test events differ from the stored scores by
    more than 1e-6.
  - More than 2% of the selected signal events have more than 350 particles (the model input limit;
    the same limit as the Part 2 cache).
  - A selected signal event has a label that is not 1.
- We report all scores, whatever the result.

## 5a. Change to P1 before the run

The first version of P1 said: the raw AUC is within 0.05 of the proxy AUC. We ran the script on 200
fake signal events to test the code. That run also printed the two-prong reference values (raw / proxy:
kNN 0.401 / 0.281, GMM 0.436 / 0.281, Chamfer 0.428 / 0.391). They showed that the first version was
wrong even for the known signal: the proxy depends only on N and has no other variation, thus its AUC is
farther from 0.5. We changed P1 to the version in Section 4 before we calculated a value from the
three-prong signal events. The two-prong reference values agree with the new P1.

## 6. Results (calculated on 2026-12-04)

**Result: the GAE scores are inverted for the three-prong signal too, and they stay inverted at fixed
N and at fixed (N, HT). P1 occurred for GMM only, P2 failed, P3 occurred.**

- Raw files: `results/part3/three_prong.md` and `results/part3/three_prong.json`.
- Signal inputs (latents, Chamfer scores, N, HT, leading pT of the 5,000 signal events):
  `results/part3/three_prong_inputs.npz`. With this file, step 2 of the script runs without the HDF5 file.

### 6.1 Checks

- The recalculated raw kNN scores of the background test events are equal to the stored scores
  (maximum difference 5e-15).
- 1 of the 5,000 signal events has more than 350 particles (limit: 100).
- All selected signal events have the label 1.

### 6.2 AUC values

Median multiplicity: background 177, signal 163. Seed-averaged AUC, with the 98.3% interval (model
scores) or the 95% interval (baselines).

| Score | Raw | N proxy | N-calibrated | (N, HT)-calibrated |
|---|---|---|---|---|
| Chamfer | 0.351 (0.339-0.363) | 0.332 | 0.383 (0.370-0.395) | 0.358 (0.345-0.369) |
| kNN | 0.394 (0.382-0.405) | 0.427 | 0.418 (0.406-0.429) | 0.400 (0.388-0.411) |
| GMM | 0.425 (0.414-0.437) | 0.430 | 0.446 (0.435-0.458) | 0.420 (0.409-0.431) |

| Baseline | AUC | Minimum within-bin AUC |
|---|---|---|
| HT | 0.805 (0.796-0.814) | 0.364 |
| mean pT per particle | 0.697 (0.687-0.709) | 0.445 |
| -N | 0.564 (0.552-0.576) | 0.242 |
| leading pT | 0.482 (0.471-0.493) | 0.331 |

The bar of the gate is HT (0.805). No score passes the gate.

### 6.3 Predictions

- P1: kNN failed (raw 0.394, proxy 0.427; the raw AUC is farther from 0.5 than the proxy AUC by more
  than 0.02). GMM occurred (raw 0.425, proxy 0.430).
- P2 failed: the N-calibrated kNN and GMM AUC values are 0.418 and 0.446, below 0.45.
- P3 occurred: no score passes the gate.

### 6.4 Interpretation

- The three-prong signal is nearer to the background in N than the two-prong signal (-N: 0.564
  against 0.715). But the raw GAE scores are as inverted as for the two-prong signal, and the Chamfer
  score is more inverted (0.351 against 0.428).
- At fixed N, and at fixed N and HT, the scores stay below chance (0.36 to 0.45). For this signal, most
  of the inversion is not explained by N or HT.
- Thus the conclusion of the paper becomes stronger: complexity, as measured by N and HT, is at most a
  partial explanation of the inversion. This study does not identify the other cause.
- The best training-free baseline depends on the signal: mean pT per particle for the two-prong signal
  (0.811), HT for the three-prong signal (0.805). Both baselines must be reported.

### 6.5 Deviations

- We added this study after an internal review of the paper and after all other results were known.
- We changed P1 before the run (Section 5a).
- There were no other deviations from Sections 3 to 5.
