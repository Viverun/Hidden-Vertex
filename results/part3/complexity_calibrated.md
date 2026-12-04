# Part 3D: complexity-calibrated scores

Plan: `docs/PART3D_COMPLEXITY_CALIBRATED.md` (fixed before the run). Seed-averaged test AUC; 98.3% bootstrap interval for model scores, 95% for the bar.

| Score | AUC | interval | min. within-bin (all) | min. within-bin (N) | seeds 0 / 1 / 2 |
|---|---|---|---|---|---|
| mean pT per particle | 0.811 | 0.803-0.821 | 0.599 | 0.683 | - |
| chamfer | raw | 0.428 | 0.415-0.442 | 0.311 | 0.408 | 0.419 / 0.433 / 0.432 |
| chamfer | N-calibrated | 0.451 | 0.438-0.464 | 0.355 | 0.419 | 0.444 / 0.454 / 0.456 |
| chamfer | (N,HT)-calibrated | 0.431 | 0.417-0.443 | 0.379 | 0.396 | 0.424 / 0.435 / 0.434 |
| knn | raw | 0.401 | 0.389-0.412 | 0.281 | 0.428 | 0.405 / 0.397 / 0.401 |
| knn | N-calibrated | 0.462 | 0.451-0.474 | 0.376 | 0.428 | 0.469 / 0.457 / 0.461 |
| knn | (N,HT)-calibrated | 0.460 | 0.449-0.471 | 0.413 | 0.439 | 0.468 / 0.448 / 0.465 |
| gmm | raw | 0.436 | 0.426-0.448 | 0.308 | 0.472 | 0.448 / 0.427 / 0.434 |
| gmm | N-calibrated | 0.496 | 0.486-0.507 | 0.404 | 0.473 | 0.510 / 0.488 / 0.492 |
| gmm | (N,HT)-calibrated | 0.482 | 0.471-0.493 | 0.428 | 0.440 | 0.495 / 0.468 / 0.483 |
| knn | N-stratified | 0.455 | 0.444-0.467 | 0.356 | 0.466 | 0.459 / 0.457 / 0.451 |

Gate: bar 0.811 (mean pT per particle); passed: False.

Checks (stored vs recalculated test AUC; max |kNN difference|):

- seed 0: auc_stored_chamfer 0.4194, auc_stored_knn 0.4049, auc_stored_gmm 0.4483, auc_recalc_chamfer 0.4194, auc_recalc_knn 0.4049, auc_recalc_gmm 0.4483, max_abs_diff_knn 4.108e-15
- seed 1: auc_stored_chamfer 0.4327, auc_stored_knn 0.3971, auc_stored_gmm 0.4267, auc_recalc_chamfer 0.4327, auc_recalc_knn 0.3971, auc_recalc_gmm 0.4267, max_abs_diff_knn 4.885e-15
- seed 2: auc_stored_chamfer 0.4321, auc_stored_knn 0.4007, auc_stored_gmm 0.434, auc_recalc_chamfer 0.4321, auc_recalc_knn 0.4007, auc_recalc_gmm 0.434, max_abs_diff_knn 4.663e-15
