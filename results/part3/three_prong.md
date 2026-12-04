# Part 3E: three-prong signal

Plan: `docs/PART3E_THREE_PRONG.md` (fixed before the run). Test set: the 5,000 frozen background test events and the first 5,000 three-prong signal events. Seed-averaged AUC; 98.3% interval for model scores and proxies, 95% for baselines.

Median multiplicity: background 177, signal 163. Signal events with more than 350 particles: 1.

| Score | AUC | interval | min. within-bin | seeds 0 / 1 / 2 |
|---|---|---|---|---|
| mean pT per particle | 0.697 | 0.687-0.709 | 0.445 | - |
| HT | 0.805 | 0.796-0.814 | 0.364 | - |
| leading pT | 0.482 | 0.471-0.493 | 0.331 | - |
| -N | 0.564 | 0.552-0.576 | 0.242 | - |
| chamfer | raw | 0.351 | 0.339-0.363 | 0.225 | 0.342 / 0.355 / 0.355 |
| chamfer | N-proxy | 0.332 | 0.321-0.344 | 0.232 | 0.332 / 0.333 / 0.331 |
| chamfer | N-calibrated | 0.383 | 0.370-0.395 | 0.266 | 0.375 / 0.387 / 0.386 |
| chamfer | (N,HT)-calibrated | 0.358 | 0.345-0.369 | 0.284 | 0.347 / 0.364 / 0.361 |
| knn | raw | 0.394 | 0.382-0.405 | 0.271 | 0.390 / 0.389 / 0.403 |
| knn | N-proxy | 0.427 | 0.413-0.441 | 0.244 | 0.420 / 0.425 / 0.436 |
| knn | N-calibrated | 0.418 | 0.406-0.429 | 0.325 | 0.415 / 0.414 / 0.424 |
| knn | (N,HT)-calibrated | 0.400 | 0.388-0.411 | 0.342 | 0.397 / 0.388 / 0.414 |
| gmm | raw | 0.425 | 0.414-0.437 | 0.300 | 0.436 / 0.410 / 0.431 |
| gmm | N-proxy | 0.430 | 0.416-0.443 | 0.245 | 0.436 / 0.416 / 0.437 |
| gmm | N-calibrated | 0.446 | 0.435-0.458 | 0.354 | 0.456 / 0.432 / 0.450 |
| gmm | (N,HT)-calibrated | 0.420 | 0.409-0.431 | 0.357 | 0.428 / 0.401 / 0.432 |

Gate: bar 0.805 (HT); passed: False.

Predictions:

- P1 knn: raw 0.394, proxy 0.427, met: False
- P1 gmm: raw 0.425, proxy 0.430, met: True
- P2 knn: N-calibrated 0.418, met: False
- P2 gmm: N-calibrated 0.446, met: False
- P3 (no score passes the gate): met: True

Two-prong reference (not a prediction): chamfer raw 0.428 / proxy 0.391, knn raw 0.401 / proxy 0.281, gmm raw 0.436 / proxy 0.281

Checks: seed 0: max |kNN bg diff| 4.1e-15, seed 1: max |kNN bg diff| 4.9e-15, seed 2: max |kNN bg diff| 4.7e-15
