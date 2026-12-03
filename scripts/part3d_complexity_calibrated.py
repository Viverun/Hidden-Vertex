"""Part 3D: complexity-calibrated scores of the event-level GAE (plan: docs/PART3D_COMPLEXITY_CALIBRATED.md).

    python scripts/part3d_complexity_calibrated.py INPUTS_NPZ CHECKPOINT_DIR [--out results/part3]

INPUTS_NPZ is part3d_inputs.npz from the Kaggle kernel scripts/kaggle/part3d_complexity.py. CHECKPOINT_DIR is a
local copy of huggingface.co/Viverun/lhco-rnd-event-gae (it needs seed{0,1,2}/latents_fit.npy and
seed{0,1,2}/test_scores.parquet). Writes complexity_calibrated.{json,md}.

Scores (all fixed before the run): raw Chamfer, kNN and GMM; each calibrated to its percentile among
validation background events in the same N bin (20 quantile bins) or the same nested (N, HT) cell (8 x 8);
and a kNN score against only the fit latents in the same N bin (10 quantile bins of the fit set).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.benchmarks.report import benchmark_row, evaluate_gate, within_bin_min  # noqa: E402
from src.utils.latent_scores import GMMScorer, KNNScorer, _Standardizer  # noqa: E402

SEEDS = (0, 1, 2)
N_BINS_N, N_BINS_NESTED, N_BINS_STRAT, KNN_K, GMM_K = 20, 8, 10, 20, 8
MIN_REF_PER_CELL = 50


def bin_ids(x, edges):
    """Same convention as src.benchmarks.report.binned_auc; values outside the edges go to the end bins."""
    return np.clip(np.searchsorted(edges, x, side='right') - 1, 0, len(edges) - 2)


def quantile_edges(x, n):
    return np.unique(np.quantile(np.asarray(x, dtype=np.float64), np.linspace(0, 1, n + 1)))


def cells_n(ref_n, test_n):
    edges = quantile_edges(ref_n, N_BINS_N)
    return bin_ids(ref_n, edges), bin_ids(test_n, edges), len(edges) - 1


def cells_nested(ref_n, ref_ht, test_n, test_ht):
    n_edges = quantile_edges(ref_n, N_BINS_NESTED)
    rb, tb = bin_ids(ref_n, n_edges), bin_ids(test_n, n_edges)
    ref_c, test_c = np.empty(len(ref_n), int), np.empty(len(test_n), int)
    for b in range(len(n_edges) - 1):
        h_edges = quantile_edges(ref_ht[rb == b], N_BINS_NESTED)
        if len(h_edges) - 1 != N_BINS_NESTED:
            raise RuntimeError(f'N bin {b}: duplicate HT edges')
        ref_c[rb == b] = b * N_BINS_NESTED + bin_ids(ref_ht[rb == b], h_edges)
        test_c[tb == b] = b * N_BINS_NESTED + bin_ids(test_ht[tb == b], h_edges)
    return ref_c, test_c, (len(n_edges) - 1) * N_BINS_NESTED


def calibrate(ref_score, ref_cell, test_score, test_cell, n_cells):
    """Percentile of each test score among the reference (validation background) scores of its cell."""
    out = np.full(len(test_score), np.nan)
    for c in range(n_cells):
        ref = np.sort(ref_score[ref_cell == c])
        if len(ref) < MIN_REF_PER_CELL:
            raise RuntimeError(f'cell {c} has only {len(ref)} reference events')
        sel = test_cell == c
        out[sel] = np.searchsorted(ref, test_score[sel], side='right') / len(ref)
    assert not np.isnan(out).any()
    return out


def stratified_knn(z_fit, fit_n, z_test, test_n):
    scale = _Standardizer().fit(z_fit)
    edges = quantile_edges(fit_n, N_BINS_STRAT)
    fb, tb = bin_ids(fit_n, edges), bin_ids(test_n, edges)
    out = np.full(len(z_test), np.nan)
    for b in range(len(edges) - 1):
        nn = NearestNeighbors(n_neighbors=KNN_K).fit(scale(z_fit[fb == b]))
        sel = tb == b
        if sel.any():
            out[sel] = nn.kneighbors(scale(z_test[sel]))[0].mean(axis=1)
    assert not np.isnan(out).any()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inputs')
    ap.add_argument('checkpoints')
    ap.add_argument('--out', default='results/part3')
    ap.add_argument('--n-boot', type=int, default=1000)
    args = ap.parse_args()

    d = np.load(args.inputs)
    y = d['y'].astype(int)
    cov = {'ht': d['test_ht'], 'multiplicity': d['test_multiplicity'], 'max_pt': d['test_max_pt']}
    ref_cn, test_cn, n_cn = cells_n(d['val_multiplicity'], d['test_multiplicity'])
    ref_cnh, test_cnh, n_cnh = cells_nested(d['val_multiplicity'], d['val_ht'], d['test_multiplicity'],
                                            d['test_ht'])

    scores, checks = {}, {}
    for seed in SEEDS:
        z_fit = np.load(os.path.join(args.checkpoints, f'seed{seed}', 'latents_fit.npy'))
        if len(z_fit) != len(d['fit_multiplicity']):
            raise RuntimeError('fit latents and fit summaries differ in length')
        stored = pd.read_parquet(os.path.join(args.checkpoints, f'seed{seed}', 'test_scores.parquet'))
        if not np.array_equal(stored['label'].to_numpy().astype(int), y):
            raise RuntimeError(f'seed {seed}: labels differ from the stored test scores')
        knn, gmm = KNNScorer(KNN_K).fit(z_fit), GMMScorer(GMM_K, seed).fit(z_fit)
        raw_test = {'chamfer': d[f'test_chamfer{seed}'], 'knn': knn.score(d[f'test_z{seed}']),
                    'gmm': gmm.score(d[f'test_z{seed}'])}
        raw_val = {'chamfer': d[f'val_chamfer{seed}'], 'knn': knn.score(d[f'val_z{seed}']),
                   'gmm': gmm.score(d[f'val_z{seed}'])}
        checks[seed] = {f'auc_stored_{k}': float(roc_auc_score(y, stored[k])) for k in ('chamfer', 'knn', 'gmm')}
        checks[seed].update({f'auc_recalc_{k}': float(roc_auc_score(y, v)) for k, v in raw_test.items()})
        checks[seed]['max_abs_diff_knn'] = float(np.max(np.abs(raw_test['knn'] - stored['knn'].to_numpy())))
        for k in ('chamfer', 'knn', 'gmm'):
            scores.setdefault(f'{k} | raw', []).append(raw_test[k])
            scores.setdefault(f'{k} | N-calibrated', []).append(
                calibrate(raw_val[k], ref_cn, raw_test[k], test_cn, n_cn))
            scores.setdefault(f'{k} | (N,HT)-calibrated', []).append(
                calibrate(raw_val[k], ref_cnh, raw_test[k], test_cnh, n_cnh))
        scores.setdefault('knn | N-stratified', []).append(
            stratified_knn(z_fit, d['fit_multiplicity'], d[f'test_z{seed}'], d['test_multiplicity']))

    rows = [benchmark_row('mean pT per particle', y, d['test_ht'] / d['test_multiplicity'], cov, 'particle',
                          0.95, args.n_boot)]
    for name, s in scores.items():
        row = benchmark_row(name, y, s, cov, 'model', 0.983, args.n_boot)
        row['per_seed'] = [float(roc_auc_score(y, x)) for x in s]
        row['within_bin_min_multiplicity'] = min((b['auc'] for b in row['within_bin']['multiplicity']),
                                                 default=float('nan'))
        rows.append(row)
    gate = evaluate_gate(rows)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'complexity_calibrated.json'), 'w', encoding='utf-8') as handle:
        json.dump({'checks': checks, 'rows': rows, 'gate': gate,
                   'settings': {'n_bins_n': N_BINS_N, 'n_bins_nested': N_BINS_NESTED,
                                'n_bins_stratified': N_BINS_STRAT, 'knn_k': KNN_K, 'gmm_components': GMM_K,
                                'n_reference_events': int(len(d['val_multiplicity'])), 'n_boot': args.n_boot}},
                  handle, indent=2)
    lines = ['# Part 3D: complexity-calibrated scores', '',
             'Plan: `docs/PART3D_COMPLEXITY_CALIBRATED.md` (fixed before the run). Seed-averaged test AUC; '
             '98.3% bootstrap interval for model scores, 95% for the bar.', '',
             '| Score | AUC | interval | min. within-bin (all) | min. within-bin (N) | seeds 0 / 1 / 2 |',
             '|---|---|---|---|---|---|']
    for r in rows:
        seeds = ' / '.join(f'{x:.3f}' for x in r.get('per_seed', [])) or '-'
        wbn = r.get('within_bin_min_multiplicity',
                    min((b['auc'] for b in r['within_bin']['multiplicity']), default=float('nan')))
        lines.append(f"| {r['name']} | {r['auc']:.3f} | {r['ci_lo']:.3f}-{r['ci_hi']:.3f} | "
                     f"{within_bin_min(r):.3f} | {wbn:.3f} | {seeds} |")
    lines += ['', f"Gate: bar {gate['bar_auc']:.3f} ({gate['bar_name']}); passed: {gate['passed']}.", '',
              'Checks (stored vs recalculated test AUC; max |kNN difference|):', '']
    for seed, c in checks.items():
        lines.append(f'- seed {seed}: ' + ', '.join(f'{k} {v:.4g}' for k, v in c.items()))
    with open(os.path.join(args.out, 'complexity_calibrated.md'), 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
