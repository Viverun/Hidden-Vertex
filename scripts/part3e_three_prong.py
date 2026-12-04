"""Part 3E: the event-level GAE and the particle baselines on a second signal, three-prong decays
(plan: docs/PART3E_THREE_PRONG.md, fixed before the run).

    python scripts/part3e_three_prong.py CHECKPOINT_DIR [--h5 dataset/zxy_qqq/events_anomalydetection_Z_XY_qqq.h5]

CHECKPOINT_DIR is a local copy of the published checkpoints (seed{0,1,2}/model.safetensors, latents_fit.npy,
test_scores.parquet and the hv_event_ae package). Step 1 reads the first 5,000 three-prong signal events and writes
results/part3/three_prong_inputs.npz (skipped if the file exists, so the HDF5 file is not needed to rerun step 2).
Step 2 combines them with the background test events and the validation events of Part 3D and writes
results/part3/three_prong.{json,md}.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.part3d_complexity_calibrated import calibrate, cells_n, cells_nested  # noqa: E402
from src.benchmarks.report import benchmark_row, evaluate_gate, within_bin_min  # noqa: E402
from src.utils.latent_scores import GMMScorer, KNNScorer  # noqa: E402

SEEDS = (0, 1, 2)
N_SIGNAL, MAX_PARTICLES, MAX_TRUNCATED = 5000, 350, 0.02
KNN_K, GMM_K = 20, 8
PART3D = 'results/part3/kaggle/part3d/out/part3d_inputs.npz'


def signal_inputs(h5, checkpoints, out_path, n_signal):
    import torch  # noqa: F401  (needed by hv_event_ae)
    from src.data.event_store import build_role
    sys.path.insert(0, checkpoints)
    from hv_event_ae import load, score
    es = build_role(h5, np.arange(n_signal), MAX_PARTICLES, expected_label=1)
    n_trunc = int((es.summary['multiplicity'] > MAX_PARTICLES).sum())
    if n_trunc > MAX_TRUNCATED * n_signal:
        raise RuntimeError(f'{n_trunc} of {n_signal} signal events have more than {MAX_PARTICLES} particles')
    out = {'rows': es.rows, 'multiplicity': es.summary['multiplicity'], 'ht': es.summary['ht'],
           'max_pt': es.summary['max_pt'], 'n_truncated': np.array(n_trunc)}
    for seed in SEEDS:
        model, ctx = load(os.path.join(checkpoints, f'seed{seed}'))
        chamfer, z = score(model, ctx, es.particles)
        out[f'chamfer{seed}'], out[f'z{seed}'] = chamfer, z.astype(np.float32)
    np.savez_compressed(out_path, **out)
    return out_path


def between(raw, proxy, margin=0.02):
    """P1: the raw AUC lies between the proxy AUC and 0.5, with a margin on both sides."""
    return bool(min(proxy, 0.5) - margin <= raw <= max(proxy, 0.5) + margin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoints')
    ap.add_argument('--h5', default='dataset/zxy_qqq/events_anomalydetection_Z_XY_qqq.h5')
    ap.add_argument('--part3d', default=PART3D)
    ap.add_argument('--out', default='results/part3')
    ap.add_argument('--n-signal', type=int, default=N_SIGNAL)
    ap.add_argument('--n-boot', type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sig_path = os.path.join(args.out, 'three_prong_inputs.npz')
    if not os.path.exists(sig_path):
        signal_inputs(args.h5, args.checkpoints, sig_path, args.n_signal)
    sig = np.load(sig_path)
    d = np.load(args.part3d)

    bg = d['y'] == 0                                     # frozen background test events (Part 2)
    n_bg, n_sig = int(bg.sum()), len(sig['rows'])
    y = np.r_[np.zeros(n_bg), np.ones(n_sig)].astype(int)
    cov = {k: np.r_[d[f'test_{k}'][bg], sig[k]] for k in ('ht', 'multiplicity', 'max_pt')}
    y2 = d['y'].astype(int)                              # the paper's two-prong test set (reference only)
    ref_cn, test_cn, n_cn = cells_n(d['val_multiplicity'], cov['multiplicity'])
    _, test_cn2, _ = cells_n(d['val_multiplicity'], d['test_multiplicity'])
    ref_cnh, test_cnh, n_cnh = cells_nested(d['val_multiplicity'], d['val_ht'], cov['multiplicity'], cov['ht'])

    scores, proxy2, checks = {}, {}, {}
    for seed in SEEDS:
        z_fit = np.load(os.path.join(args.checkpoints, f'seed{seed}', 'latents_fit.npy'))
        stored = pd.read_parquet(os.path.join(args.checkpoints, f'seed{seed}', 'test_scores.parquet'))
        knn, gmm = KNNScorer(KNN_K).fit(z_fit), GMMScorer(GMM_K, seed).fit(z_fit)
        z_test = np.r_[d[f'test_z{seed}'][bg], sig[f'z{seed}']]
        raw = {'chamfer': np.r_[d[f'test_chamfer{seed}'][bg], sig[f'chamfer{seed}']],
               'knn': knn.score(z_test), 'gmm': gmm.score(z_test)}
        raw_val = {'chamfer': d[f'val_chamfer{seed}'], 'knn': knn.score(d[f'val_z{seed}']),
                   'gmm': gmm.score(d[f'val_z{seed}'])}
        raw2 = {'chamfer': d[f'test_chamfer{seed}'], 'knn': knn.score(d[f'test_z{seed}']),
                'gmm': gmm.score(d[f'test_z{seed}'])}
        diff = float(np.max(np.abs(raw['knn'][:n_bg] - stored['knn'].to_numpy()[bg])))
        checks[seed] = {'max_abs_diff_knn_background': diff}
        if diff > 1e-6:
            raise RuntimeError(f'seed {seed}: background kNN scores differ from the stored scores ({diff})')
        for k in ('chamfer', 'knn', 'gmm'):
            med = np.array([np.median(raw_val[k][ref_cn == c]) for c in range(n_cn)])
            scores.setdefault(f'{k} | raw', []).append(raw[k])
            scores.setdefault(f'{k} | N-proxy', []).append(med[test_cn])
            scores.setdefault(f'{k} | N-calibrated', []).append(calibrate(raw_val[k], ref_cn, raw[k], test_cn, n_cn))
            scores.setdefault(f'{k} | (N,HT)-calibrated', []).append(
                calibrate(raw_val[k], ref_cnh, raw[k], test_cnh, n_cnh))
            proxy2.setdefault(k, {'raw': [], 'proxy': []})
            proxy2[k]['raw'].append(float(roc_auc_score(y2, raw2[k])))
            proxy2[k]['proxy'].append(float(roc_auc_score(y2, med[test_cn2])))

    base = {'mean pT per particle': cov['ht'] / cov['multiplicity'], 'HT': cov['ht'],
            'leading pT': cov['max_pt'], '-N': -cov['multiplicity']}
    rows = [benchmark_row(n, y, s, cov, 'particle', 0.95, args.n_boot) for n, s in base.items()]
    for name, s in scores.items():
        group = 'proxy' if 'proxy' in name else 'model'      # the proxy is a diagnostic, not a detector
        row = benchmark_row(name, y, s, cov, group, 0.983, args.n_boot)
        row['per_seed'] = [float(roc_auc_score(y, x)) for x in s]
        rows.append(row)
    gate = evaluate_gate(rows)
    auc = {r['name']: r['auc'] for r in rows}
    verdict = {
        'P1': {k: {'raw': auc[f'{k} | raw'], 'proxy': auc[f'{k} | N-proxy'],
                   'met': between(auc[f'{k} | raw'], auc[f'{k} | N-proxy'])} for k in ('knn', 'gmm')},
        'P2': {k: {'auc': auc[f'{k} | N-calibrated'], 'met': bool(0.45 <= auc[f'{k} | N-calibrated'] <= 0.55)}
               for k in ('knn', 'gmm')},
        'P3': {'met': not gate['passed']},
    }
    two_prong = {k: {'raw': float(np.mean(v['raw'])), 'proxy': float(np.mean(v['proxy']))} for k, v in proxy2.items()}
    for v in two_prong.values():
        v['p1_criterion_met'] = between(v['raw'], v['proxy'])
    summary = {'n_background': n_bg, 'n_signal': n_sig, 'n_signal_truncated': int(sig['n_truncated']),
               'median_multiplicity_background': float(np.median(cov['multiplicity'][y == 0])),
               'median_multiplicity_signal': float(np.median(cov['multiplicity'][y == 1]))}
    with open(os.path.join(args.out, 'three_prong.json'), 'w', encoding='utf-8') as handle:
        json.dump({'summary': summary, 'checks': checks, 'verdict': verdict, 'two_prong_proxy_reference': two_prong,
                   'gate': gate, 'rows': rows}, handle, indent=2)

    lines = ['# Part 3E: three-prong signal', '',
             'Plan: `docs/PART3E_THREE_PRONG.md` (fixed before the run). Test set: the 5,000 frozen background test '
             'events and the first 5,000 three-prong signal events. Seed-averaged AUC; 98.3% interval for model '
             'scores and proxies, 95% for baselines.', '',
             f"Median multiplicity: background {summary['median_multiplicity_background']:.0f}, signal "
             f"{summary['median_multiplicity_signal']:.0f}. Signal events with more than {MAX_PARTICLES} particles: "
             f"{summary['n_signal_truncated']}.", '',
             '| Score | AUC | interval | min. within-bin | seeds 0 / 1 / 2 |', '|---|---|---|---|---|']
    for r in rows:
        seeds = ' / '.join(f'{x:.3f}' for x in r.get('per_seed', [])) or '-'
        lines.append(f"| {r['name']} | {r['auc']:.3f} | {r['ci_lo']:.3f}-{r['ci_hi']:.3f} | "
                     f"{within_bin_min(r):.3f} | {seeds} |")
    lines += ['', f"Gate: bar {gate['bar_auc']:.3f} ({gate['bar_name']}); passed: {gate['passed']}.", '',
              'Predictions:', '']
    for k, v in verdict['P1'].items():
        lines.append(f"- P1 {k}: raw {v['raw']:.3f}, proxy {v['proxy']:.3f}, met: {v['met']}")
    for k, v in verdict['P2'].items():
        lines.append(f"- P2 {k}: N-calibrated {v['auc']:.3f}, met: {v['met']}")
    lines.append(f"- P3 (no score passes the gate): met: {verdict['P3']['met']}")
    lines += ['', 'Two-prong reference (not a prediction): ' + ', '.join(
        f"{k} raw {v['raw']:.3f} / proxy {v['proxy']:.3f}" for k, v in two_prong.items()), '',
        'Checks: ' + ', '.join(f"seed {s}: max |kNN bg diff| {c['max_abs_diff_knn_background']:.1e}"
                               for s, c in checks.items())]
    with open(os.path.join(args.out, 'three_prong.md'), 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
