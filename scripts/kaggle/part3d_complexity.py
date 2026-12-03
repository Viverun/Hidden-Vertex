# Part 3D: inputs for the complexity-calibrated scores (plan: docs/PART3D_COMPLEXITY_CALIBRATED.md, fixed
# before this run). This kernel calculates no AUC. It writes, for the published checkpoints (seeds 0, 1, 2),
# the latents and Chamfer scores of the test events and of the validation slice, and N, HT and leading pT of
# every test, validation and fit event. The scores and AUC values are calculated locally by
# scripts/part3d_complexity_calibrated.py.
import json

import numpy as np
import pandas as pd

OVERRIDES = [f"data.h5_path={H5}", f"data.features_path={FEATURES}", f"data.cache_dir={CACHE}", f"output_dir={OUT}"]
flags = [x for o in OVERRIDES for x in ("--set", o)]
sh(sys.executable, "scripts/part2_run.py", "prepare", "--config", "configs/part2_main.yaml", *flags)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "safetensors"], check=False)

import torch
from huggingface_hub import snapshot_download

from src.data.event_store import load_role

SNAP = snapshot_download("Viverun/lhco-rnd-event-gae")
sys.path.insert(0, SNAP)
from hv_event_ae import load, score  # noqa: E402

N_FIT, N_CHECK = 180000, 2048
test_bg, test_sig, train_bg = (load_role(CACHE, r) for r in ("test_bg", "test_sig", "train_bg"))
assert len(train_bg.rows) == 200000, len(train_bg.rows)
test_particles = np.concatenate([test_bg.particles, test_sig.particles])
test_rows = np.concatenate([test_bg.rows, test_sig.rows]).astype(np.int64)
y = np.r_[np.zeros(len(test_bg.rows)), np.ones(len(test_sig.rows))].astype(np.int8)
val_particles = train_bg.particles[N_FIT:]


def summ(es, sl=slice(None)):
    return {k: es.summary[k][sl] for k in ("multiplicity", "ht", "max_pt")}


out = {"y": y, "test_rows": test_rows, "val_rows": train_bg.rows[N_FIT:], "fit_rows": train_bg.rows[:N_FIT]}
for name, parts in (("test", [summ(test_bg), summ(test_sig)]), ("val", [summ(train_bg, slice(N_FIT, None))]),
                    ("fit", [summ(train_bg, slice(None, N_FIT))])):
    for k in ("multiplicity", "ht", "max_pt"):
        out[f"{name}_{k}"] = np.concatenate([p[k] for p in parts])

device = "cuda" if torch.cuda.is_available() else "cpu"
report = {}
for seed in range(3):
    d = os.path.join(SNAP, f"seed{seed}")
    model, ctx = load(d, device=device)
    stored = pd.read_parquet(os.path.join(d, "test_scores.parquet"))
    if not np.array_equal(stored["h5_row"].to_numpy().astype(np.int64), test_rows):
        raise RuntimeError(f"seed {seed}: test rows differ from the stored rows")
    chamfer_test, z_test = score(model, ctx, test_particles)
    diff_c = float(np.max(np.abs(chamfer_test - stored["chamfer"].to_numpy())))
    _, z_check = score(model, ctx, train_bg.particles[:N_CHECK])
    diff_z = float(np.max(np.abs(z_check - np.load(os.path.join(d, "latents_fit.npy"))[:N_CHECK])))
    report[seed] = {"max_abs_diff_chamfer_test": diff_c, "max_abs_diff_fit_latents": diff_z}
    print(f"seed {seed}: chamfer diff {diff_c:.2e}, fit-latent diff {diff_z:.2e}", flush=True)
    if diff_c > 1e-4 or diff_z > 1e-3:
        raise RuntimeError(f"seed {seed}: check failed {report[seed]}")
    chamfer_val, z_val = score(model, ctx, val_particles)
    out.update({f"test_z{seed}": z_test.astype(np.float32), f"test_chamfer{seed}": chamfer_test,
                f"val_z{seed}": z_val.astype(np.float32), f"val_chamfer{seed}": chamfer_val})

np.savez_compressed(os.path.join(OUT, "part3d_inputs.npz"), **out)
with open(os.path.join(OUT, "part3d_checks.json"), "w", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2)
print("wrote part3d_inputs.npz", {k: v.shape for k, v in out.items()}, flush=True)
shutil.rmtree(CACHE, ignore_errors=True)
