"""SOT-3036 — train the self-trained 3D U-Net detector **leave-one-LINEAGE-out**,
to CONVERGENCE, with **no borrowed weight bytes** (random init from the released
ARCH/schedule only), under the SOT-2993 masked-sparse supervision.

Why this is the right experiment (path A, D1)
--------------------------------------------
* SOT-2993 trained leave-one-**VIDEO**-out (4 folds, each on the other three
  videos) for 1500 steps and got micro_adj 0.6217. Two problems, isolated here as
  the ONLY two A/B variables versus that run:
    1. **split** — leave-one-video-out keeps the same-embryo *sibling* video in the
       training set (44b6_0113de3b holds out, 44b6_0b24845f still trains): a soft
       same-lineage leak (SOT-3015 / ``eval/leak_audit.py``). The truly leak-free
       discipline is leave-one-**LINEAGE**-out (2 folds: hold ALL 44b6, or ALL
       6bba), so no video of the scored embryo lineage is ever trained on.
    2. **convergence** — the official royerlab repo states its released model was
       "NOT trained to convergence — expect gains from training longer" and its
       example uses only 3 epochs. SOT-2993's 1500 steps is the analogous
       under-training. This script trains to convergence with a held-training-frame
       **val split + early-stop**, capped at ``--steps``.

Everything else (arch ``temporal_unet3d``, masked_sparse loss, sigma/radius/patch,
seed=1234, batch=2, lr=1e-3, base=16) is byte-identical to SOT-2993's
``experiments/sot2993/train_lofo.py`` so the A/B isolates split + convergence.

**No borrowed weights**: ``_build_arch("temporal_unet3d")`` is randomly initialised;
nothing here loads any ``.pt`` from the released organiser artifacts. provenance =
own converged, clean (``eval/leak_audit.py`` PROVENANCE_LEAK_FREE).

Weights are written to ``experiments/sot3036/weights/<tag>/<lineage>.pt`` for
``run_ab_lineage.py`` to score through the single leak-free CV harness. Runs in the
repo ``.venv`` (torch + GPU). The ``.pt`` are gitignored (per-dir ``weights/``).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import zarr

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from biohub_tracking.eval.cv import CV_HOLDOUT
from biohub_tracking.eval.leak_audit import learned_candidate_folds
from biohub_tracking.learned_detect import (
    _build_arch,
    gaussian_heatmap_target,
    masked_sparse_loss_weights,
)

# --- SOT-2993 hyperparameters, verbatim (the controlled part of the A/B) -------
SIGMA_ZYX = (1.0, 3.0, 3.0)     # Gaussian target half-width (voxels)
RADIUS_ZYX = (4.0, 12.0, 12.0)  # supervised-FOV ellipsoid half-axes (voxels) = 4*sigma
PATCH_ZYX = (32, 128, 128)
FG_WEIGHT = 50.0
VAL_FRAME_FRACTION = 0.2  # last frac of labeled frames per training family = val
VAL_PATCHES = 48          # fixed deterministic val patch bank


def _load_volume(name: str):
    arr = zarr.open(str(REPO / f"data/test/{name}.zarr"), mode="r")["0"]
    return arr  # lazy (T, Z, Y, X) uint16


def _load_gt_points(name: str) -> dict[int, np.ndarray]:
    r = zarr.open(str(REPO / f"data/train/{name}.geff"), mode="r")
    t = r["nodes/props/t/values"][:].astype(np.int64)
    z = r["nodes/props/z/values"][:].astype(np.float64)
    y = r["nodes/props/y/values"][:].astype(np.float64)
    x = r["nodes/props/x/values"][:].astype(np.float64)
    out: dict[int, list] = {}
    for tt, zz, yy, xx in zip(t, z, y, x):
        out.setdefault(int(tt), []).append((zz, yy, xx))
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def _standardize(vol: np.ndarray) -> np.ndarray:
    v = np.asarray(vol, dtype=np.float32)
    mean = float(v.mean())
    std = float(v.std()) or 1.0
    return (v - mean) / std


class FamilyCache:
    """Standardised frames + GT points; labeled frames split into train/val."""

    def __init__(self, name: str):
        self.name = name
        self.vol = _load_volume(name)
        self.T = self.vol.shape[0]
        self.gt = _load_gt_points(name)
        labeled = sorted(self.gt)
        n_val = max(1, math.ceil(len(labeled) * VAL_FRAME_FRACTION))
        # deterministic split: last n_val labeled frames are val (held for the
        # convergence signal; never sampled for training patches)
        self.val_frames = labeled[-n_val:]
        self.train_frames = labeled[:-n_val] or labeled  # never leave train empty
        self.n_labels = sum(len(v) for v in self.gt.values())

    def frame(self, t: int) -> np.ndarray:
        return _standardize(self.vol[t][:])  # (Z,Y,X) float32


def _sample_patch(cache: FamilyCache, frames: list[int], rng: np.random.Generator):
    t = int(rng.choice(frames))
    pts = cache.gt[t]
    c = pts[rng.integers(len(pts))]
    frame = cache.frame(t)
    Z, Y, X = frame.shape
    pz, py, px = PATCH_ZYX
    z0 = int(np.clip(round(c[0]) - pz // 2 + rng.integers(-pz // 4, pz // 4 + 1), 0, max(0, Z - pz)))
    y0 = int(np.clip(round(c[1]) - py // 2 + rng.integers(-py // 4, py // 4 + 1), 0, max(0, Y - py)))
    x0 = int(np.clip(round(c[2]) - px // 2 + rng.integers(-px // 4, px // 4 + 1), 0, max(0, X - px)))
    patch = frame[z0:z0 + pz, y0:y0 + py, x0:x0 + px]
    local = []
    for q in pts:
        lz, ly, lx = q[0] - z0, q[1] - y0, q[2] - x0
        if 0 <= lz < patch.shape[0] and 0 <= ly < patch.shape[1] and 0 <= lx < patch.shape[2]:
            local.append((lz, ly, lx))
    local_pts = np.asarray(local, dtype=np.float64)
    target = gaussian_heatmap_target(patch.shape, local_pts, SIGMA_ZYX)
    weights = masked_sparse_loss_weights(
        patch.shape, local_pts, sigma_zyx=SIGMA_ZYX, radius_zyx=RADIUS_ZYX, fg_weight=FG_WEIGHT
    )
    return patch, target, weights


def masked_mse(logits, target, weights):
    import torch

    prob = torch.sigmoid(logits)
    num = (weights * (prob - target) ** 2).sum()
    den = weights.sum().clamp(min=1.0)
    return num / den


def _build_val_bank(caches, seed: int):
    """Deterministic fixed set of val patches from held training frames."""
    rng = np.random.default_rng(seed + 777)
    bank = []
    for _ in range(VAL_PATCHES):
        c = caches[rng.integers(len(caches))]
        bank.append(_sample_patch(c, c.val_frames, rng))
    return bank


def _val_loss(model, bank, dev) -> float:
    import torch

    model.eval()
    tot = 0.0
    with torch.no_grad():
        for p, tg, w in bank:
            xb = torch.from_numpy(p[None, None]).to(dev)
            yb = torch.from_numpy(tg[None, None]).to(dev)
            wb = torch.from_numpy(w[None, None]).to(dev)
            tot += float(masked_mse(model(xb), yb, wb).item())
    model.train()
    return tot / max(1, len(bank))


def train_fold(fold, *, steps: int, batch: int, lr: float, base: int, seed: int,
               device: str, tag: str, early_stop: bool, eval_every: int,
               patience: int, log) -> dict:
    import torch

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = torch.device(device)
    train_families = list(fold.train)
    caches = [FamilyCache(f) for f in train_families]
    n_pos = sum(c.n_labels for c in caches)
    log(f"[{tag}|{fold.key}] held_out={fold.held_out} train={train_families} "
        f"GT_labels={n_pos} residual_leak={fold.residual_lineage_leak}")

    model = _build_arch("temporal_unet3d").to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    val_bank = _build_val_bank(caches, seed)

    t0 = time.time()
    losses: list[float] = []
    loss_curve: list[dict] = []
    best_val = float("inf")
    best_state = None
    best_step = 0
    bad_evals = 0
    stopped_early = False

    for step in range(steps):
        patches, targets, weights = [], [], []
        for _ in range(batch):
            c = caches[rng.integers(len(caches))]
            p, tg, w = _sample_patch(c, c.train_frames, rng)
            patches.append(p)
            targets.append(tg)
            weights.append(w)
        xb = torch.from_numpy(np.stack(patches))[:, None].to(dev)
        yb = torch.from_numpy(np.stack(targets))[:, None].to(dev)
        wb = torch.from_numpy(np.stack(weights))[:, None].to(dev)
        logits = model(xb)
        loss_val = masked_mse(logits, yb, wb)
        opt.zero_grad()
        loss_val.backward()
        opt.step()
        losses.append(float(loss_val.item()))

        if (step + 1) % eval_every == 0 or (step + 1) == steps:
            vloss = _val_loss(model, val_bank, dev)
            tr = float(np.mean(losses[-eval_every:]))
            loss_curve.append({"step": step + 1, "train": round(tr, 6), "val": round(vloss, 6)})
            log(f"[{tag}|{fold.key}] step {step+1}/{steps} train={tr:.5f} val={vloss:.5f} "
                f"best_val={best_val:.5f}@{best_step}")
            if vloss < best_val - 1e-5:
                best_val = vloss
                best_step = step + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_evals = 0
            else:
                bad_evals += 1
                if early_stop and bad_evals >= patience:
                    stopped_early = True
                    log(f"[{tag}|{fold.key}] early-stop at step {step+1} "
                        f"(no val improvement for {patience} evals; best={best_val:.5f}@{best_step})")
                    break

    # for the converged tag we keep the best-val checkpoint; for a fixed-steps run
    # (early_stop off) we keep the final weights to match SOT-2993 semantics.
    if early_stop and best_state is not None:
        model.load_state_dict(best_state)
        chosen_step = best_step
    else:
        chosen_step = step + 1

    dt = time.time() - t0
    out_dir = REPO / f"experiments/sot3036/weights/{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{fold.key}.pt"
    torch.save({"state_dict": model.state_dict(), "arch": "temporal_unet3d",
                "base": base, "lineage_holdout": fold.key, "held_out": list(fold.held_out),
                "train_families": train_families, "loss": "masked",
                "sigma_zyx": SIGMA_ZYX, "radius_zyx": RADIUS_ZYX, "fg_weight": FG_WEIGHT,
                "steps_ran": step + 1, "chosen_step": chosen_step, "tag": tag, "seed": seed,
                "provenance": "own_converged_no_borrowed_weights"},
               out_path)
    log(f"[{tag}|{fold.key}] saved {out_path} | {dt:.1f}s chosen_step={chosen_step} "
        f"best_val={best_val:.5f} final_train={np.mean(losses[-50:]):.5f}")
    return {"lineage_holdout": fold.key, "held_out": list(fold.held_out),
            "train_families": train_families, "n_train_labels": n_pos,
            "residual_lineage_leak": fold.residual_lineage_leak,
            "loss": "masked", "steps_ran": step + 1, "chosen_step": chosen_step,
            "best_val": round(best_val, 6), "final_train_loss": round(float(np.mean(losses[-50:])), 6),
            "stopped_early": stopped_early, "seconds": round(dt, 1),
            "loss_curve": loss_curve, "weights": str(out_path)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="converged", help="weights subdir + label")
    ap.add_argument("--early-stop", action="store_true",
                    help="monitor held-training-frame val loss and keep best-val checkpoint")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--only", default=None, help="train a single lineage fold (44b6|6bba)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    def log(m):
        print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)

    folds = learned_candidate_folds(CV_HOLDOUT, by="lineage")
    if args.only:
        folds = tuple(f for f in folds if f.key == args.only)
    out = args.out or str(REPO / f"experiments/sot3036/train_summary_{args.tag}.json")
    summary = []
    for fold in folds:
        summary.append(train_fold(
            fold, steps=args.steps, batch=args.batch, lr=args.lr, base=args.base,
            seed=args.seed, device=args.device, tag=args.tag,
            early_stop=args.early_stop, eval_every=args.eval_every,
            patience=args.patience, log=log))
    Path(out).write_text(json.dumps({"folds": summary, "config": vars(args)}, indent=2) + "\n")
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
