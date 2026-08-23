"""SOT-3043 — train the clean-room **PAC-MAP** detector leave-one-LINEAGE-out,
to convergence, no borrowed weights.

Identical training discipline to SOT-3036's ``train_lineage.py`` (the direct
predecessor) so the A/B isolates the PAC-MAP mechanism and nothing else:

* **split** — leave-one-LINEAGE-out (2 folds: hold ALL 44b6, or ALL 6bba), the
  truly leak-free discipline (SOT-3015 / ``eval/leak_audit.py``).
* **convergence** — held-training-frame val split + early-stop, keep best-val ckpt.
* seed=1234, batch=2, lr=1e-3, base=16, patch (32,128,128), masked FOV radius
  (4,12,12), fg_weight 50 — byte-identical to SOT-3036/2993.

The ONLY differences (the axis under test):
1. **proximity-adjusted heatmap target** — per-cell Gaussian width scales with the
   nearest-neighbour distance (dense→sharp, isolated→wide), so the target itself
   encodes the sparse/dense conflict per cell.
2. **second output channel** regresses the per-cell suppression radius (µm/R_NORM),
   masked to the annotated FOV; feeds the learned adaptive-NMS at inference.

Loss = masked heatmap MSE + ``LAMBDA_R`` · masked radius MSE (both proximity
targets). No borrowed weights: ``build_pacmap_arch`` is randomly initialised.
Weights → ``experiments/sot3043/weights/<tag>/<lineage>.pt`` (gitignored).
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
from biohub_tracking.io import geff_scale
from biohub_tracking.pacmap_detect import (
    BASE_SIGMA_ZYX,
    FG_WEIGHT,
    R_NORM_UM,
    RADIUS_ZYX,
    build_pacmap_arch,
    nearest_neighbor_distances_um,
    pacmap_loss_weights,
    proximity_adjusted_heatmap_target,
    proximity_radius_target,
)

PATCH_ZYX = (32, 128, 128)
VAL_FRAME_FRACTION = 0.2
VAL_PATCHES = 48
LAMBDA_R = 1.0  # radius-channel loss weight (targets normalised to ~unit scale)


def _load_volume(name: str):
    return zarr.open(str(REPO / f"data/test/{name}.zarr"), mode="r")["0"]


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
    """Standardised frames + GT points (with full-frame NN distances) for a family."""

    def __init__(self, name: str):
        self.name = name
        self.vol = _load_volume(name)
        self.T = self.vol.shape[0]
        self.scale = geff_scale(REPO / f"data/train/{name}.geff")
        self.gt = _load_gt_points(name)
        # full-frame NN distance per GT point (µm), so patch-border cells get their
        # true neighbour distance rather than a patch-truncated one.
        self.nn = {t: nearest_neighbor_distances_um(pts, self.scale) for t, pts in self.gt.items()}
        labeled = sorted(self.gt)
        n_val = max(1, math.ceil(len(labeled) * VAL_FRAME_FRACTION))
        self.val_frames = labeled[-n_val:]
        self.train_frames = labeled[:-n_val] or labeled
        self.n_labels = sum(len(v) for v in self.gt.values())

    def frame(self, t: int) -> np.ndarray:
        return _standardize(self.vol[t][:])


def _sample_patch(cache: FamilyCache, frames: list[int], rng: np.random.Generator):
    t = int(rng.choice(frames))
    pts = cache.gt[t]
    nn_full = cache.nn[t]
    c = pts[rng.integers(len(pts))]
    frame = cache.frame(t)
    Z, Y, X = frame.shape
    pz, py, px = PATCH_ZYX
    z0 = int(np.clip(round(c[0]) - pz // 2 + rng.integers(-pz // 4, pz // 4 + 1), 0, max(0, Z - pz)))
    y0 = int(np.clip(round(c[1]) - py // 2 + rng.integers(-py // 4, py // 4 + 1), 0, max(0, Y - py)))
    x0 = int(np.clip(round(c[2]) - px // 2 + rng.integers(-px // 4, px // 4 + 1), 0, max(0, X - px)))
    patch = frame[z0:z0 + pz, y0:y0 + py, x0:x0 + px]
    local, local_nn = [], []
    for q, nnq in zip(pts, nn_full):
        lz, ly, lx = q[0] - z0, q[1] - y0, q[2] - x0
        if 0 <= lz < patch.shape[0] and 0 <= ly < patch.shape[1] and 0 <= lx < patch.shape[2]:
            local.append((lz, ly, lx))
            local_nn.append(nnq)
    local_pts = np.asarray(local, dtype=np.float64)
    local_nn = np.asarray(local_nn, dtype=np.float64)
    heat = proximity_adjusted_heatmap_target(patch.shape, local_pts, cache.scale,
                                             BASE_SIGMA_ZYX, nn_um=local_nn)
    hweights = pacmap_loss_weights(patch.shape, local_pts, cache.scale,
                                   base_sigma_zyx=BASE_SIGMA_ZYX, radius_zyx=RADIUS_ZYX,
                                   fg_weight=FG_WEIGHT, nn_um=local_nn)
    rtarget_um, rmask = proximity_radius_target(patch.shape, local_pts, cache.scale,
                                                RADIUS_ZYX, nn_um=local_nn)
    rtarget = (rtarget_um / float(R_NORM_UM)).astype(np.float32)   # normalised
    return patch, heat, hweights, rtarget, rmask.astype(np.float32)


def pacmap_loss(out, heat, hw, rtarget, rmask):
    """masked heatmap MSE + LAMBDA_R · masked radius MSE."""
    import torch
    import torch.nn.functional as F

    prob = torch.sigmoid(out[:, 0:1])
    hnum = (hw * (prob - heat) ** 2).sum()
    hden = hw.sum().clamp(min=1.0)
    hloss = hnum / hden
    rpred = F.softplus(out[:, 1:2])
    rnum = (rmask * (rpred - rtarget) ** 2).sum()
    rden = rmask.sum().clamp(min=1.0)
    rloss = rnum / rden
    return hloss + LAMBDA_R * rloss, hloss, rloss


def _build_val_bank(caches, seed: int):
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
        for p, h, hw, rt, rm in bank:
            xb = torch.from_numpy(p[None, None]).to(dev)
            hb = torch.from_numpy(h[None, None]).to(dev)
            wb = torch.from_numpy(hw[None, None]).to(dev)
            rtb = torch.from_numpy(rt[None, None]).to(dev)
            rmb = torch.from_numpy(rm[None, None]).to(dev)
            loss, _, _ = pacmap_loss(model(xb), hb, wb, rtb, rmb)
            tot += float(loss.item())
    model.train()
    return tot / max(1, len(bank))


def train_fold(fold, *, steps, batch, lr, base, seed, device, tag,
               early_stop, eval_every, patience, log) -> dict:
    import torch

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = torch.device(device)
    train_families = list(fold.train)
    caches = [FamilyCache(f) for f in train_families]
    n_pos = sum(c.n_labels for c in caches)
    log(f"[{tag}|{fold.key}] held_out={fold.held_out} train={train_families} "
        f"GT_labels={n_pos} residual_leak={fold.residual_lineage_leak}")

    model = build_pacmap_arch(base).to(dev)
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
    step = 0

    for step in range(steps):
        P, H, HW, RT, RM = [], [], [], [], []
        for _ in range(batch):
            c = caches[rng.integers(len(caches))]
            p, h, hw, rt, rm = _sample_patch(c, c.train_frames, rng)
            P.append(p); H.append(h); HW.append(hw); RT.append(rt); RM.append(rm)
        xb = torch.from_numpy(np.stack(P))[:, None].to(dev)
        hb = torch.from_numpy(np.stack(H))[:, None].to(dev)
        wb = torch.from_numpy(np.stack(HW))[:, None].to(dev)
        rtb = torch.from_numpy(np.stack(RT))[:, None].to(dev)
        rmb = torch.from_numpy(np.stack(RM))[:, None].to(dev)
        loss, hloss, rloss = pacmap_loss(model(xb), hb, wb, rtb, rmb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

        if (step + 1) % eval_every == 0 or (step + 1) == steps:
            vloss = _val_loss(model, val_bank, dev)
            tr = float(np.mean(losses[-eval_every:]))
            loss_curve.append({"step": step + 1, "train": round(tr, 6), "val": round(vloss, 6),
                               "h": round(float(hloss.item()), 6), "r": round(float(rloss.item()), 6)})
            log(f"[{tag}|{fold.key}] step {step+1}/{steps} train={tr:.5f} val={vloss:.5f} "
                f"h={float(hloss.item()):.4f} r={float(rloss.item()):.4f} best_val={best_val:.5f}@{best_step}")
            if vloss < best_val - 1e-5:
                best_val = vloss
                best_step = step + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_evals = 0
            else:
                bad_evals += 1
                if early_stop and bad_evals >= patience:
                    stopped_early = True
                    log(f"[{tag}|{fold.key}] early-stop at step {step+1} best={best_val:.5f}@{best_step}")
                    break

    if early_stop and best_state is not None:
        model.load_state_dict(best_state)
        chosen_step = best_step
    else:
        chosen_step = step + 1

    dt = time.time() - t0
    out_dir = REPO / f"experiments/sot3043/weights/{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{fold.key}.pt"
    torch.save({"state_dict": model.state_dict(), "arch": "pacmap_unet3d", "base": base,
                "lineage_holdout": fold.key, "held_out": list(fold.held_out),
                "train_families": train_families, "loss": "pacmap_masked_mse",
                "base_sigma_zyx": BASE_SIGMA_ZYX, "radius_zyx": RADIUS_ZYX, "fg_weight": FG_WEIGHT,
                "r_norm_um": R_NORM_UM, "lambda_r": LAMBDA_R,
                "steps_ran": step + 1, "chosen_step": chosen_step, "tag": tag, "seed": seed,
                "provenance": "own_pacmap_no_borrowed_weights"}, out_path)
    log(f"[{tag}|{fold.key}] saved {out_path} | {dt:.1f}s chosen_step={chosen_step} best_val={best_val:.5f}")
    return {"lineage_holdout": fold.key, "held_out": list(fold.held_out),
            "train_families": train_families, "n_train_labels": n_pos,
            "residual_lineage_leak": fold.residual_lineage_leak, "loss": "pacmap_masked_mse",
            "steps_ran": step + 1, "chosen_step": chosen_step, "best_val": round(best_val, 6),
            "stopped_early": stopped_early, "seconds": round(dt, 1),
            "loss_curve": loss_curve, "weights": str(out_path)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="pacmap")
    ap.add_argument("--early-stop", action="store_true")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--only", default=None)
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
    out = args.out or str(REPO / f"experiments/sot3043/train_summary_{args.tag}.json")
    summary = []
    for fold in folds:
        summary.append(train_fold(
            fold, steps=args.steps, batch=args.batch, lr=args.lr, base=args.base,
            seed=args.seed, device=args.device, tag=args.tag, early_stop=args.early_stop,
            eval_every=args.eval_every, patience=args.patience, log=log))
    Path(out).write_text(json.dumps({"folds": summary, "config": vars(args)}, indent=2) + "\n")
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
