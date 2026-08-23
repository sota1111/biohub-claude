"""SOT-3038 — train the self-trained 3D U-Net detector **leave-one-LINEAGE-out** with
the clean-room **portable augmentation** lever (mixup + division augmentation) from
``biohub_tracking.train_aug``, to compare against the SOT-3036 un-augmented
``converged`` arm on the SAME leak-free CV harness.

Controlled A/B — the augmentation is the ONLY intervention
----------------------------------------------------------
Sampling geometry, arch (``temporal_unet3d``), masked_sparse loss, sigma/radius/patch,
seed, batch, lr, base, the held-training-frame val split, and early-stop are all
byte-identical to ``experiments/sot3036/train_lineage.py`` (the baseline ``converged``
arm). The primary-patch RNG stream is drawn from ``rng`` exactly as the baseline does,
so with augmentation **disabled** this script's training stream is byte-identical to
SOT-3036. All augmentation randomness is drawn from a SEPARATE ``aug_rng`` (seed+4242),
so mixup/division augmentation is a pure *overlay* on the unchanged base stream — the
cleanest possible isolation of the lever.

Val loss is always measured on CLEAN (un-augmented) held-frame patches — identical to
the baseline's convergence signal — so early-stop compares like with like.

Weights land in ``experiments/sot3038/weights/<tag>/<lineage>.pt`` for
``run_ab_aug.py`` to score through the leave-one-LINEAGE-out leak-free CV. Runs in the
repo ``.venv`` (torch + GPU). The ``.pt`` are gitignored.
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
from biohub_tracking.train_aug import AugConfig, division_augment, mixup_pair

# --- SOT-2993/SOT-3036 hyperparameters, verbatim (the controlled part of the A/B) ---
SIGMA_ZYX = (1.0, 3.0, 3.0)
RADIUS_ZYX = (4.0, 12.0, 12.0)
PATCH_ZYX = (32, 128, 128)
FG_WEIGHT = 50.0
VAL_FRAME_FRACTION = 0.2
VAL_PATCHES = 48
AUG_RNG_OFFSET = 4242  # augmentation randomness is disjoint from the base-patch stream


def _load_volume(name: str):
    arr = zarr.open(str(REPO / f"data/test/{name}.zarr"), mode="r")["0"]
    return arr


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
    def __init__(self, name: str):
        self.name = name
        self.vol = _load_volume(name)
        self.T = self.vol.shape[0]
        self.gt = _load_gt_points(name)
        labeled = sorted(self.gt)
        n_val = max(1, math.ceil(len(labeled) * VAL_FRAME_FRACTION))
        self.val_frames = labeled[-n_val:]
        self.train_frames = labeled[:-n_val] or labeled
        self.n_labels = sum(len(v) for v in self.gt.values())

    def frame(self, t: int) -> np.ndarray:
        return _standardize(self.vol[t][:])


def _sample_raw(cache: FamilyCache, frames: list[int], rng: np.random.Generator):
    """Return the (patch_image, local_points) — SOT-3036 ``_sample_patch`` geometry
    verbatim, but WITHOUT rendering target/weights (so augmentation can act on the
    raw image + points before rendering)."""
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
    return patch, np.asarray(local, dtype=np.float64).reshape(-1, 3)


def _render(patch: np.ndarray, local_pts: np.ndarray):
    target = gaussian_heatmap_target(patch.shape, local_pts, SIGMA_ZYX)
    weights = masked_sparse_loss_weights(
        patch.shape, local_pts, sigma_zyx=SIGMA_ZYX, radius_zyx=RADIUS_ZYX, fg_weight=FG_WEIGHT
    )
    return target, weights


def _sample_clean(cache: FamilyCache, frames: list[int], rng: np.random.Generator):
    patch, local_pts = _sample_raw(cache, frames, rng)
    target, weights = _render(patch, local_pts)
    return patch, target, weights


def _sample_augmented(caches, rng, aug_rng, cfg: AugConfig):
    """Draw the primary patch from ``rng`` (baseline stream) then overlay mixup /
    division augmentation using ``aug_rng`` only. Returns (patch, target, weights)."""
    c = caches[rng.integers(len(caches))]
    patch, pts = _sample_raw(c, c.train_frames, rng)

    if cfg.enabled and cfg.mixup_prob > 0 and aug_rng.random() < cfg.mixup_prob:
        c2 = caches[aug_rng.integers(len(caches))]
        patch2, pts2 = _sample_raw(c2, c2.train_frames, aug_rng)
        lam = float(aug_rng.beta(cfg.mixup_alpha, cfg.mixup_alpha)) if cfg.mixup_alpha > 0 else 1.0
        patch, pts = mixup_pair(patch, pts, patch2, pts2, lam)

    if cfg.enabled and cfg.div_prob > 0 and aug_rng.random() < cfg.div_prob:
        patch, pts = division_augment(
            patch, pts, aug_rng, fraction=cfg.div_fraction, max_daughters=cfg.div_max,
            offset_zyx=cfg.div_offset_zyx, copy_radius_zyx=cfg.div_copy_radius_zyx,
        )

    target, weights = _render(patch, pts)
    return patch, target, weights


def masked_mse(logits, target, weights):
    import torch

    prob = torch.sigmoid(logits)
    num = (weights * (prob - target) ** 2).sum()
    den = weights.sum().clamp(min=1.0)
    return num / den


def _build_val_bank(caches, seed: int):
    """Deterministic CLEAN val patches — byte-identical to SOT-3036's val bank."""
    rng = np.random.default_rng(seed + 777)
    bank = []
    for _ in range(VAL_PATCHES):
        c = caches[rng.integers(len(caches))]
        bank.append(_sample_clean(c, c.val_frames, rng))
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


def train_fold(fold, *, cfg: AugConfig, steps: int, batch: int, lr: float, base: int,
               seed: int, device: str, tag: str, early_stop: bool, eval_every: int,
               patience: int, log) -> dict:
    import torch

    rng = np.random.default_rng(seed)
    aug_rng = np.random.default_rng(seed + AUG_RNG_OFFSET)
    torch.manual_seed(seed)
    dev = torch.device(device)
    train_families = list(fold.train)
    caches = [FamilyCache(f) for f in train_families]
    n_pos = sum(c.n_labels for c in caches)
    log(f"[{tag}|{fold.key}] held_out={fold.held_out} train={train_families} "
        f"GT_labels={n_pos} residual_leak={fold.residual_lineage_leak} aug={cfg.enabled}")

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
            p, tg, w = _sample_augmented(caches, rng, aug_rng, cfg)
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

    if early_stop and best_state is not None:
        model.load_state_dict(best_state)
        chosen_step = best_step
    else:
        chosen_step = step + 1

    dt = time.time() - t0
    out_dir = REPO / f"experiments/sot3038/weights/{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{fold.key}.pt"
    torch.save({"state_dict": model.state_dict(), "arch": "temporal_unet3d",
                "base": base, "lineage_holdout": fold.key, "held_out": list(fold.held_out),
                "train_families": train_families, "loss": "masked",
                "sigma_zyx": SIGMA_ZYX, "radius_zyx": RADIUS_ZYX, "fg_weight": FG_WEIGHT,
                "steps_ran": step + 1, "chosen_step": chosen_step, "tag": tag, "seed": seed,
                "aug": vars(cfg) if hasattr(cfg, "__dict__") else cfg.__dict__,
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


def _cfg_from_args(args) -> AugConfig:
    return AugConfig(
        enabled=not args.no_aug,
        mixup_prob=args.mixup_prob, mixup_alpha=args.mixup_alpha,
        div_prob=args.div_prob, div_fraction=args.div_fraction, div_max=args.div_max,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="aug", help="weights subdir + label")
    ap.add_argument("--early-stop", action="store_true")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--only", default=None, help="train a single lineage fold (44b6|6bba)")
    ap.add_argument("--out", default=None)
    # augmentation knobs
    ap.add_argument("--no-aug", action="store_true", help="disable augmentation (baseline reproduction)")
    ap.add_argument("--mixup-prob", type=float, default=0.5)
    ap.add_argument("--mixup-alpha", type=float, default=2.0)
    ap.add_argument("--div-prob", type=float, default=0.5)
    ap.add_argument("--div-fraction", type=float, default=0.3)
    ap.add_argument("--div-max", type=int, default=12)
    args = ap.parse_args(argv)

    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    def log(m):
        print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)

    cfg = _cfg_from_args(args)
    folds = learned_candidate_folds(CV_HOLDOUT, by="lineage")
    if args.only:
        folds = tuple(f for f in folds if f.key == args.only)
    out = args.out or str(REPO / f"experiments/sot3038/train_summary_{args.tag}.json")
    summary = []
    for fold in folds:
        summary.append(train_fold(
            fold, cfg=cfg, steps=args.steps, batch=args.batch, lr=args.lr, base=args.base,
            seed=args.seed, device=args.device, tag=args.tag,
            early_stop=args.early_stop, eval_every=args.eval_every,
            patience=args.patience, log=log))
    Path(out).write_text(json.dumps(
        {"folds": summary, "config": vars(args), "aug_cfg": vars(cfg)}, indent=2) + "\n")
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
