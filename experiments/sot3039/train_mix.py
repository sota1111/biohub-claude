"""SOT-3039 — path A / D3: external-GT distillation as an auxiliary detector-training
supervision, measured on the leave-one-LINEAGE-out leak-free CV.

The D1 result (SOT-3036) proved the binding wall is **density-regime coverage of the
legal training data**, not convergence: the sparse-only (hold-6bba) fold over-detects
on the dense 6bba videos and links to ``adj=0``. D3 adds density diversity from a
legally-licensed external GT (CTC Fluo-N3DH-CE — a developing embryo spanning
sparse→dense) as an **auxiliary** supervisor (own biohub data = primary, CTC = aux).

A/B, one variable isolated
--------------------------
Everything (arch ``temporal_unet3d``, masked-sparse loss, sigma/radius/patch, seed,
batch, lr, base, leave-one-LINEAGE-out split, held-frame val + early-stop) is reused
**verbatim** from the SOT-3036 harness (imported, not re-implemented). The single A/B
variable is ``--aux-frac``:

* ``--aux-frac 0.0``  → OFF arm = biohub-only baseline (reproduces D1 converged).
* ``--aux-frac 0.35`` → ON arm  = each training patch is drawn from the CTC aux pool
  with probability 0.35 (own primary, external aux). The val bank stays own-only, so
  the convergence signal still measures fit to the biohub regime.

Weights → ``experiments/sot3039/weights/<tag>/<lineage>.pt`` for ``run_ab_mix.py`` to
score through the same leak-free CV harness. Runs in the repo ``.venv`` (torch + GPU).
The ``.pt`` are gitignored. No borrowed weight bytes — CTC contributes *data*, not
weights, and its license/provenance is recorded in ``external_gt.CTC_DATASETS``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

# Reuse the SOT-3036 harness verbatim (arch/loss/hyperparams/val-bank/patch-sampler)
_spec = importlib.util.spec_from_file_location(
    "sot3036_train_lineage", REPO / "experiments/sot3036/train_lineage.py")
_tl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tl)

FamilyCache = _tl.FamilyCache
_sample_patch = _tl._sample_patch
_build_val_bank = _tl._build_val_bank
masked_mse = _tl.masked_mse
PATCH_ZYX = _tl.PATCH_ZYX


def _fit_patch(arr: np.ndarray, shape=PATCH_ZYX) -> np.ndarray:
    """Zero-pad (never crop centroids) a (Z,Y,X) patch to the fixed training shape.
    Guards against short external frames (e.g. CE seq 02 is 31 deep) so every item
    in a batch stacks to an identical shape regardless of source dataset."""
    if arr.shape == tuple(shape):
        return arr
    out = np.zeros(shape, dtype=arr.dtype)
    z, y, x = (min(a, b) for a, b in zip(arr.shape, shape))
    out[:z, :y, :x] = arr[:z, :y, :x]
    return out

from biohub_tracking.eval.cv import CV_HOLDOUT
from biohub_tracking.eval.leak_audit import learned_candidate_folds
from biohub_tracking.external_gt import discover_ctc_families, provenance_record
from biohub_tracking.learned_detect import _build_arch


def _build_ctc_aux(ctc_root, max_frames: int, log) -> list:
    fams = discover_ctc_families(
        ctc_root, dataset="Fluo-N3DH-CE", max_frames=max_frames, preload=True, min_voxels=3)
    for f in fams:
        prof = f.density_profile()
        log(f"[aux] {f.name}: frames={len(f.gt)} labels={f.n_labels} "
            f"density[min..max]={min(prof)}..{max(prof)}")
    return fams


def train_fold(fold, aux_caches, *, steps, batch, lr, base, seed, device, tag,
               aux_frac, early_stop, eval_every, patience, log) -> dict:
    import torch

    rng = np.random.default_rng(seed)
    aux_rng = np.random.default_rng(seed + 4242)  # aux/own coin — separate stream
    torch.manual_seed(seed)
    dev = torch.device(device)
    train_families = list(fold.train)
    own = [FamilyCache(f) for f in train_families]
    n_pos = sum(c.n_labels for c in own)
    use_aux = aux_frac > 0.0 and len(aux_caches) > 0
    n_aux = sum(c.n_labels for c in aux_caches) if use_aux else 0
    log(f"[{tag}|{fold.key}] held_out={fold.held_out} own={train_families} "
        f"own_labels={n_pos} aux_frac={aux_frac} aux_caches={len(aux_caches) if use_aux else 0} "
        f"aux_labels={n_aux} residual_leak={fold.residual_lineage_leak}")

    model = _build_arch("temporal_unet3d").to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    val_bank = _build_val_bank(own, seed)  # own-only convergence signal (biohub regime)

    t0 = time.time()
    losses: list[float] = []
    loss_curve: list[dict] = []
    aux_draws = 0
    best_val, best_state, best_step, bad_evals, stopped_early = float("inf"), None, 0, 0, False

    for step in range(steps):
        patches, targets, weights = [], [], []
        for _ in range(batch):
            if use_aux and float(aux_rng.random()) < aux_frac:
                c = aux_caches[aux_rng.integers(len(aux_caches))]
                p, tg, w = _sample_patch(c, c.train_frames, rng)
                aux_draws += 1
            else:
                c = own[rng.integers(len(own))]
                p, tg, w = _sample_patch(c, c.train_frames, rng)
            patches.append(_fit_patch(p))
            targets.append(_fit_patch(tg))
            weights.append(_fit_patch(w))
        xb = torch.from_numpy(np.stack(patches))[:, None].to(dev)
        yb = torch.from_numpy(np.stack(targets))[:, None].to(dev)
        wb = torch.from_numpy(np.stack(weights))[:, None].to(dev)
        loss_val = masked_mse(model(xb), yb, wb)
        opt.zero_grad()
        loss_val.backward()
        opt.step()
        losses.append(float(loss_val.item()))

        if (step + 1) % eval_every == 0 or (step + 1) == steps:
            vloss = _tl._val_loss(model, val_bank, dev)
            tr = float(np.mean(losses[-eval_every:]))
            loss_curve.append({"step": step + 1, "train": round(tr, 6), "val": round(vloss, 6)})
            log(f"[{tag}|{fold.key}] step {step+1}/{steps} train={tr:.5f} val={vloss:.5f} "
                f"best_val={best_val:.5f}@{best_step} aux_draws={aux_draws}")
            if vloss < best_val - 1e-5:
                best_val, best_step = vloss, step + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_evals = 0
            else:
                bad_evals += 1
                if early_stop and bad_evals >= patience:
                    stopped_early = True
                    log(f"[{tag}|{fold.key}] early-stop@{step+1} best={best_val:.5f}@{best_step}")
                    break

    if early_stop and best_state is not None:
        model.load_state_dict(best_state)
        chosen_step = best_step
    else:
        chosen_step = step + 1

    dt = time.time() - t0
    out_dir = REPO / f"experiments/sot3039/weights/{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{fold.key}.pt"
    torch.save({"state_dict": model.state_dict(), "arch": "temporal_unet3d", "base": base,
                "lineage_holdout": fold.key, "held_out": list(fold.held_out),
                "train_families": train_families, "loss": "masked",
                "aux_frac": aux_frac, "aux_caches": [c.name for c in aux_caches] if use_aux else [],
                "steps_ran": step + 1, "chosen_step": chosen_step, "tag": tag, "seed": seed,
                "provenance": "own_primary+ctc_aux_no_borrowed_weights"},
               out_path)
    log(f"[{tag}|{fold.key}] saved {out_path} | {dt:.1f}s chosen_step={chosen_step} "
        f"best_val={best_val:.5f} aux_draws={aux_draws}")
    return {"lineage_holdout": fold.key, "held_out": list(fold.held_out),
            "train_families": train_families, "n_own_labels": n_pos, "n_aux_labels": n_aux,
            "aux_frac": aux_frac, "aux_draws": aux_draws,
            "residual_lineage_leak": fold.residual_lineage_leak, "loss": "masked",
            "steps_ran": step + 1, "chosen_step": chosen_step, "best_val": round(best_val, 6),
            "final_train_loss": round(float(np.mean(losses[-50:])), 6),
            "stopped_early": stopped_early, "seconds": round(dt, 1),
            "loss_curve": loss_curve, "weights": str(out_path)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="mix_on")
    ap.add_argument("--aux-frac", type=float, default=0.35,
                    help="prob a training patch is drawn from the CTC aux pool (0=OFF baseline)")
    ap.add_argument("--ctc-root", default="/tmp/ctc/extracted",
                    help="root containing Fluo-N3DH-CE/ (fetch-only if absent)")
    ap.add_argument("--aux-max-frames", type=int, default=40,
                    help="evenly-spaced annotated frames per CTC sequence (bounds RAM/decode)")
    ap.add_argument("--early-stop", action="store_true")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--only", default=None, help="single lineage fold (44b6|6bba)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    def log(m):
        print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)

    aux_caches = []
    present = False
    if args.aux_frac > 0.0:
        aux_caches = _build_ctc_aux(args.ctc_root, args.aux_max_frames, log)
        present = len(aux_caches) > 0
        if not present:
            log(f"[aux] no CTC data under {args.ctc_root} → fetch-only; ON arm degrades to OFF")
    prov = provenance_record("Fluo-N3DH-CE", present=present, families=aux_caches or None)
    log(f"[provenance] {json.dumps(prov)}")

    folds = learned_candidate_folds(CV_HOLDOUT, by="lineage")
    if args.only:
        folds = tuple(f for f in folds if f.key == args.only)
    out = args.out or str(REPO / f"experiments/sot3039/train_summary_{args.tag}.json")
    summary = []
    for fold in folds:
        summary.append(train_fold(
            fold, aux_caches, steps=args.steps, batch=args.batch, lr=args.lr, base=args.base,
            seed=args.seed, device=args.device, tag=args.tag, aux_frac=args.aux_frac,
            early_stop=args.early_stop, eval_every=args.eval_every, patience=args.patience,
            log=log))
    Path(out).write_text(json.dumps(
        {"folds": summary, "config": vars(args), "provenance": prov}, indent=2) + "\n")
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
