"""SOT-3036 — leave-one-LINEAGE-out leak-free CV A/B: the own-converged masked
3D U-Net detector vs the classical DoG+NMS champion.

Detection-only swap, linking fixed (champion motion-model linker): every arm runs
the SAME leak-free harness (``biohub_tracking.eval.cv`` primitives) differing ONLY
in the per-voxel detector, so the A/B isolates the detector.

The training-side discipline is the key difference from SOT-2993's ``run_ab.py``:
each of the four scored videos is detected with the checkpoint of the fold that
held out its **entire embryo lineage** (``weights/<tag>/<lineage>.pt``), so no
video of the scored lineage was ever in that detector's training set — a truly
leak-free number (``eval/leak_audit.py`` leave-one-LINEAGE-out).

Arms are ``<tag>`` weight dirs under ``experiments/sot3036/weights/`` (e.g.
``converged`` and ``undertrained`` for the convergence A/B). Promotion gate
(CLAUDE.md / SOT-2817): beat champion micro-adj beyond the noise band AND regress
no single family; otherwise champion stays byte-frozen and nothing ships. Runs in
the repo ``.venv`` (torch + scipy + zarr).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from biohub_tracking.champion import champion_params, load_champion_config
from biohub_tracking.eval.cv import (
    CHAMPION_REFERENCE_MICRO_ADJ,
    CV_HOLDOUT,
    aggregate,
    cv_result_to_dict,
    evaluate_cv,
    score_family,
)
from biohub_tracking.io import (
    geff_estimated_num_nodes,
    geff_scale,
    load_geff,
)
from biohub_tracking.learned_detect import (
    LearnedDetector,
    LearnedDetectorConfig,
)
from biohub_tracking.link import link_centroids
from biohub_tracking.pipeline import _open_image_array

NOISE = 0.003

# For historical A/B context (printed, not gated): SOT-2993 leave-one-VIDEO-out
# undertrained (same-lineage-sibling leak) micro_adj, and champion.
SOT2993_VIDEO_OUT_MICRO_ADJ = 0.6217


def _build_detector(weights: Path, threshold: float, device: str) -> LearnedDetector:
    cfg = LearnedDetectorConfig(
        enabled=True, arch="temporal_unet3d", weights=None,
        threshold=threshold, nms_size_zyx=(2, 5, 5), device=device,
    )
    return LearnedDetector(cfg).load(weights_path=weights)


def learned_cv(weights_dir: Path, threshold: float, device: str, max_t: int | None, log,
               label: str) -> dict:
    """Score every CV family with the checkpoint that held out its LINEAGE."""
    _detect, link, _scale = champion_params(load_champion_config())
    rows = []
    for fam in CV_HOLDOUT:
        weights = weights_dir / f"{fam.lineage}.pt"  # leave-one-LINEAGE-out mapping
        if not weights.is_file():
            raise FileNotFoundError(
                f"missing leave-one-LINEAGE-out weights for lineage {fam.lineage} "
                f"(video {fam.name}): {weights}")
        det = _build_detector(weights, threshold, device)
        arr = _open_image_array(REPO / fam.image)
        t0 = time.time()
        detections = det.detect_series(arr, max_t=max_t)
        pred = link_centroids(detections, scale=geff_scale(REPO / fam.geff), params=link)
        gt = load_geff(REPO / fam.geff)
        n_true = geff_estimated_num_nodes(REPO / fam.geff)
        row = score_family(fam, pred, gt, n_true, scale=geff_scale(REPO / fam.geff))
        n_det = sum(len(v) for v in detections.values())
        log(f"  [{label}|{fam.name}|lin={fam.lineage}] thr={threshold} det={n_det} "
            f"pred_nodes={row.num_pred_nodes} tp={row.edge_tp} fp={row.edge_fp} "
            f"fn={row.edge_fn} adj={row.adj_edge_jaccard:.4f} ({time.time()-t0:.1f}s)")
        rows.append(row)
    return cv_result_to_dict(aggregate(rows))


def _gate(arm: dict, champ: dict) -> dict:
    champ_by_family = {r["name"]: r["adjusted_edge_jaccard"] for r in champ["per_dataset"]}
    arm_by_family = {r["name"]: r["adjusted_edge_jaccard"] for r in arm["per_dataset"]}
    no_regression = all(arm_by_family[n] >= champ_by_family[n] - 1e-9 for n in champ_by_family)
    micro_delta = arm["micro_adj_edge_jaccard"] - champ["micro_adj_edge_jaccard"]
    promote = (micro_delta > NOISE) and no_regression
    decision = "PROMOTE" if promote else (
        "REJECT" if micro_delta < -NOISE or not no_regression else "INCONCLUSIVE")
    return {
        "micro_adj_arm": arm["micro_adj_edge_jaccard"],
        "micro_adj_champion": champ["micro_adj_edge_jaccard"],
        "micro_adj_delta": round(micro_delta, 4),
        "no_regression": no_regression,
        "per_family_delta": {n: round(arm_by_family[n] - champ_by_family[n], 4)
                             for n in champ_by_family},
        "decision": decision,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="converged",
                    help="comma list of weight-dir tags under experiments/sot3036/weights/")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="committed operating point for the promotion decision")
    ap.add_argument("--sweep", type=str, default="0.3,0.5,0.7",
                    help="diagnostic threshold sweep (NOT used for promotion)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-t", type=int, default=None, help="cap timepoints (debug)")
    ap.add_argument("--out", default=str(REPO / "experiments/sot3036/screen_lineage_ab.json"))
    ap.add_argument("--tag", default="screen")
    args = ap.parse_args(argv)

    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    def log(m):
        print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    log("champion CV (classical DoG+NMS, harness evaluate_cv)...")
    champ = cv_result_to_dict(evaluate_cv())
    log(f"champion micro_adj={champ['micro_adj_edge_jaccard']} (ref {CHAMPION_REFERENCE_MICRO_ADJ})")

    committed = {}
    sweeps = {}
    gates = {}
    for arm in arms:
        wd = REPO / f"experiments/sot3036/weights/{arm}"
        log(f"{arm} leave-one-LINEAGE-out CV at committed threshold={args.threshold} (weights {wd})...")
        committed[arm] = learned_cv(wd, args.threshold, args.device, args.max_t, log, arm)
        log(f"{arm} micro_adj={committed[arm]['micro_adj_edge_jaccard']}")
        gates[arm] = _gate(committed[arm], champ)
        arm_sweep = {}
        for thr in [float(s) for s in args.sweep.split(",") if s.strip()]:
            if thr == args.threshold:
                arm_sweep[str(thr)] = committed[arm]
                continue
            log(f"{arm} diagnostic sweep threshold={thr}...")
            arm_sweep[str(thr)] = learned_cv(wd, thr, args.device, args.max_t, log, arm)
        sweeps[arm] = arm_sweep

    payload = {
        "tag": args.tag,
        "split": "leave-one-LINEAGE-out (leak-free; SOT-3015)",
        "committed_threshold": args.threshold,
        "noise_band": NOISE,
        "reference": {
            "champion_micro_adj": champ["micro_adj_edge_jaccard"],
            "sot2993_video_out_undertrained_micro_adj": SOT2993_VIDEO_OUT_MICRO_ADJ,
            "borrowed_weights_contaminated_upper_bound": 0.81,
        },
        "champion_cv": champ,
        "committed_cv": committed,
        "diagnostic_sweep": sweeps,
        "gates": gates,
        "overall_decision": (
            "PROMOTE" if any(g["decision"] == "PROMOTE" for g in gates.values())
            else "REJECT" if any(g["decision"] == "REJECT" for g in gates.values())
            else "INCONCLUSIVE"),
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")
    for arm, g in gates.items():
        log(f"[{arm}] decision={g['decision']} micro_adj={g['micro_adj_arm']:.4f} "
            f"micro_delta_vs_champ={g['micro_adj_delta']:+.4f} no_regression={g['no_regression']} "
            f"delta_vs_sot2993_videoout={g['micro_adj_arm']-SOT2993_VIDEO_OUT_MICRO_ADJ:+.4f}")
    log(f"OVERALL={payload['overall_decision']}")
    log(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
