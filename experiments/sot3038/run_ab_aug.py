"""SOT-3038 — leave-one-LINEAGE-out leak-free CV A/B for the portable augmentation
lever: the **aug** arm (mixup + division augmentation, trained by
``train_aug_lineage.py``) vs the SOT-3036 un-augmented **baseline** ``converged`` arm
(micro_adj 0.2749) and the classical champion (0.676).

Detection-only swap; linking fixed to the champion motion-model linker; every arm runs
the SAME leak-free harness (``biohub_tracking.eval.cv`` primitives) differing ONLY in
the per-voxel detector checkpoint. Each scored video is detected with the checkpoint of
the fold that held out its ENTIRE lineage (leave-one-LINEAGE-out; ``eval/leak_audit.py``).

The primary comparison is **aug vs baseline** (same seed, same everything except the
augmentation transform) — that isolates the lever. The champion gate is reported too but
the lever's own effect is the aug↔baseline delta. Runs in the repo ``.venv``.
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
from biohub_tracking.io import geff_estimated_num_nodes, geff_scale, load_geff
from biohub_tracking.learned_detect import LearnedDetector, LearnedDetectorConfig
from biohub_tracking.link import link_centroids
from biohub_tracking.pipeline import _open_image_array

NOISE = 0.003

# Arm tag -> weights directory (leave-one-LINEAGE-out: <dir>/<lineage>.pt)
ARM_DIRS = {
    "aug": REPO / "experiments/sot3038/weights/aug",
    "baseline": REPO / "experiments/sot3036/weights/converged",
}


def _build_detector(weights: Path, threshold: float, device: str) -> LearnedDetector:
    cfg = LearnedDetectorConfig(
        enabled=True, arch="temporal_unet3d", weights=None,
        threshold=threshold, nms_size_zyx=(2, 5, 5), device=device,
    )
    return LearnedDetector(cfg).load(weights_path=weights)


def learned_cv(weights_dir: Path, threshold: float, device: str, max_t, log, label: str) -> dict:
    _detect, link, _scale = champion_params(load_champion_config())
    rows = []
    for fam in CV_HOLDOUT:
        weights = weights_dir / f"{fam.lineage}.pt"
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


def _gate(arm: dict, ref: dict, ref_label: str) -> dict:
    ref_by = {r["name"]: r["adjusted_edge_jaccard"] for r in ref["per_dataset"]}
    arm_by = {r["name"]: r["adjusted_edge_jaccard"] for r in arm["per_dataset"]}
    no_regression = all(arm_by[n] >= ref_by[n] - 1e-9 for n in ref_by)
    micro_delta = arm["micro_adj_edge_jaccard"] - ref["micro_adj_edge_jaccard"]
    promote = (micro_delta > NOISE) and no_regression
    decision = "PROMOTE" if promote else (
        "REJECT" if micro_delta < -NOISE or not no_regression else "INCONCLUSIVE")
    return {
        "ref": ref_label,
        "micro_adj_arm": arm["micro_adj_edge_jaccard"],
        "micro_adj_ref": ref["micro_adj_edge_jaccard"],
        "micro_adj_delta": round(micro_delta, 4),
        "no_regression": no_regression,
        "per_family_delta": {n: round(arm_by[n] - ref_by[n], 4) for n in ref_by},
        "decision": decision,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="aug,baseline")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--sweep", type=str, default="0.3,0.5,0.7")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-t", type=int, default=None)
    ap.add_argument("--out", default=str(REPO / "experiments/sot3038/screen_aug_ab.json"))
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

    committed, sweeps = {}, {}
    for arm in arms:
        wd = ARM_DIRS[arm]
        log(f"{arm} leave-one-LINEAGE-out CV @thr={args.threshold} (weights {wd})...")
        committed[arm] = learned_cv(wd, args.threshold, args.device, args.max_t, log, arm)
        log(f"{arm} micro_adj={committed[arm]['micro_adj_edge_jaccard']}")
        arm_sweep = {}
        for thr in [float(s) for s in args.sweep.split(",") if s.strip()]:
            if thr == args.threshold:
                arm_sweep[str(thr)] = committed[arm]
                continue
            log(f"{arm} diagnostic sweep threshold={thr}...")
            arm_sweep[str(thr)] = learned_cv(wd, thr, args.device, args.max_t, log, arm)
        sweeps[arm] = arm_sweep

    # gates: aug vs champion (promotion gate) AND aug vs baseline (the lever's effect)
    gates = {}
    if "aug" in committed:
        gates["aug_vs_champion"] = _gate(committed["aug"], champ, "champion")
        if "baseline" in committed:
            gates["aug_vs_baseline"] = _gate(committed["aug"], committed["baseline"], "baseline")

    payload = {
        "tag": args.tag,
        "split": "leave-one-LINEAGE-out (leak-free; SOT-3015)",
        "committed_threshold": args.threshold,
        "noise_band": NOISE,
        "reference": {
            "champion_micro_adj": champ["micro_adj_edge_jaccard"],
            "sot3036_converged_baseline_micro_adj": 0.2749,
            "borrowed_weights_contaminated_upper_bound": 0.81,
        },
        "champion_cv": champ,
        "committed_cv": committed,
        "diagnostic_sweep": sweeps,
        "gates": gates,
        "overall_decision": (
            "PROMOTE" if gates.get("aug_vs_champion", {}).get("decision") == "PROMOTE"
            else "REJECT" if gates.get("aug_vs_champion", {}).get("decision") == "REJECT"
            else "INCONCLUSIVE"),
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")
    for name, g in gates.items():
        log(f"[{name}] decision={g['decision']} micro_adj={g['micro_adj_arm']:.4f} "
            f"delta_vs_{g['ref']}={g['micro_adj_delta']:+.4f} no_regression={g['no_regression']}")
    log(f"OVERALL(vs champion)={payload['overall_decision']}")
    log(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
