"""SOT-3039 — leave-one-LINEAGE-out leak-free CV for the external-GT-mix A/B.

Scores each ``experiments/sot3039/weights/<tag>/`` arm (e.g. ``mix_off`` = biohub-only
baseline, ``mix_on`` = biohub + CTC aux) through the SAME leak-free CV harness used by
SOT-3036 (imported verbatim), so the A/B isolates the CTC external-GT auxiliary
supervision. Promotion gate (CLAUDE.md / SOT-2817): beat champion micro-adj beyond the
noise band AND regress no single family; otherwise champion stays byte-frozen.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

_spec = importlib.util.spec_from_file_location(
    "sot3036_run_ab_lineage", REPO / "experiments/sot3036/run_ab_lineage.py")
_ab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ab)

from biohub_tracking.eval.cv import (
    CHAMPION_REFERENCE_MICRO_ADJ,
    cv_result_to_dict,
    evaluate_cv,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="mix_off,mix_on")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--sweep", type=str, default="0.3,0.5,0.7")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-t", type=int, default=None)
    ap.add_argument("--out", default=str(REPO / "experiments/sot3039/screen_mix_ab.json"))
    ap.add_argument("--tag", default="screen")
    args = ap.parse_args(argv)

    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    def log(m):
        print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    log("champion CV (classical DoG+NMS)...")
    champ = cv_result_to_dict(evaluate_cv())
    log(f"champion micro_adj={champ['micro_adj_edge_jaccard']} (ref {CHAMPION_REFERENCE_MICRO_ADJ})")

    committed, sweeps, gates = {}, {}, {}
    for arm in arms:
        wd = REPO / f"experiments/sot3039/weights/{arm}"
        log(f"{arm} leave-one-LINEAGE-out CV @thr={args.threshold} ({wd})...")
        committed[arm] = _ab.learned_cv(wd, args.threshold, args.device, args.max_t, log, arm)
        log(f"{arm} micro_adj={committed[arm]['micro_adj_edge_jaccard']}")
        gates[arm] = _ab._gate(committed[arm], champ)
        arm_sweep = {}
        for thr in [float(s) for s in args.sweep.split(",") if s.strip()]:
            if thr == args.threshold:
                arm_sweep[str(thr)] = committed[arm]
                continue
            log(f"{arm} diagnostic sweep thr={thr}...")
            arm_sweep[str(thr)] = _ab.learned_cv(wd, thr, args.device, args.max_t, log, arm)
        sweeps[arm] = arm_sweep

    # direct OFF->ON delta (the isolated D3 effect), if both arms present
    ab_delta = None
    if "mix_off" in committed and "mix_on" in committed:
        off = {r["name"]: r["adjusted_edge_jaccard"] for r in committed["mix_off"]["per_dataset"]}
        on = {r["name"]: r["adjusted_edge_jaccard"] for r in committed["mix_on"]["per_dataset"]}
        ab_delta = {
            "micro_off": committed["mix_off"]["micro_adj_edge_jaccard"],
            "micro_on": committed["mix_on"]["micro_adj_edge_jaccard"],
            "micro_on_minus_off": round(
                committed["mix_on"]["micro_adj_edge_jaccard"]
                - committed["mix_off"]["micro_adj_edge_jaccard"], 4),
            "per_family_on_minus_off": {n: round(on[n] - off[n], 4) for n in off},
        }

    payload = {
        "tag": args.tag,
        "split": "leave-one-LINEAGE-out (leak-free; SOT-3015)",
        "committed_threshold": args.threshold,
        "noise_band": _ab.NOISE,
        "reference": {
            "champion_micro_adj": champ["micro_adj_edge_jaccard"],
            "d1_converged_micro_adj_sot3036": 0.2749,
            "borrowed_weights_contaminated_upper_bound": 0.81,
        },
        "champion_cv": champ,
        "committed_cv": committed,
        "diagnostic_sweep": sweeps,
        "gates": gates,
        "ab_off_on_delta": ab_delta,
        "overall_decision": (
            "PROMOTE" if any(g["decision"] == "PROMOTE" for g in gates.values())
            else "REJECT" if any(g["decision"] == "REJECT" for g in gates.values())
            else "INCONCLUSIVE"),
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")
    for arm, g in gates.items():
        log(f"[{arm}] decision={g['decision']} micro_adj={g['micro_adj_arm']:.4f} "
            f"micro_delta_vs_champ={g['micro_adj_delta']:+.4f} no_regression={g['no_regression']}")
    if ab_delta:
        log(f"[D3 effect] micro ON-OFF={ab_delta['micro_on_minus_off']:+.4f} "
            f"per_family={ab_delta['per_family_on_minus_off']}")
    log(f"OVERALL={payload['overall_decision']}")
    log(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
