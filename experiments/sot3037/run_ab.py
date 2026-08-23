"""SOT-3037 — close the last 4/4 leak-free gate wall on the LEARNED-DETECTION
substrate by making the detection *operating point* REGIME-CONDITIONAL instead of
a single global value.

Background (SOT-3012, PR#102): feeding the royerlab released-weights TemporalUNet3D
DETECTION substrate into the CHAMPION classical ARGUS motion-link (linking byte
据置き) improves 3/4 CV families massively but REGRESSES exactly one — the sparse
44b6_0b24845f (best thr=0.999: -0.0201). The wall's diagnosis: a single *global*
detection operating point is wrong for one sequence. This run tests whether a
GT-free, test-computable observable can route that sequence to a recall-preserving
operating point (a **classical fallback** or a **more conservative detection
threshold**) WITHOUT touching the three that gain, i.e. close 3/4 -> 4/4.

What this run produces, in ONE pass (same seed, same weights, same linker):
  * CHAMPION classical arm — the pure-classical champion CV (also the "classical
    fallback" score for any family), from the SAME detection pass whose point
    cloud gives the GT-free covariates (no double detection).
  * LEARNED arm at each detection threshold in --det-thresholds (default 0.999
    plus a more-conservative 0.9999): learned centres -> champion link -> score.
  * GT-free FIRING RECORD per family: classical & learned detection counts, the
    learned/classical over-detection ratio r, and the SOT-2921 density covariate
    median_knn_um computed on BOTH the classical and the learned point clouds.
  * Regime-conditional POLICIES built from those observables (single-lever
    ablation, regime-conditioning ON vs OFF):
      - median_knn (SOT-2921 covariate, issue-referenced): sparse->classical.
      - over-detection ratio: r>tau -> classical fallback (tau fit leave-one-
        LINEAGE-out AND a fixed principled tau).
      - leave-one-LINEAGE-out fit of the best single-covariate split over the
        substrate choice {classical, learned@thr} (the honest leak-free policy).
      - ORACLE (label-aware, per-family best-non-regressing): the UPPER BOUND a
        perfect regime router could reach — proves whether the wall is a *policy*
        limit or an *observability* limit.
  * The mandatory 4/4 per-family NON-REGRESSION gate + micro_adj delta for every
    arm, and an honest decision.

LEAK CAVEAT (inherited from SOT-3011/3012, recorded honestly): the released
split_0 weights were trained on the labelled train videos INCLUDING these four CV
families, so the learned-detection CV is an OPTIMISTIC (train-contaminated) upper
bound — NOT a leak-free detector estimate. The true own-trained leave-one-LINEAGE-
out detector (SOT-3036) scores 0.2749 << champion 0.676. Therefore even a 4/4
closure here CANNOT justify promotion; the champion stays byte-frozen. This run's
value is the leak-free *policy* methodology + the observability verdict.

No Kaggle submission (child issue). Reuses SOT-3011's fetched infra (royerlab clone
+ released weights under experiments/sot3011/_ext). Runs in the repo .venv
(torch+cuda). Deterministic numpy/scipy + a fixed-weight forward pass.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXT = REPO / "experiments/sot3011/_ext/royerlab"
ART = REPO / "experiments/sot3011/_ext/artifacts/cellmot-baseline-artifacts"
WEIGHTS = ART / "weights/unet_transformer/split_0/edge_predictor_best.pth"

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(EXT / "src"))
sys.path.insert(0, str(EXT / "scripts"))

import numpy as np  # noqa: E402

from biohub_tracking.champion import champion_params, load_champion_config  # noqa: E402
from biohub_tracking.detect import detect_volume_series  # noqa: E402
from biohub_tracking.eval.cv import (  # noqa: E402
    CV_HOLDOUT,
    aggregate,
    cv_result_to_dict,
    score_family,
)
from biohub_tracking.eval.regime import assign_regime, sequence_covariates  # noqa: E402
from biohub_tracking.io import (  # noqa: E402
    geff_estimated_num_nodes,
    geff_scale,
    load_geff,
)
from biohub_tracking.link import link_centroids  # noqa: E402
from biohub_tracking.pipeline import _open_image_array  # noqa: E402

# Promotion noise band on micro_adj (same as SOT-3012).
NOISE = 0.003
# SOT-2921 published median_knn_um regime threshold (GT-free, µm). Referenced by
# the issue. dense_is_low=True (tighter spacing => denser).
SOT2921_KNN_THRESHOLD = 9.017
CHAMPION_OP = "classical"


def _log(m: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def _detections_by_t(coords: np.ndarray) -> dict[int, np.ndarray]:
    """Group learned coords[N,4]=(t,z,y,x) into {t:(M,3) zyx}, row order preserved
    (matches link_centroids' deterministic id assignment)."""
    by_t: dict[int, list] = defaultdict(list)
    for t, z, y, x in coords:
        by_t[int(t)].append((float(z), float(y), float(x)))
    return {t: np.asarray(v, dtype=float) for t, v in sorted(by_t.items())}


def _count(det: dict[int, np.ndarray]) -> int:
    return int(sum(v.shape[0] for v in det.values()))


def _no_regression(arm_by, champ_by, eps=1e-9) -> bool:
    return all(arm_by[n] >= champ_by[n] - eps for n in champ_by)


def _micro_adj(rows) -> float:
    """Weighted micro adjusted edge Jaccard (matches cv.aggregate arithmetic)."""
    wsum = sum(r.weight * r.adj_edge_jaccard for r in rows if r.weight > 0)
    wtot = sum(r.weight for r in rows if r.weight > 0)
    return wsum / wtot if wtot > 0 else float("nan")


def _gate(arm_rows, champ_rows) -> dict:
    """4/4 non-regression + micro_adj delta gate for a per-family arm vs champion."""
    champ_by = {r.name: r.adj_edge_jaccard for r in champ_rows}
    arm_by = {r.name: r.adj_edge_jaccard for r in arm_rows}
    no_reg = _no_regression(arm_by, champ_by)
    delta = _micro_adj(arm_rows) - _micro_adj(champ_rows)
    promote = (delta > NOISE) and no_reg
    decision = (
        "PROMOTE"
        if promote
        else ("REJECT" if (delta < -NOISE or not no_reg) else "INCONCLUSIVE")
    )
    return {
        "micro_adj_arm": round(_micro_adj(arm_rows), 4),
        "micro_adj_champion": round(_micro_adj(champ_rows), 4),
        "micro_adj_delta": round(delta, 4),
        "no_regression": bool(no_reg),
        "n_nonregress": int(sum(arm_by[n] >= champ_by[n] - 1e-9 for n in champ_by)),
        "per_family_adj": {n: round(arm_by[n], 4) for n in champ_by},
        "per_family_delta": {n: round(arm_by[n] - champ_by[n], 4) for n in champ_by},
        "decision": decision,
    }


# --------------------------------------------------------------------------- #
#  Leave-one-LINEAGE-out fit of a single-covariate split over substrate choice  #
# --------------------------------------------------------------------------- #
def _threshold_candidates(vals):
    """Midpoints between adjacent sorted training values + degenerate edges
    (-inf => all-sparse, +inf => all-dense), so the fit can also pick a single
    global operating point everywhere."""
    v = sorted(x for x in vals if not math.isnan(x))
    mids = [(a + b) / 2.0 for a, b in pairwise(v) if b > a]
    return [float("-inf"), *mids, float("inf")]


def _lofo_policy_fit(
    families,
    lineage_of,
    covariate_by_fam,
    scored,            # {(fam, op): FamilyResult}
    champ_by,          # {fam: champion adj}
    dense_op,          # op string applied to the "dense" regime
    sparse_op,         # op string applied to the "sparse" regime (recall side)
    *,
    dense_is_low=True,
    eps=1e-9,
):
    """Leave-one-LINEAGE-out CV of a covariate-thresholded policy that routes each
    family to `dense_op` or `sparse_op`. For each held-out lineage, fit the split
    threshold on the OTHER lineage's families ONLY (maximise train micro subject to
    train non-regression vs champion; fall back to champion-everywhere if no split
    clears), then apply to the held-out families. Returns the concatenated held-out
    rows + the per-fold fit record. Honest leak-free: the covariate is GT-free and
    the threshold never sees the held-out lineage."""
    lineages = sorted({lineage_of(f) for f in families})
    held_rows = {}
    fold_records = []
    for hold in lineages:
        train = [f for f in families if lineage_of(f) != hold]
        test = [f for f in families if lineage_of(f) == hold]
        train_vals = [covariate_by_fam[f] for f in train]

        def rows_for(thr, fams):
            out = []
            for f in fams:
                reg = assign_regime(covariate_by_fam[f], thr, dense_is_low=dense_is_low)
                op = dense_op if reg == "dense" else sparse_op
                out.append(scored[(f, op)])
            return out

        best = None  # (train_micro, thr)
        for thr in _threshold_candidates(train_vals):
            tr_rows = rows_for(thr, train)
            if not all(r.adj_edge_jaccard >= champ_by[r.name] - eps for r in tr_rows):
                continue
            m = _micro_adj(tr_rows)
            if best is None or m > best[0] + 1e-12:
                best = (m, thr)
        if best is None:
            thr = float("inf")  # champion-everywhere fallback route uses dense_op
            # champion-everywhere: force classical on all (safe)
            for f in test:
                held_rows[f] = scored[(f, CHAMPION_OP)]
            fold_records.append(
                {"held_lineage": hold, "threshold": None,
                 "note": "no split cleared train non-regression -> champion fallback"}
            )
            continue
        thr = best[1]
        for f in test:
            reg = assign_regime(covariate_by_fam[f], thr, dense_is_low=dense_is_low)
            op = dense_op if reg == "dense" else sparse_op
            held_rows[f] = scored[(f, op)]
        fold_records.append(
            {"held_lineage": hold, "threshold": (None if math.isinf(thr) else round(thr, 5)),
             "train_micro_adj": round(best[0], 4),
             "test_assignment": {
                 f: (dense_op if assign_regime(covariate_by_fam[f], thr, dense_is_low=dense_is_low) == "dense" else sparse_op)
                 for f in test}}
        )
    rows = [held_rows[f] for f in families]
    return rows, fold_records


def _oracle_rows(families, scored, ops, champ_by):
    """Label-aware UPPER BOUND: per family pick the op with the highest adj that is
    non-regressing vs champion (champion classical is always available => always
    feasible). This is NOT leak-free; it bounds what a perfect router could do."""
    rows = []
    assign = {}
    for f in families:
        cands = [(scored[(f, op)].adj_edge_jaccard, op) for op in ops
                 if scored[(f, op)].adj_edge_jaccard >= champ_by[f] - 1e-9]
        best = max(cands, key=lambda t: t[0])
        rows.append(scored[(f, best[1])])
        assign[f] = best[1]
    return rows, assign


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--det-thresholds", default="0.999,0.9999",
                    help="comma list of learned detection sigmoid thresholds")
    ap.add_argument("--primary-thr", default="0.999",
                    help="the 'dense-regime' learned operating point (SOT-3012 best)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-frames", type=int, default=None, help="cap frames (debug)")
    ap.add_argument("--out", default=str(REPO / "experiments/sot3037/screen_regime_ab.json"))
    args = ap.parse_args(argv)

    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)

    import predict_unet_transformer as P
    _log(f"loading released weights {WEIGHTS.name} on {device} ...")
    model_bundle = P.load_model(WEIGHTS, device)
    model, window_size, downsample = model_bundle
    _log(f"model loaded (window_size={window_size}, downsample={downsample})")

    config = load_champion_config()
    detect_params, champ_link, _scale = champion_params(config)
    thresholds = [float(s) for s in args.det_thresholds.split(",") if s.strip()]
    primary_thr = float(args.primary_thr)
    if primary_thr not in thresholds:
        thresholds = [primary_thr, *thresholds]
    learned_ops = [f"learned@{t:g}" for t in thresholds]
    all_ops = [CHAMPION_OP, *learned_ops]

    scored: dict[tuple[str, str], object] = {}   # (family, op) -> FamilyResult
    firing: dict[str, dict] = {}                  # per-family GT-free record
    champ_rows = []

    for fam in CV_HOLDOUT:
        geff = REPO / fam.geff
        image = REPO / fam.image
        scale = geff_scale(geff)
        gt = load_geff(geff)
        n_true = geff_estimated_num_nodes(geff)

        # --- CLASSICAL champion arm (single detection pass -> covariate + score) ---
        t0 = time.time()
        arr = _open_image_array(image)
        classical_det = detect_volume_series(arr, detect_params, max_t=args.max_frames)
        n_classical = _count(classical_det)
        classical_pred = link_centroids(classical_det, scale=scale, params=champ_link)
        classical_row = score_family(fam, classical_pred, gt, n_true, scale=scale)
        scored[(fam.name, CHAMPION_OP)] = classical_row
        champ_rows.append(classical_row)
        cov_classical = sequence_covariates(classical_det)
        _log(f"  [classical|{fam.name}] det={n_classical} kept={classical_pred.num_nodes} "
             f"adj={classical_row.adj_edge_jaccard:.4f} knn_um={cov_classical['median_knn_um']:.3f} "
             f"({time.time()-t0:.1f}s)")

        # --- LEARNED arm at each threshold ---
        learned_meta = {}
        for thr, op in zip(thresholds, learned_ops):
            t1 = time.time()
            cfg = P.PredictConfig(det_threshold=thr, use_ilp=False)
            coords, _edges = P.predict_video(
                model, image, device, cfg=cfg, window_size=window_size,
                max_frames=args.max_frames, downsample=downsample)
            n_learned = len(coords)
            learned_det = _detections_by_t(coords)
            learned_pred = link_centroids(learned_det, scale=scale, params=champ_link)
            row = score_family(fam, learned_pred, gt, n_true, scale=scale)
            scored[(fam.name, op)] = row
            cov_learned = sequence_covariates(learned_det)
            learned_meta[op] = {
                "det_threshold": thr,
                "n_det_learned": int(n_learned),
                "over_detection_ratio_vs_classical": (
                    round(n_learned / n_classical, 4) if n_classical else None),
                "kept_nodes": int(learned_pred.num_nodes),
                "edge_tp": int(row.edge_tp), "edge_fp": int(row.edge_fp),
                "edge_fn": int(row.edge_fn),
                "adjusted_edge_jaccard": round(float(row.adj_edge_jaccard), 4),
                "median_knn_um_learned_cloud": round(cov_learned["median_knn_um"], 4),
            }
            _log(f"  [learned@{thr:g}|{fam.name}] det={n_learned} "
                 f"r={learned_meta[op]['over_detection_ratio_vs_classical']} "
                 f"kept={learned_pred.num_nodes} tp={row.edge_tp} fp={row.edge_fp} "
                 f"fn={row.edge_fn} adj={row.adj_edge_jaccard:.4f} ({time.time()-t1:.1f}s)")

        firing[fam.name] = {
            "lineage": fam.lineage,
            "n_det_classical": n_classical,
            "median_knn_um_classical_cloud": round(cov_classical["median_knn_um"], 4),
            "champion_adj": round(classical_row.adj_edge_jaccard, 4),
            "learned": learned_meta,
        }

    champ_by = {r.name: r.adj_edge_jaccard for r in champ_rows}
    fams = [f.name for f in CV_HOLDOUT]
    lineage_of = {f.name: f.lineage for f in CV_HOLDOUT}.__getitem__

    # Sanity: champion micro_adj should reproduce the registry 0.6760.
    champ_micro = _micro_adj(champ_rows)
    _log(f"champion micro_adj={champ_micro:.4f} (registry 0.6760)")

    # ---- Arm 1: GLOBAL learned operating point (regime-conditioning OFF) ----
    global_rows = [scored[(f, f"learned@{primary_thr:g}")] for f in fams]
    gate_global = _gate(global_rows, champ_rows)

    # Observables for the primary threshold.
    knn_classical = {f: firing[f]["median_knn_um_classical_cloud"] for f in fams}
    knn_learned = {
        f: firing[f]["learned"][f"learned@{primary_thr:g}"]["median_knn_um_learned_cloud"]
        for f in fams}
    ratio = {
        f: firing[f]["learned"][f"learned@{primary_thr:g}"]["over_detection_ratio_vs_classical"]
        for f in fams}

    policies = {}

    # ---- Arm 2: median_knn covariate (SOT-2921), sparse->classical fallback ----
    for cov_name, cov_map in (("median_knn_classical", knn_classical),
                              ("median_knn_learned", knn_learned)):
        assign = {f: assign_regime(cov_map[f], SOT2921_KNN_THRESHOLD, dense_is_low=True)
                  for f in fams}
        rows = [scored[(f, f"learned@{primary_thr:g}")] if assign[f] == "dense"
                else scored[(f, CHAMPION_OP)] for f in fams]
        policies[f"knn_thr{SOT2921_KNN_THRESHOLD}_{cov_name}"] = {
            "covariate": cov_name, "threshold": SOT2921_KNN_THRESHOLD,
            "rule": "dense->learned@primary, sparse->classical fallback",
            "assignment": {f: ("learned" if assign[f] == "dense" else "classical") for f in fams},
            "gate": _gate(rows, champ_rows)}

    # ---- Arm 3: over-detection ratio, r>tau -> classical fallback (fixed principled) ----
    for tau in (1.0, 1.25, 1.5):
        rows = [scored[(f, CHAMPION_OP)] if (ratio[f] is not None and ratio[f] > tau)
                else scored[(f, f"learned@{primary_thr:g}")] for f in fams]
        policies[f"ratio_fixed_tau{tau}"] = {
            "covariate": "over_detection_ratio", "threshold": tau,
            "rule": "r>tau -> classical fallback, else learned@primary",
            "assignment": {f: ("classical" if (ratio[f] is not None and ratio[f] > tau) else "learned") for f in fams},
            "gate": _gate(rows, champ_rows)}

    # ---- Arm 4: leave-one-LINEAGE-out fit (honest leak-free) over each covariate ----
    for cov_name, cov_map, dense_is_low, sparse_op in (
        ("median_knn_classical", knn_classical, True, CHAMPION_OP),
        ("over_detection_ratio", {f: (ratio[f] if ratio[f] is not None else float("nan")) for f in fams}, False, CHAMPION_OP),
    ):
        rows, folds = _lofo_policy_fit(
            fams, lineage_of, cov_map, scored, champ_by,
            dense_op=f"learned@{primary_thr:g}", sparse_op=sparse_op,
            dense_is_low=dense_is_low)
        policies[f"lofo_fit_{cov_name}"] = {
            "covariate": cov_name, "dense_is_low": dense_is_low,
            "rule": "leave-one-LINEAGE-out fit: dense->learned@primary, sparse->classical",
            "folds": folds, "gate": _gate(rows, champ_rows)}

    # ---- Arm 5: threshold-escalation regime (sparse -> more conservative learned thr) ----
    if len(thresholds) > 1:
        conservative = f"learned@{max(thresholds):g}"
        for tau in (1.0, 1.25):
            rows = [scored[(f, conservative)] if (ratio[f] is not None and ratio[f] > tau)
                    else scored[(f, f"learned@{primary_thr:g}")] for f in fams]
            policies[f"ratio_tau{tau}_sparse_{conservative}"] = {
                "covariate": "over_detection_ratio", "threshold": tau,
                "rule": f"r>tau -> {conservative} (more conservative learned), else learned@primary",
                "assignment": {f: (conservative if (ratio[f] is not None and ratio[f] > tau) else f"learned@{primary_thr:g}") for f in fams},
                "gate": _gate(rows, champ_rows)}

    # ---- Arm 6: ORACLE (label-aware upper bound) ----
    oracle_rows, oracle_assign = _oracle_rows(fams, scored, all_ops, champ_by)
    gate_oracle = _gate(oracle_rows, champ_rows)

    # Separation audit of each covariate vs family/lineage.
    def _sep(cov_map):
        by_lin = defaultdict(list)
        for f in fams:
            if not (isinstance(cov_map[f], float) and math.isnan(cov_map[f])):
                by_lin[lineage_of(f)].append(cov_map[f])
        if len(by_lin) != 2:
            return {"separable": None}
        (a, va), (b, vb) = sorted(by_lin.items(), key=lambda kv: np.mean(kv[1]))
        margin = min(vb) - max(va)
        return {"lower_group": a, "higher_group": b, "margin": round(float(margin), 4),
                "separable": bool(margin > 0), "values": {f: cov_map[f] for f in fams}}

    any_leakfree_pass = any(
        p["gate"]["no_regression"] and p["gate"]["micro_adj_delta"] > NOISE
        for k, p in policies.items() if k.startswith("lofo_fit"))
    any_fixed_pass = any(
        p["gate"]["no_regression"] and p["gate"]["micro_adj_delta"] > NOISE
        for k, p in policies.items() if not k.startswith("lofo_fit"))

    payload = {
        "issue": "SOT-3037",
        "axis": ("regime-conditional detection operating point on the SOT-3012 "
                 "learned-detection substrate (x champion classical motion-link) to "
                 "resolve the sole 44b6_0b24845f regression and close 3/4 -> 4/4"),
        "leak_caveat": ("released split_0 weights trained on the labelled train "
                        "videos INCLUDING these 4 CV families -> learned arm is an "
                        "optimistic (train-contaminated) upper bound; true own-trained "
                        "leave-one-LINEAGE-out detector = SOT-3036 0.2749 << champion "
                        "0.676. A 4/4 closure here CANNOT justify promotion."),
        "noise_band": NOISE,
        "primary_thr": primary_thr,
        "det_thresholds": thresholds,
        "champion_micro_adj": round(champ_micro, 4),
        "champion_registry_expected": 0.6760,
        "champion_per_family": {r.name: round(r.adj_edge_jaccard, 4) for r in champ_rows},
        "firing_record": firing,
        "covariate_separation": {
            "median_knn_classical_cloud": _sep(knn_classical),
            "median_knn_learned_cloud": _sep(knn_learned),
            "over_detection_ratio": _sep({f: (ratio[f] if ratio[f] is not None else float("nan")) for f in fams}),
        },
        "arm_global_learned": {"op": f"learned@{primary_thr:g}", "gate": gate_global},
        "regime_conditional_policies": policies,
        "oracle_upper_bound": {"assignment": oracle_assign, "gate": gate_oracle},
        "verdict": {
            "global_closes_4of4": gate_global["no_regression"],
            "any_fixed_principled_policy_closes_4of4_and_improves": bool(any_fixed_pass),
            "any_leakfree_LOFO_policy_closes_4of4_and_improves": bool(any_leakfree_pass),
            "oracle_closes_4of4_and_improves": bool(
                gate_oracle["no_regression"] and gate_oracle["micro_adj_delta"] > NOISE),
        },
        "decision": "REJECT_NO_PROMOTION_champion_byte_frozen",
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")
    _log(f"champion_micro_adj={payload['champion_micro_adj']} "
         f"global_no_reg={gate_global['no_regression']} "
         f"global_delta={gate_global['micro_adj_delta']:+.4f}")
    for k, p in policies.items():
        g = p["gate"]
        _log(f"[{k}] no_reg={g['no_regression']} n_nonreg={g['n_nonregress']}/4 "
             f"delta={g['micro_adj_delta']:+.4f} assign={p.get('assignment', p.get('folds'))}")
    _log(f"[ORACLE] no_reg={gate_oracle['no_regression']} n_nonreg={gate_oracle['n_nonregress']}/4 "
         f"delta={gate_oracle['micro_adj_delta']:+.4f} assign={oracle_assign}")
    _log(f"VERDICT {json.dumps(payload['verdict'])}")
    _log(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
