"""SOT-3037 — pin the regime-conditional detection-operating-point finding
(torch-free CI).

Two layers, both without torch / competition data:

1. **Artifact layer** — reads the committed A/B artifact and re-derives the 4/4
   non-regression gate independently, asserting the recorded verdict: the global
   learned operating point is 3/4 (sole 44b6_0b24845f regression); NO GT-free
   covariate is separable and NO fixed / leave-one-LINEAGE-out policy closes 4/4;
   the label-aware ORACLE does close 4/4 — i.e. the wall is an *observability*
   limit, not a policy-representation one. Champion micro_adj stays 0.6760.

2. **Logic layer** — exercises the pure policy machinery (`_gate`,
   `_lofo_policy_fit`, `_oracle_rows`, `_threshold_candidates`) from the harness on
   a tiny synthetic scored grid, so the leak-free-fit + oracle logic is covered
   deterministically without the GPU inference that produced the artifact.

The heavy inference lives in ``experiments/sot3037/run_ab.py`` (GPU .venv).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
ART = REPO / "experiments/sot3037/screen_regime_ab.json"
sys.path.insert(0, str(REPO / "experiments/sot3037"))

import run_ab  # noqa: E402  (torch imported lazily inside main(), not on import)

NOISE = 0.003


# --------------------------------------------------------------------------- #
#  Artifact layer                                                             #
# --------------------------------------------------------------------------- #
def _load() -> dict:
    assert ART.is_file(), f"missing A/B artifact {ART}"
    return json.loads(ART.read_text())


def _rederive_no_regression(per_family_adj, champ_per_family) -> tuple[bool, int]:
    ok = {n: per_family_adj[n] >= champ_per_family[n] - 1e-9 for n in champ_per_family}
    return all(ok.values()), sum(ok.values())


def test_champion_fidelity_and_byte_freeze_note():
    d = _load()
    # The classical champion arm reproduces the frozen registry micro_adj exactly.
    assert abs(d["champion_micro_adj"] - 0.6760) < 1e-4
    assert d["champion_per_family"]["44b6_0b24845f"] == 0.6938
    assert d["decision"] == "REJECT_NO_PROMOTION_champion_byte_frozen"


def test_global_learned_op_regresses_only_the_sparse_44b6():
    d = _load()
    g = d["arm_global_learned"]["gate"]
    champ = d["champion_per_family"]
    no_reg, n = _rederive_no_regression(g["per_family_adj"], champ)
    assert no_reg is False and n == 3, "global op must be 3/4 with the sole regressor"
    deltas = g["per_family_delta"]
    assert deltas["44b6_0b24845f"] < 0, "44b6_0b24845f is the regressor"
    assert all(deltas[n] > 0 for n in deltas if n != "44b6_0b24845f")


def test_no_gtfree_covariate_separates_the_regressor():
    d = _load()
    # Every observable covariate interleaves the two lineages (margin < 0), so no
    # single threshold can route the regressor apart from the improvers.
    for name, sep in d["covariate_separation"].items():
        assert sep["separable"] is False, f"{name} unexpectedly separable"


def test_no_gtfree_policy_closes_4of4_but_oracle_does():
    d = _load()
    v = d["verdict"]
    assert v["global_closes_4of4"] is False
    assert v["any_fixed_principled_policy_closes_4of4_and_improves"] is False
    assert v["any_leakfree_LOFO_policy_closes_4of4_and_improves"] is False
    # Observability limit, not policy limit: a perfect (label-aware) router closes it.
    assert v["oracle_closes_4of4_and_improves"] is True
    og = d["oracle_upper_bound"]["gate"]
    no_reg, n = _rederive_no_regression(og["per_family_adj"], d["champion_per_family"])
    assert no_reg and n == 4 and og["micro_adj_delta"] > NOISE
    # The oracle's only non-learned route is the sparse regressor -> classical.
    assert d["oracle_upper_bound"]["assignment"]["44b6_0b24845f"] == "classical"


def test_every_recorded_policy_gate_is_at_most_3of4():
    d = _load()
    for name, pol in d["regime_conditional_policies"].items():
        assert pol["gate"]["n_nonregress"] <= 3, f"{name} unexpectedly closed 4/4"


# --------------------------------------------------------------------------- #
#  Logic layer — pure policy machinery on a synthetic scored grid              #
# --------------------------------------------------------------------------- #
def _row(name, adj, weight=100):
    # Minimal FamilyResult stand-in for the pure aggregation/gate helpers.
    return SimpleNamespace(name=name, adj_edge_jaccard=float(adj), weight=weight)


def _grid():
    """4 families, ops {classical, learned}. learned improves 3 and regresses one
    (fam_R). A covariate that is separable (fam_R uniquely high) SHOULD let a
    threshold route fam_R -> classical; the artifact's real covariates do not."""
    fams = ["a", "b", "c", "R"]
    lineage = {"a": "L1", "b": "L1", "c": "L2", "R": "L2"}
    champ = {"a": 0.90, "b": 0.60, "c": 0.55, "R": 0.70}
    learned = {"a": 0.96, "b": 0.86, "c": 0.81, "R": 0.68}  # R regresses
    scored = {}
    for f in fams:
        scored[(f, run_ab.CHAMPION_OP)] = _row(f, champ[f])
        scored[(f, "learned@0.999")] = _row(f, learned[f])
    return fams, lineage, champ, scored


def test_gate_flags_single_family_regression():
    fams, lineage, champ, scored = _grid()
    champ_rows = [scored[(f, run_ab.CHAMPION_OP)] for f in fams]
    all_learned = [scored[(f, "learned@0.999")] for f in fams]
    g = run_ab._gate(all_learned, champ_rows)
    assert g["no_regression"] is False and g["n_nonregress"] == 3


def test_oracle_routes_regressor_to_classical_and_closes_4of4():
    fams, lineage, champ, scored = _grid()
    champ_rows = [scored[(f, run_ab.CHAMPION_OP)] for f in fams]
    rows, assign = run_ab._oracle_rows(fams, scored, [run_ab.CHAMPION_OP, "learned@0.999"], champ)
    g = run_ab._gate(rows, champ_rows)
    assert g["no_regression"] and g["n_nonregress"] == 4
    assert assign["R"] == run_ab.CHAMPION_OP  # regressor falls back to classical
    assert all(assign[f] == "learned@0.999" for f in ("a", "b", "c"))


def test_lofo_confined_regressor_cannot_be_learned():
    # The REAL structure: the regressor R is confined to lineage L2, so on the fold
    # that holds out L2 the training lineage L1 has NO regressor to teach the rule,
    # and the fit picks all-learned -> held-out R regresses. Even a perfectly
    # separable covariate cannot rescue a lineage-confined regressor under
    # leave-one-LINEAGE-out. This is exactly why the artifact's LOFO arm is 3/4.
    fams, lineage, champ, scored = _grid()
    covariate = {"a": 0.1, "b": 0.2, "c": 0.3, "R": 0.9}  # R separable & high
    champ_rows = [scored[(f, run_ab.CHAMPION_OP)] for f in fams]
    rows, _folds = run_ab._lofo_policy_fit(
        fams, lineage.__getitem__, covariate, scored, champ,
        dense_op="learned@0.999", sparse_op=run_ab.CHAMPION_OP, dense_is_low=True)
    g = run_ab._gate(rows, champ_rows)
    assert g["n_nonregress"] == 3 and g["no_regression"] is False


def test_lofo_recovers_4of4_when_each_lineage_teaches_the_rule():
    # When a separable regressor exists in BOTH lineages, each fold's training
    # lineage carries a teaching example, so leave-one-LINEAGE-out learns
    # "high covariate -> classical" and reaches 4/4 — proving the machinery works
    # and isolating the artifact's failure to the covariate/observability, not the
    # fit logic.
    fams = ["a", "R1", "c", "R2"]
    lineage = {"a": "L1", "R1": "L1", "c": "L2", "R2": "L2"}
    champ = {"a": 0.90, "R1": 0.70, "c": 0.55, "R2": 0.65}
    learned = {"a": 0.96, "R1": 0.68, "c": 0.81, "R2": 0.63}  # both R* regress
    covariate = {"a": 0.10, "R1": 0.80, "c": 0.20, "R2": 0.90}  # regressors high
    scored = {}
    for f in fams:
        scored[(f, run_ab.CHAMPION_OP)] = _row(f, champ[f])
        scored[(f, "learned@0.999")] = _row(f, learned[f])
    champ_rows = [scored[(f, run_ab.CHAMPION_OP)] for f in fams]
    rows, _folds = run_ab._lofo_policy_fit(
        fams, lineage.__getitem__, covariate, scored, champ,
        dense_op="learned@0.999", sparse_op=run_ab.CHAMPION_OP, dense_is_low=True)
    g = run_ab._gate(rows, champ_rows)
    assert g["n_nonregress"] == 4 and g["no_regression"]


def test_threshold_candidates_include_degenerate_edges():
    c = run_ab._threshold_candidates([0.2, 0.5, 0.5, 0.9])
    assert c[0] == float("-inf") and c[-1] == float("inf")
    assert any(0.2 < m < 0.9 for m in c[1:-1])  # at least one interior midpoint
