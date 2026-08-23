# SOT-3037 — regime-conditional detection operating point on the learned substrate

**Result: REJECT (no promotion). Champion byte-frozen (`sha256 f2b1076…6522fc`). No Kaggle submission.**
Cycle-4 child of SOT-3031. Builds directly on SOT-3012.

## Goal
Close the last remaining wall of the 4/4 leak-free non-regression gate. SOT-3012 showed
the royerlab released-weights **learned-detection substrate** × the **champion classical
ARGUS motion-link** improves 3/4 CV families but regresses exactly one — the sparse
`44b6_0b24845f` (best thr=0.999: **−0.0201**). Hypothesis: this is a *single global
operating point* failure, and a **GT-free observable** can route that one sequence to a
recall-preserving operating point (classical fallback or a more conservative threshold)
while the three gainers keep the learned detector, closing 3/4 → 4/4.

## Method
Same-seed, single-run A/B (`experiments/sot3037/run_ab.py` → `screen_regime_ab.json`).
One detection pass per family gives both the champion score and the GT-free covariate; the
learned detector is run at thr∈{0.999, 0.9999}; both arms are scored by the identical
leak-free CV harness (`biohub_tracking.eval.cv`). Champion micro_adj reproduced **0.6760**
exactly (harness fidelity). Firing-recorded single-lever ablation over every candidate
observable, plus a label-aware oracle upper bound.

## Findings

**Global learned@0.999 = 3/4** (per-family Δadj):

| family | champion | learned@0.999 | Δ |
| --- | --- | --- | --- |
| 44b6_0113de3b | 0.9078 | 0.9672 | **+0.0595** |
| 44b6_0b24845f | 0.6938 | 0.6737 | **−0.0201** ← sole regressor |
| 6bba_05b6850b | 0.5748 | 0.8661 | **+0.2913** |
| 6bba_05db0fb1 | 0.7477 | 0.8067 | **+0.0590** |

**Every GT-free covariate is non-separable** (lineage margin < 0 — no single threshold
isolates the regressor):

| covariate | 44b6_0113 | 44b6_0b24 | 6bba_05b6 | 6bba_05db | margin |
| --- | --- | --- | --- | --- | --- |
| median_knn_um (classical cloud) | 8.541 | 8.454 | 9.493 | 7.452 | −1.039 |
| median_knn_um (learned cloud) | 8.900 | 8.751 | 11.491 | 7.447 | −1.454 |
| over-detection ratio r = n_learned/n_classical | 0.759 | **0.502** | **0.483** | 0.902 | −0.276 |

The regressor `44b6_0b24845f` (r=0.502) sits *below* the biggest gainer `6bba_05b6850b`
(r=0.483), and its `median_knn_um` (8.45) is interleaved between the two 6bba values — so no
observable puts it apart from the improvers.

**No fixed-principled policy and no leave-one-LINEAGE-out fit closes 4/4** (all ≤3/4):
- `median_knn` @ SOT-2921 threshold 9.017 → routes the **biggest gainer** `6bba_05b6850b`
  to classical fallback (wrong side) and leaves the regressor on learned → 3/4.
- over-detection ratio, fixed τ∈{1.0, 1.25, 1.5} → all-learned → 3/4.
- leave-one-LINEAGE-out fit → on the 44b6-held-out fold the dense-only (6bba) training has
  no regressor to teach the rule, so the fit degenerates to all-learned → the held-out
  `44b6_0b24845f` regresses → 3/4.
- threshold-escalation for the sparse regime is a **cliff**: `44b6_0b24845f` collapses at
  thr=0.9999 (det 21119 → 372, adj 0.6737 → **0.0000**), so "more conservative threshold"
  is not a viable sparse-regime operating point.

**The label-aware ORACLE closes 4/4** at micro_adj **+0.1557** (route `44b6_0b24845f` →
classical, all others → learned). ⇒ **the wall is an observability limit, not a
policy-representation limit**: a perfect router would win, but the regressor is
indistinguishable from the improvers on every GT-free covariate — it even diverges from its
own same-lineage sibling `44b6_0113de3b` (+0.0595).

## Conclusion & next axis
Density-regime covariates (`median_knn`, over-detection ratio) cannot break the family-mix
wall on the learned substrate. Breaking it needs a *different* GT-free signal — a
**per-sequence detection-quality estimate** (direct FP/miss estimation per sequence), not a
density covariate. Independently, the released weights are train-contaminated (true
own-trained leave-one-LINEAGE-out detector = SOT-3036 **0.2749 ≪ 0.676**), so even a 4/4
closure on this substrate could not justify promotion. Champion stays byte-frozen.

## Artifacts
- `experiments/sot3037/run_ab.py` — the A/B harness (GPU `.venv`).
- `experiments/sot3037/screen_regime_ab.json` — full firing record + all policy gates + oracle.
- `experiments/sot3037/ab.log` — run log.
- `experiments/sot3037/exec_compat.json` — champion/submission path unmodified.
- `tests/test_sot3037_regime_op.py` — torch-free CI (10 tests: artifact + pure policy logic).
- ledger: `docs/ai/experiment_ledger.jsonl` (SOT-3037, result=rejected).
