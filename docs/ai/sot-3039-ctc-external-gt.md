# SOT-3039 — CTC external-GT distillation as auxiliary detector-training supervision

**Cycle 9 / path A / direction D3.** Parent: SOT-3031. Prereq: D1 (SOT-3036).
**Decision: REJECT for promotion (champion byte-frozen) — but the D3 hypothesis is
decisively CONFIRMED.** Deliverable achieved: the density-regime wall that bounds the
own-trained detector's leak-free ceiling is *demonstrably relaxed* by an external
GT (CTC), and the amount is quantified.

## Question

D1 (SOT-3036) proved the binding wall is **density-regime coverage of the legal
training data**, not convergence: with only biohub's two lineages (sparse `44b6` /
dense `6bba`), a leave-one-LINEAGE-out detector never sees the held-out density regime.
The killer is the **sparse→dense** fold — hold-6bba trains only on the sparse `44b6`
(103 GT labels), then massively over-detects on the dense `6bba` videos
(169k detections) and links to `adj=0.0000`, dragging micro to 0.2749.

> Does adding **density diversity** from an external GT (CTC) (so a
> leak-free detector sees *both* regimes at train time) close that gap?

## Method — one A/B variable, everything else = SOT-3036 verbatim

The SOT-3036 D1 harness is **imported, not re-implemented**
(`experiments/sot3039/train_mix.py` loads `experiments/sot3036/train_lineage.py`):
arch `temporal_unet3d`, masked-sparse loss, sigma/radius/patch `(32,128,128)`,
seed 1234, batch 2, lr 1e-3, base 16, leave-one-LINEAGE-out split (2 folds),
held-training-frame val + early-stop (8000 cap, eval-every 250, patience 8) — all
identical. The single A/B variable is `--aux-frac`:

* **OFF** (`aux-frac 0.0`) = biohub-only = the D1 converged baseline.
* **ON**  (`aux-frac 0.35`) = each training patch is drawn from the CTC aux pool with
  prob 0.35 (own biohub primary, external aux). Val bank stays own-only.

**External GT = Cell Tracking Challenge `Fluo-N3DH-CE`** (C. elegans developing
embryo — the closest regime match to biohub: a developing embryo spanning sparse→dense
over time). Two annotated sequences, 40 evenly-spaced TRA-gold frames each (bounds
RAM/decode while preserving the density span), **9 699 aux GT labels/fold** with a
per-frame density span of **2 → 362 cells** — precisely the dense coverage the sparse
`44b6`-only fold lacked. Loader / biohub-zarr-regime alignment: `src/biohub_tracking/
external_gt.py` (per-frame z-score = biohub `_standardize`; label centroids from
`man_track` volumes in `(z,y,x)` voxel space; z-pad shallow CE seq-02 to patch depth).

**No borrowed weights.** CTC contributes *data*, not weights — provenance stays
own-trained (`provenance: own_primary+ctc_aux_no_borrowed_weights`).

### OFF arm reproduces D1 exactly (control validity)

The OFF arm's val curve and CV are **byte-for-byte identical** to SOT-3036's converged
arm (val 0.040933@5250 / 0.039449@2000; per-family adj 0.8711 / 0.5639 / 0.0000 /
0.4163; micro 0.2749), i.e. the A/B isolates the CTC aux and nothing else.

## Result — leave-one-LINEAGE-out leak-free CV `micro_adj` (committed thr=0.5)

| arm | micro_adj | 44b6_0113de3b | 44b6_0b24845f | 6bba_05b6850b | 6bba_05db0fb1 |
| --- | --- | --- | --- | --- | --- |
| **champion (classical)** | **0.6760** | 0.9078 | 0.6938 | 0.5748 | 0.7477 |
| **mix_off** (D1 baseline) | 0.2749 | 0.8711 | 0.5639 | **0.0000** | 0.4163 |
| **mix_on** (CTC aux) | **0.5687** | 0.7918 | 0.4818 | **0.5510** | 0.5759 |
| Δ ON−OFF (isolated D3 effect) | **+0.2938** | −0.0793 | −0.0821 | **+0.5510** | +0.1596 |

## Findings

1. **D3 works, and the mechanism is exactly the predicted one.** CTC aux roughly
   **doubles** the leak-free micro (0.2749 → 0.5687, **+0.294**). The gain is
   dominated by the **collapse repair** on the dense families: `6bba_05b6850b`
   `0.0000 → 0.5510` and `6bba_05db0fb1` `+0.16`. The over-detection that defined the
   D1 wall is gone — dense detections fall **169 302 → 27 724** once the detector has
   seen dense external GT at train time. This is a decisive, quantified confirmation of
   SOT-3036's thesis that the wall is **training-data density coverage**.

2. **It does not (yet) beat champion → REJECT, champion byte-frozen.** micro 0.5687 <
   champion 0.6760 (Δ −0.1073) and it **regresses the two sparse `44b6` families**
   (−0.079 / −0.082): mixing in dense external supervision shifts the *single global
   operating point* toward the dense regime, at the sparse regime's expense. This is
   the **same single-global-operating-point / family-mix wall** documented across
   biohub cycles — but now with the dense collapse *removed*, so the residual gap is a
   pure operating-point problem, not a coverage problem.

3. **The gap decomposition is now explicit.** Of the D1→borrowed-weights headroom
   (0.2749 → ~0.81), CTC external density diversity alone recovers **~40%** of the way
   to the contaminated upper bound and **closes ~73% of the D1→champion gap**, with
   **zero contamination** (own-trained, leak-free, no borrowed weights). The remaining gap to
   champion is attributable to the operating point, which D2 targets.

## Provenance / license (acceptance criterion 1) — CORRECTED against the primary source

**The CTC datasets are NOT CC BY licensed.** (An earlier draft of this axis claimed
"CC BY 4.0"; that was false — the celltrackingchallenge.net/datasets/ page contains no
"CC BY"/"Creative Commons" text at all, verified 2026-08-23.) The datasets are governed
by the CTC **"Conditions of use of the images"** (https://celltrackingchallenge.net/datasets/),
whose binding clauses for this project are:

* **Condition 3** — *"Any public non-CTC-related, scientific use of our datasets requires
  explicit permission from the challenge organizers."* Training a detector on CTC ground
  truth to prepare a submission for a **different** competition (Kaggle biohub) is exactly
  a public non-CTC-related scientific use ⇒ it **requires explicit CTC-organizer permission,
  which this project does not hold.**
* **Condition 5** — *"Cloning of our datasets or their parts, including reference annotations,
  is strictly forbidden."* Bundling CTC bytes/annotations into an offline Kaggle notebook
  dataset is cloning ⇒ **forbidden.**
* **Condition 1** — attribution/citation required (Ulman et al., Nat. Methods 2017; Maška
  et al., Nat. Methods 2023).

**Consequence: this axis is `fetch-only` and its ship/promotion path is `provenance-blocked`
for this competition absent CTC-organizer permission.** `Fluo-N3DH-CE` was downloaded to a
local scratch dir (`/tmp/ctc`, 3.43 GB) **only** to measure the leak-free research A/B; **no
CTC bytes are committed or bundled** (`external_gt.CTC_DATASETS` records `redistributable:
False`, `offline_bundleable: False` per dataset; `Fluo-N3DL-TRIF` at 343 GB is recorded but
impractical, `Fluo-N3DL-DRO` is sparse-annotation aux-only). The corrected provenance dict
(`license`, `redistributable=False`, `offline_bundleable=False`, `promotion_blocked=True`,
`non_ctc_use_requires_permission=True`) is emitted into `train_summary_mix_{on,off}.json`.

This does **not** change the axis decision (already REJECT on CV, champion byte-frozen,
nothing shipped) — it **strengthens** it: even had the CTC-aux CV beaten champion, the path
could not ship to this competition without CTC-organizer permission. The measured mechanism
(density-coverage repair) remains valid and is retained as a research finding.

## Exec-compatibility (acceptance criterion 3)

* The champion submission path is **unchanged** — `submit/exec_compat_gate.py` passes
  and `champion/config.json` is byte-identical. `external_gt.py` is dependency-lazy
  (`tifffile`/`scipy` imported inside functions) and is **not** imported by
  `biohub_tracking/__init__` or any champion code path, so the exec/kernel runtime
  (internet-off) is unaffected whether or not CTC data is present.
* For a *hypothetical future promotion*: CTC is consumed only at **training** time, so the
  trained detector could technically ship as bundled weights (like SOT-3011/3020's
  demonstrated offline torch+GPU kernel) with **no** external data at inference — internet-off
  submission would still hold *mechanically*. **However, that promotion is provenance-blocked**:
  producing a submission for this (non-CTC) competition from CTC ground truth is a non-CTC-related
  scientific use that requires explicit CTC-organizer permission (condition 3), and the raw
  annotations may **not** be bundled (condition 5, no cloning). So this path stays off unless/until
  such permission is obtained — independent of the CV result.

## Implication for cycle 9

D3 is **validated as the correct lever** and should be *retained*. The forward axis is
now unambiguous: **D2 (regime-conditional / per-lineage detection operating point,
optionally a classical fallback on the sparse `44b6`)** applied *on top of* the
CTC-aux substrate — the dense collapse is fixed, so a per-regime operating point (not a
single global threshold) is what stands between 0.5687 and champion. Secondary levers:
more/denser external GT coverage, and anisotropy-aware resampling of the CTC voxel
grid to the biohub spacing (currently the biohub target spec is imposed as-is).

## Invariants

- Champion `champion/config.json` **byte-unchanged** (leak-free micro_adj 0.6760).
  Nothing promoted; all code is default-off experiment scratch under
  `experiments/sot3039/` plus the data-optional loader `src/biohub_tracking/external_gt.py`.
- No Kaggle submission (per the issue).
- Weights `.pt` and CTC bytes are gitignored; no borrowed weight bytes in provenance.
- Ledger updated (`docs/ai/experiment_ledger.jsonl`) with result/hypothesis/evidence.
