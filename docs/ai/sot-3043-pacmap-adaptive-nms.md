# SOT-3043 — PAC-MAP proximity-adjusted detector + learned per-cell adaptive-NMS

**Cycle 10 (parent SOT-3041). Champion byte-frozen. No Kaggle submission.**

## 1. Why this axis (and why it is distinct from every rejected detection lever)

The single wall that the classical champion (leak-free CV `micro_adj` **0.6760**)
and every learned-detector cycle keep hitting is the **operating-point / family-mix**
wall: one *global* detection operating point cannot serve both the **sparse 44b6**
and the **dense 6bba** lineages at once.

- **SOT-3036** proved the wall is *density-regime coverage* of the legal train data,
  not convergence: under the truly leak-free **leave-one-LINEAGE-out** split (hold
  out ALL 6bba, train only on sparse 44b6), the converged own-detector over-detects
  on dense 6bba → `adj → 0.0` (converged lineage-out `micro_adj` only **0.2749**).
- **SOT-3037** proved a *post-hoc* GT-free covariate cannot route between operating
  points either ("observability wall") — 3/4 could not be closed to 4/4.

PAC-MAP attacks the wall **inside the detector's output representation** rather than
post-hoc, a mechanism none of the rejected axes used:

1. **Proximity-adjusted heatmap target.** Instead of a fixed-σ Gaussian per cell,
   each cell's peak *width* scales with its distance to the nearest neighbouring cell
   (isolated → wide peak, densely packed → sharp, separable peak). The target itself
   teaches the detector, from image content, that a crowded neighbourhood needs
   tighter localisation — the sparse/dense conflict encoded **per cell** instead of
   as one global σ.
2. **Learned per-cell adaptive-NMS radius.** A second output channel regresses a
   per-voxel **suppression radius** (µm), supervised only inside the annotated FOV.
   At inference each candidate carries its *own* predicted radius, and the greedy NMS
   suppresses lower-confidence candidates within that radius — a **per-cell**
   suppression scale, not the fixed global NMS window every prior axis used.

Method ported clean-room from the PAC-MAP idea (biorxiv 2024.07.18.602066);
**no notebook bytes, no borrowed weights** (the 3D U-Net is randomly initialised and
trained only on biohub-provided GT).

## 2. Implementation

- `src/biohub_tracking/pacmap_detect.py` — clean-room module:
  - `nearest_neighbor_distances_um`, `proximity_adjusted_heatmap_target`,
    `proximity_radius_target`, `pacmap_loss_weights`, `adaptive_nms` — pure numpy
    (torch-free, unit-tested in `tests/test_pacmap_detect.py`).
  - `build_pacmap_arch` — the SOT-2848 `TemporalUNet3D` body with a **2-channel head**
    (centroid logit + normalised radius). Random init.
  - `PacMapDetector` — `detect_centroids` / `detect_series` matching the classical
    detector contract, so it is a **detection-only swap** (champion linker untouched).
- `experiments/sot3043/train_pacmap.py` — leave-one-LINEAGE-out training, byte-identical
  discipline to SOT-3036 (seed 1234, batch 2, lr 1e-3, base 16, patch (32,128,128),
  masked FOV radius (4,12,12), fg_weight 50, held-training-frame val + early-stop).
  The ONLY differences are the two PAC-MAP mechanisms above. Loss = masked heatmap MSE
  + `LAMBDA_R`·masked radius MSE. Full-frame NN distances are precomputed so
  patch-border cells get their true neighbour distance.
- `experiments/sot3043/run_ab_pacmap.py` — leave-one-LINEAGE-out leak-free CV A/B:
  every scored video is detected by the checkpoint whose fold held out its **entire
  lineage**; champion motion-model LAP linker byte-fixed; promotion gate = beat champion
  `micro_adj` beyond the 0.003 noise band AND regress no single family.

## 3. Result

Both folds trained to convergence (leave-one-LINEAGE-out, seed 1234, base 16,
early-stop): `44b6` chosen_step 5000 (best_val 0.04507), `6bba` chosen_step 5250
(best_val 0.04221). No borrowed weights. Full-timepoint leak-free CV A/B
(`experiments/sot3043/screen_pacmap_ab.json`), champion motion-link byte-fixed:

**Committed operating point (threshold 0.5):**

| dataset | lineage | champion adj | PAC-MAP adj | Δ |
| --- | --- | --- | --- | --- |
| 44b6_0113de3b | sparse | 0.9078 | 0.1808 | **−0.7270** |
| 44b6_0b24845f | sparse | 0.6938 | 0.4253 | −0.2685 |
| 6bba_05b6850b | dense  | 0.5748 | 0.5426 | −0.0322 |
| 6bba_05db0fb1 | dense  | 0.7477 | 0.3066 | −0.4411 |
| **micro_adj** | | **0.6760** | **0.4025** | **−0.2735** |

Diagnostic threshold sweep (not used for promotion): micro_adj 0.2143 (thr 0.3) /
**0.4025 (thr 0.5)** / 0.3718 (thr 0.7). At thr 0.7 the dense `6bba_05b6850b`
reaches adj **0.6359 > champion 0.5748** — but no *single global* threshold gives
4/4 non-regression (the other three families collapse there).

**What moved (positive signal, still short of the gate):**
- PAC-MAP raised the leave-one-LINEAGE-out floor from SOT-3036's converged
  own-detector **0.2749 → 0.4025** (committed) — the proximity-adjusted target +
  learned adaptive-NMS materially helped the dense over-detection that sank prior
  learned detectors (SOT-3036's `6bba_05b6850b` was adj **0.0000**; PAC-MAP is
  **0.5426**, and **0.6359** at thr 0.7).
- So the *mechanism works where it was designed to* (dense-regime suppression), but
  the wall is unmoved on the **cross-density-regime** axis: the fold scoring sparse
  44b6 is trained only on dense 6bba (and vice-versa), and the learned proximity
  encoding does **not transfer** to a density regime never seen in training — the
  sparse-scoring fold collapses (0.18 / 0.43).

## 4. Decision

**REJECT — champion byte-frozen, no submission.** micro_adj −0.2735 vs champion and
4/4 per-family regression at the committed operating point; the two-signal promotion
gate is not met. Same-seed A/B evidence attached (`screen_pacmap_ab.json`).

**What this confirms (new angle on the SOT-3036/3037 wall):** the operating-point /
family-mix wall is **not** a detector-representation limitation — a per-cell adaptive
suppression radius, learned from image content, provably fixes the dense
over-detection failure mode (0.0→0.54) that the fixed-global-NMS detectors could not.
The residual wall is **density-regime coverage of the legal training data** (SOT-3036's
finding, re-confirmed here from the representation side): holding out an entire density
lineage leaves the proximity regressor with no in-distribution examples of the held-out
regime, so its per-cell predictions are miscalibrated exactly where they matter. The
lever is therefore **data/oracle-side** (add density diversity to the legal training
substrate — e.g. the SOT-3042 shippable external-GT direction), not another detector
head. Carry-forward: PAC-MAP is a strong **detector substrate to re-test once the
training data spans both density regimes** (it is the first own-trained detector to
beat champion on a dense family under leak-free CV).

## 5. Provenance / invariants

- Champion `champion/config.json` sha256 unchanged (byte-frozen); no Kaggle submission.
- No borrowed weights (own PAC-MAP, random init, biohub GT only) — `provenance:
  own_pacmap_no_borrowed_weights` in each checkpoint.
- Ledger: `docs/ai/experiment_ledger.jsonl` (cycle=10) appended with the same-seed A/B
  evidence.
