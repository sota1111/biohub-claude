# SOT-3036 — Own-converged TemporalUNet3D detector, leave-one-LINEAGE-out leak-free CV

**Cycle 9 / path A / direction D1 (main axis).** Parent: SOT-3031.
**Decision: REJECT (champion byte-frozen).** Deliverable achieved: the *true*
leak-free strength of an own-trained, borrowed-weight-free detector is now measured.

## Question

The cycle-8 breakthrough (SOT-3020) confirmed the learned-detection paradigm
*genuinely transfers* to the hidden test — the borrowed-weights probe scored public
**0.81** (vs classical champion public 0.626). But that 0.81 is **train-contaminated**
(the released `split_0` weights were trained on data that includes our CV lineages)
and its true leave-one-LINEAGE-out value was only **0.6217** (SOT-2993). The official
royerlab repo says its released model was *"NOT trained to convergence — expect gains
from training longer."* So the D1 question:

> Train our OWN detector to **convergence**, with **no borrowed weight bytes**, and
> measure the true leak-free `micro_adj`. How far does convergence close the
> 0.6217 → 0.81 gap?

## Method — two variables isolated, everything else = SOT-2993 verbatim

`experiments/sot3036/{train_lineage.py, run_ab_lineage.py}`. Arch `temporal_unet3d`,
masked-sparse loss, sigma/radius/patch, seed 1234, batch 2, lr 1e-3, base 16 — all
byte-identical to SOT-2993's `train_lofo.py`. Two controlled changes only:

1. **Split: leave-one-VIDEO-out → leave-one-LINEAGE-out** (the leak-free discipline
   from SOT-3015 / `eval/leak_audit.py`). 2 folds: hold **all** 44b6 (train on both
   6bba videos) / hold **all** 6bba (train on both 44b6 videos). No video of the
   scored embryo lineage is ever in the training set — the same-lineage sibling leak
   that inflated SOT-2993 is removed.
2. **Convergence:** `converged` arm trains to 8000 steps with a held-training-frame
   **val split + early-stop** (keep best-val checkpoint); `undertrained` arm = 1500
   steps, no early-stop (SOT-2993's under-training, under the *correct* split).

**No borrowed weights:** `_build_arch("temporal_unet3d")` is randomly initialised;
nothing loads any released `.pt`. provenance = own-converged, clean.

### Convergence is real (val loss)

| fold | undertrained best_val | converged best_val (chosen step) |
| --- | --- | --- |
| hold-44b6 (train 6bba, 2090 labels) | 0.0565 (step 1500) | **0.0409** (step 5250, early-stop@7250) |
| hold-6bba (train 44b6, 103 labels)  | 0.0416 (step 1500) | **0.0394** (step 2000, early-stop@4000) |

Longer training lowered val loss on both folds → the "undertrained" premise is
directionally correct.

## Result — leave-one-LINEAGE-out leak-free CV `micro_adj` (committed thr=0.5)

| arm | micro_adj | 44b6_0113de3b | 44b6_0b24845f | 6bba_05b6850b | 6bba_05db0fb1 |
| --- | --- | --- | --- | --- | --- |
| **champion (classical)** | **0.6760** | 0.9078 | 0.6938 | 0.5748 | 0.7477 |
| converged (own, leak-free) | **0.2749** | 0.8711 | 0.5639 | **0.0000** | 0.4163 |
| undertrained (own, leak-free) | 0.2235 | 0.8853 | 0.5928 | **0.0000** | 0.3265 |
| — SOT-2993 leave-one-**VIDEO**-out (leaky, historical) | 0.6217 | — | — | — | — |
| — borrowed weights (contaminated upper bound) | ~0.81 | — | — | — | — |

Both arms **REJECT** (micro Δ vs champion −0.40 / −0.45; 4/4 non-regression fails).
6bba weight share is 95.8%, so the dense 6bba result dominates micro.

## Findings

1. **Convergence helps, but only a little: 0.2235 → 0.2749 (+0.0514).** The gain is
   concentrated on the dense `6bba_05db0fb1` (+0.090), which carries most of the
   micro weight. So training longer is genuinely worth ~+0.05 leak-free — real, but
   an order of magnitude short of the gap.

2. **The true leak-free value is ~0.27, FAR below the leaky 0.6217.** Removing the
   same-lineage sibling from training collapses the number from 0.6217 (video-out)
   to 0.22–0.27 (lineage-out). This is a decisive, quantified confirmation of
   SOT-3015's thesis: **SOT-2993's 0.6217 was inflated by same-lineage leak**, not a
   true leak-free floor.

3. **The binding wall is DENSITY-REGIME generalisation, not convergence.** With only
   two lineages that differ in cell density, each fold's detector must generalise
   *across* the density gap:
   - hold-6bba detector trains ONLY on the **sparse** 44b6 lineage (103 GT labels),
     then is applied to the **dense** 6bba videos → it massively over-detects
     (169k–200k detections vs champion's tens of thousands) → `6bba_05b6850b` links
     to `adj=0.0000` for **both** arms, irrecoverable at thr=0.5.
   - hold-44b6 detector trains on the dense 6bba lineage and holds up much better on
     sparse 44b6 (0.87 / 0.56).
   The sparse→dense direction is the killer, and no amount of convergence fixes a
   detector that never saw the target density regime.

4. **No single global operating point exists on the learned substrate (leak-free).**
   The diagnostic threshold sweep shows the density trade-off directly: at thr=0.7
   the over-detected `6bba_05b6850b` partially recovers (converged 0.53) but the
   sparse `44b6_0113de3b` collapses (0.67→ lower) — the same
   family-mix / single-global-operating-point wall documented across biohub cycles,
   now reproduced under leak-free own-training. This is exactly what D2
   (regime-conditional operating point) targets.

5. **Explains the 0.62→0.81 gap decomposition.** The borrowed-weights 0.81 comes
   overwhelmingly from **training-data coverage of the target density regime**
   (contamination = the weights saw 6bba-like density), NOT from convergence. Own
   converged training over only the opposite-density lineage cannot reach it. The
   leak-free ceiling is bounded by lineage/density diversity of the *legal* training
   data — precisely the constraint D3 (external GT: CTC 3D embryo datasets) exists to
   relax.

## Implication for cycle 9

D1 (converge own detector) is **necessary but nowhere near sufficient**: convergence
buys ~+0.05 leak-free, but the dominant gap is training-data density coverage.
Forward priority shifts to **D3 (external GT to add density diversity so a leak-free
detector sees both regimes)** and **D2 (regime-conditional / per-lineage detection
operating point + classical fallback on the sparse 44b6)** to break the
single-global-operating-point wall. Convergence should be *retained* as a component
(it is a free +0.05) once the training data covers both density regimes.

## Invariants

- Champion `champion/config.json` **byte-unchanged** (sha1 `308afb1…`,
  leak-free micro_adj 0.6760). Nothing promoted; all code is default-off experiment
  scratch under `experiments/sot3036/`.
- No Kaggle submission (submission decision is the parent's only).
- Weights `.pt` gitignored (`experiments/sot3036/.gitignore weights/`); no borrowed
  weight bytes anywhere in the provenance.
- Full numbers: `experiments/sot3036/screen_lineage_ab.json`,
  `train_summary_{converged,undertrained}.json`, `run.log`.
