# Paper vs our results

All "ours" numbers come from `python run_all.py` (raw data → every table), run from scratch
on 2026-12-13. Nothing was tuned towards the paper. Research prototype. Not a medical diagnosis.

Differences of a few hundredths are expected: different library versions (scikit-learn 1.10,
XGBoost 3.4, TensorFlow 2.22), different random streams for bootstrap and network initialisation,
and on 70 hold-out patients one patient = 0.014 accuracy. The paper PDF was not available, so
details it may specify beyond CLAUDE.md (see ASSUMPTIONS.md) could also explain gaps.

## Table 2: 5x5 CV (development, 279)
| Model | Paper acc / AUC | Ours acc / AUC | Diff acc / AUC | Likely reason |
|---|---|---|---|---|
| DNN | 0.80 / 0.87 | 0.824 / 0.879 | +0.024 / +0.009 | network init and early-stopping split randomness; SD 0.048 |
| RF | 0.88 / 0.94 | 0.866 / 0.941 | −0.014 / +0.001 | within 1 SD (0.041) |
| SVM | 0.82 / 0.89 | 0.820 / 0.886 | 0.000 / −0.004 | CalibratedClassifierCV instead of SVC(probability=True) |
| XGBoost | 0.90 / 0.96 | 0.896 / 0.959 | −0.004 / −0.001 | rounding |

## Table 3: hold-out (70)
| Model | Paper acc / AUC | Ours acc / AUC | Diff acc / AUC | Likely reason |
|---|---|---|---|---|
| DNN | 0.771 / 0.873 | 0.800 / 0.911 | +0.029 / +0.038 | 2 more patients correct; DNN is the most seed-sensitive model |
| RF | 0.900 / 0.943 | 0.914 / 0.943 | +0.014 / 0.000 | 1 patient |
| SVM | 0.786 / 0.885 | 0.786 / 0.885 | 0 / 0 | identical |
| XGBoost | 0.929 / 0.966 | 0.914 / 0.970 | −0.015 / +0.004 | 1 malignant patient predicted benign (FN 5 vs 4) |

XGBoost details (paper → ours): precision 0.968 → 0.967, recall 0.882 → 0.853,
specificity 0.972 → 0.972, F1 0.923 → 0.906. Confusion TP/FN/FP/TN 30/4/1/35 → 29/5/1/35.
The paper's precision 0.968 = 30/31, consistent with its confusion matrix.

## SHAP, mean |SHAP| (log-odds, hold-out)
| Feature | Paper | Ours | Diff |
|---|---|---|---|
| HE4 | 1.89 | 1.912 | +0.022 |
| NEU | 1.38 | 1.408 | +0.028 |
| CEA | 0.46 | 0.453 | −0.007 |
| CA125 | 0.36 | 0.411 | +0.051 |
| GLO | 0.32 | 0.291 | −0.029 |
| AFP | 0.31 | 0.377 | +0.067 |
Same top-6 features; AFP and GLO swap places. Likely reason: XGBoost version and subsampling stream.

NEU missing: benign 50.0% / malignant 1.2% (paper) → 50.0% / 1.2% (ours). Identical (pure data count).

## Uncertainty ensemble (hold-out)
| Quantity | Paper | Ours | Diff | Likely reason |
|---|---|---|---|---|
| Accuracy | 0.914 | 0.900 | −0.014 | 1 patient |
| Sensitivity | 0.853 | 0.824 | −0.029 | 1 malignant patient |
| Specificity | 0.972 | 0.972 | 0 | |
| AUC | 0.970 | 0.966 | −0.004 | |
| tau | 0.50 | 0.50 | 0 | |
| s_max | 0.217 | 0.194 | −0.023 | bootstrap resampling stream differs; s_max is a 90th percentile of 279 values |
| Flagged | 4/70 | 6/70 | +2 | follows from the lower s_max |

## Label audit (development)
Paper: 8 flagged, IDs 10, 23, 27, 84, 104, 127, 146, 200.
Ours: 8 flagged, IDs 10, 23, 27, 84, 127, 146, 162, 200. 7 of 8 the same.
ID 104 scores 0.107 (just above 0.10) and ID 162 scores 0.064 for us: both are near the cut-off,
so a small change in the model flips them.

## Noise test, XGBoost hold-out AUC
| Flipped | Paper | Ours (mean ± SD) | Diff |
|---|---|---|---|
| 0% | 0.964 | 0.970 ± 0.000 | +0.006 |
| 5% | 0.952 | 0.954 ± 0.006 | +0.002 |
| 10% | 0.944 | 0.938 ± 0.020 | −0.006 |
| 20% | 0.899 | 0.919 ± 0.021 | +0.020 |
| 30% | 0.820 | 0.831 ± 0.068 | +0.011 |
Note: the paper's 0% AUC (0.964) differs from its own hold-out XGBoost AUC (0.966), so its noise
test probably used a slightly different model or seed. Ours equals our hold-out table (0.970).

## Bugs found during the comparison
None. No code was changed to close a gap.

## Main DNN (extension, not in the paper), added 2026-12-21
Development CV (5x5, 279 patients) chose "paper DNN + log markers + 5 seeds" by AUC:

| DNN variant | CV acc | CV AUC |
|---|---|---|
| paper DNN | 0.824 ± 0.048 | 0.879 ± 0.050 |
| + log markers | 0.832 ± 0.046 | 0.892 ± 0.045 |
| 5 seeds averaged | 0.822 ± 0.045 | 0.885 ± 0.046 |
| **log markers + 5 seeds (main)** | **0.845 ± 0.049** | **0.901 ± 0.044** |

Hold-out, scored once after the choice: paper DNN acc 0.800 / AUC 0.911; main DNN acc 0.857
(0.771-0.943) / AUC 0.926 (0.851-0.978), TP 28 FN 6 FP 4 TN 32. XGBoost stays higher (0.914 / 0.970),
as in the paper; with n = 70 the intervals overlap. With the paper's deferral rule on the XGBoost
ensemble plus a DNN/ensemble disagreement rule: 10/70 deferred, 56/60 correct on the rest.
Files: `improve_dnn_*.csv`, `table_main_dnn_holdout.csv`, `main_dnn_decisions.csv`.
