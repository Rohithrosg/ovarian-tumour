# Where each part of the IEEE paper lives in this project

Paper: "Explainable and Uncertainty-Aware Machine Learning for Ovarian Tumour Classification
from Clinical Data". Research prototype. Not a medical diagnosis.
Run `python run_all.py` to rebuild every table and figure from the raw data.

| Paper | Content | Code | Output |
|---|---|---|---|
| III-A, Table I | Dataset, 349 patients, 48 features, split 279/70 | `src/data.py` | `data/processed/clean.csv`, `split.json` |
| III-B | Censored values, split, imputation, scaling on training folds only | `src/data.py`, `src/models.py` | |
| III-C, eq. 1-13 | DNN, RF, SVM, XGBoost | `src/models.py` | `models/` |
| III-D, Table II | 5x5 repeated CV, mean ± SD | `src/evaluate.py` | `results/tables/table2_cv.csv` |
| III-D, Table III, Fig. 2 | Hold-out, bootstrap 95% CI, ROC | `src/evaluate.py` | `table3_holdout.csv`, `fig2_roc.png` |
| III-E, IV-C, Fig. 3-4 | SHAP summary and waterfall | `src/explain.py` | `shap_mean_abs.csv`, `fig3`, `fig4` |
| IV-D | NEU missing-data artefact | `src/explain.py` | `neu_missing.csv`, `neu_ablation_cv.csv` |
| III-F, IV-E, Table IV | 25-model ensemble, p, s, tau, s_max, deferral | `src/uncertainty.py` | `table4_risk_coverage.csv`, `models/thresholds.json` |
| III-G, IV-F, Table V, Fig. 5 | Label audit, removal test, noise test | `src/audit.py` | `audit_*.csv`, `table5_noise.csv`, `fig5_noise.png` |
| Fig. 1 | Pipeline overview | `src/figures.py` | `results/figures/fig1_pipeline.png` |
| V-VII | Discussion, limitations, conclusion | `README.md`, app "About" page | |
| Ours vs paper | Numbers side by side | | `docs/comparison.md` |

## Not in the paper (extensions)
| What | Code |
|---|---|
| DNN as main model, improvement test on development data | `src/main_model.py`, `src/improve_dnn.py` |
| Other model families tested for accuracy | `src/improve.py` |
| Streamlit app, patient space | `app/app.py`, `src/patients.py` |
| Virtual output device with buzzer sound (ESP32 later, Phase 10) | `src/device.py` |
| Scan upload page (validation only, no scan model) | `src/scan.py` |
