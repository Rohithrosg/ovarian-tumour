# CLAUDE.md: Ovarian Tumour Classification

## Goal
Implement the pipeline in `docs/paper.pdf`: "Explainable and Uncertainty-Aware Machine
Learning for Ovarian Tumour Classification from Clinical Data". Benign vs malignant, from
tabular clinical data. Then add two demo extensions that are NOT in the paper: a Streamlit
app and an ESP32 result display.

The paper is the source of truth for the ML method. If this file and the paper disagree,
stop and ask me.

## Non-negotiable rules
1. Never hard-code, copy or tune towards the paper's results. Report what the code produces.
2. The 70-patient hold-out set is never used to fit models, imputers or scalers, to choose
   thresholds, or to choose hyperparameters.
3. Label: raw `TYPE` is 0 = cancer, 1 = benign. Use `y = 1 - TYPE` (1 = malignant).
4. `SUBJECT_ID` is never a feature.
5. Seed 42 everywhere (Python, NumPy, TensorFlow, sklearn, XGBoost).
6. Never invent or synthesise patient data. If the dataset is missing or does not match, stop.
7. Record every choice the paper does not specify in `docs/ASSUMPTIONS.md`.
8. Every user-facing output says: "Research prototype. Not a medical diagnosis."
9. Do one phase at a time. End each phase with: what was built, how to run it, real results,
   problems. Then wait for my approval.
10. Never say something works unless you ran it. Show the command output.

## Environment
- Windows 11, PowerShell. Python 3.11 or 3.12 in `.venv`. CPU only (no GPU needed).
- pandas, numpy, openpyxl, scikit-learn, xgboost, tensorflow, shap, matplotlib, joblib,
  pytest, streamlit, pyserial. Pin installed versions in `requirements.txt`.

## Structure
```
docs/            paper.pdf, ASSUMPTIONS.md, comparison.md
data/raw/        original dataset (read-only)
data/processed/  clean.csv, split.json
src/             config.py data.py models.py evaluate.py explain.py
                 uncertainty.py audit.py predict.py device.py
app/app.py
hardware/esp32_display/esp32_display.ino
models/  results/tables/  results/figures/  tests/
run_all.py  requirements.txt  README.md
```

## Data
- Lu et al. public dataset, "Supplementary data 1" (raw data) in `data/raw/`.
- 349 patients: 171 malignant, 178 benign. 49 variables; drop `CA72-4` to get 48.
- Includes age, menopause, CA125, HE4, CEA, CA19-9, AFP, blood and biochemistry results.
- Censored text such as `>5000` or `<0.600` becomes the numeric limit. Strip stray
  whitespace. Blank becomes NaN. Report any other non-numeric value.
- Split: `train_test_split(test_size=0.2, stratify=y, random_state=42)`.
  Development 279 (137 malignant / 142 benign), hold-out 70 (34 / 36). Save the IDs.

## Models (no hyperparameter tuning)
- DNN (Keras): Dense 64 ReLU, Dropout 0.3, Dense 32 ReLU, Dropout 0.3, Dense 1 sigmoid.
  L2 1e-3, Adam 1e-3, batch 32, balanced class weights, EarlyStopping patience 15 with
  restore_best_weights, 15% stratified internal validation, max 300 epochs.
- Random Forest: 500 trees, class_weight="balanced".
- SVM: RBF, C=1, gamma="scale", class_weight="balanced", Platt probabilities. Classify with
  predict_proba >= 0.5, not predict(). If `probability=True` is deprecated in the installed
  version, use CalibratedClassifierCV(method="sigmoid", ensemble=False).
- XGBoost: n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
  colsample_bytree=0.8. NaN handled natively; no imputation or scaling.
- DNN, RF, SVM: median imputation + standardisation, fitted on the training fold only.

## Evaluation
- CV on development set: RepeatedStratifiedKFold(5 splits, 5 repeats). Mean ± SD over 25
  folds: accuracy, precision, recall, specificity, F1, ROC-AUC.
- Hold-out: refit on all development data, evaluate at threshold 0.5. Percentile bootstrap
  95% CI, 2000 resamples, all six metrics.

## Explainability
- shap.TreeExplainer on the single XGBoost model, hold-out set, log-odds units.
- Mean |SHAP| ranking, summary plot, waterfall for one correctly predicted malignant patient.
- NEU check: missing rate by class, and 5x5 CV with and without NEU.

## Uncertainty
- 25 XGBoost models, each on a bootstrap resample of the training data (seed 42+m).
- p = mean probability; s = population SD (ddof=0) across the 25.
- Thresholds from out-of-fold development predictions only (stratified 5-fold; train a
  25-model ensemble inside each fold):
  - s_max = 90th percentile of out-of-fold s.
  - tau = smallest value in 0.50..0.95 (step 0.01) with accuracy >= 0.90 on retained cases
    and coverage >= 60%. If none qualifies, stop and tell me.
- If max(p, 1-p) < tau OR s > s_max: "Further Medical Evaluation Required".
  Otherwise p >= 0.5: "HIGH risk", p < 0.5: "LOW risk".
- Risk-coverage table on hold-out for tau = 0.50, 0.70, 0.80, 0.90, 0.95 (s_max fixed).

## Label audit (development set)
- Checks: duplicate rows, impossible values, class medians of age, HE4, CA125.
- Flag a patient if the mean out-of-fold XGBoost probability of the recorded class
  (5x5 CV) is < 0.10. Save IDs. A flag is not proof of a wrong label.
- Removal test: retrain without flagged patients. Baseline and removal run use the same
  function and seed, so the baseline equals the hold-out table.
- Noise test: flip 0, 5, 10, 20, 30% of development labels, 10 runs each, score XGBoost on
  clean hold-out labels. Report AUC and accuracy, mean ± SD.

## Serial protocol and hardware
- 115200 baud, one line: `LABEL,p,s\n`, LABEL in LOW | HIGH | DEFER, 0 <= p <= 1, 0 <= s <= 0.5,
  p and s with 3 decimals.
- The device replies `STATE,label,r,g,b\n` with the LED values (0-255) it actually set after
  updating the OLED and LED. A malformed line gets `ERR,reason\n` and the device keeps its
  previous state. The app draws its device panel only from the STATE reply.
- LED values: LOW 0,255,0 (green); HIGH 255,0,0 (red); DEFER 255,120,0 (amber, PWM).
- OLED (text size 1 = 6x8 px, size 2 = 12x16 px), exact layout in `src/device.py` `oled_layout()`:
  (0,0) s1 "OVARIAN RISK DEMO"; (0,12) s2 POSITIVE | NEGATIVE | RECHECK (for HIGH | LOW | DEFER); (0,32) s1 "p=0.000 s=0.000";
  (0,44) s1 "Low risk" | "High risk" | "Further evaluation"; (0,56) s1 "Not a diagnosis".
- `src/device.py` has one interface: connect(), send(label, p, s), read_state(). VirtualDevice
  (no hardware) now; SerialDevice (pyserial) in Phase 10 without changing the app.
- ESP32 DevKit, SSD1306 128x64 I2C (0x3C): VCC 3V3, GND, SDA 21, SCL 22.
- Common-cathode RGB LED: R 25, G 26, B 27, each through 220 ohm; cathode to GND.
- LOW green, HIGH red, DEFER amber. The ESP32 only displays; it does not detect anything.
- Extra outputs (Mani, 2026-12-14): 10-segment LED bar = round(10 p) lit; buzzer on GPIO 14:
  LOW 1 short beep, HIGH 3 long beeps, DEFER 2 short beeps. "POSITIVE" = high risk, needs
  specialist follow-up; never shown without "Not a diagnosis".

## Paper reference values (compare AFTER running; never targets)
| Model | CV acc / AUC | Hold-out acc / AUC |
|---|---|---|
| DNN | 0.80 / 0.87 | 0.771 / 0.873 |
| RF | 0.88 / 0.94 | 0.900 / 0.943 |
| SVM | 0.82 / 0.89 | 0.786 / 0.885 |
| XGBoost | 0.90 / 0.96 | 0.929 / 0.966 |

- XGBoost hold-out: precision 0.968, recall 0.882, specificity 0.972, F1 0.923.
- Mean |SHAP|: HE4 1.89, NEU 1.38, CEA 0.46, CA125 0.36, GLO 0.32, AFP 0.31.
- NEU missing: 50.0% benign, 1.2% malignant.
- Ensemble: acc 0.914, sens 0.853, spec 0.972, AUC 0.970, flagged 4/70,
  tau 0.50, s_max 0.217.
- Audit: 8 flagged, SUBJECT_ID 10, 23, 27, 84, 104, 127, 146, 200.
- Noise AUC at 0/5/10/20/30%: 0.964, 0.952, 0.944, 0.899, 0.820.
