# Assumptions

Choices that the paper (not yet available to us) or CLAUDE.md does not specify.

## Phase 1: data
- Sheet used: `All Raw Data`, the only sheet in Supplementary data 1.
- Censored values: `>X`, `<X`, `>=X`, `<=X` become X (AFP 2, CA125 2, CA19-9 10 values).
- Stray tabs and spaces are stripped before converting to numbers.
- The authors' own 235/114 train/test split (Supplementary data 4 and 5) is not used;
  CLAUDE.md's 279/70 split with seed 42 is used instead.
- `split.json` stores SUBJECT_IDs sorted ascending; rows are ordered by SUBJECT_ID when loaded.

## Environment
- Built and tested on Linux, Python 3.12.3, CPU. `requirements.txt` pins `tensorflow-cpu`,
  which is also available on Windows. On Windows, plain `tensorflow` (same version) works too.

## Phase 2: models and CV
- SVM: scikit-learn 1.10 deprecates `SVC(probability=True)`, so the CLAUDE.md fallback is used:
  `CalibratedClassifierCV(SVC(...), method="sigmoid", ensemble=False)` (internal cv=5 default).
- DNN: the 15% stratified internal validation split is taken from the training fold
  (random_state 42); balanced class weights are computed on the remaining 85%.
  EarlyStopping monitors validation loss. `tf.keras.utils.set_random_seed(42)` before each fit.
  DNN input is the median-imputed, standardised features (same as RF and SVM).
- XGBoost: `eval_metric="logloss"`, `n_jobs=1` for repeatability, other settings XGBoost defaults.
- RF: `n_jobs=-1`, random_state 42.
- CV SD is the sample SD (ddof=1) over the 25 folds. Precision uses zero_division=0.
- The same 25 CV splits (RepeatedStratifiedKFold, random_state 42) are used for every model.

## Phase 3: hold-out
- Bootstrap: numpy default_rng(42), 2000 resamples of the 70 patients with replacement,
  2.5th and 97.5th percentiles. A resample with one class gives NaN AUC and is ignored (nanpercentile).
- Models saved with joblib; the Keras network is saved separately as `models/dnn_net.keras`.
- Hold-out probabilities saved to `results/tables/holdout_predictions.csv`.

## Phase 4: SHAP
- SHAP on the saved single XGBoost model (`models/xgboost.joblib`), hold-out set, TreeExplainer
  default output (log-odds margin).
- Waterfall patient: among correctly predicted malignant hold-out patients, the one with the
  lowest SUBJECT_ID (a neutral rule, not chosen for looks). Result: SUBJECT_ID 2.
- NEU ablation uses XGBoost only, same 25 CV splits, development set only.
- NEU missing rate is computed on all 349 patients (no model fitting involved).

## Phase 5: uncertainty
- Bootstrap resample for model m: numpy default_rng(42+m), n draws with replacement;
  XGBoost random_state = 42+m. Same XGBoost settings as Phase 2.
- OOF: StratifiedKFold(5, shuffle=True, random_state=42) on the development set; each fold
  trains its own 25-model ensemble (seeds 42..66).
- s_max: numpy percentile, linear interpolation, 90th percentile of OOF s.
- "Retained" for choosing tau means NOT deferred by the full rule (both conditions).
- Boundaries: max(p,1-p) == tau is retained; s == s_max is retained; p == 0.5 is HIGH.
- Ensemble hold-out metrics are reported on all 70 at p >= 0.5 and separately on retained cases.
- `predict.py` returns SHAP from the single XGBoost model (Phase 3), not from the ensemble.

## Phase 6: label audit and noise test
- Model: single XGBoost, CLAUDE.md settings, random_state 42, for every audit run.
- OOF probability: the same 25 RepeatedStratifiedKFold splits (random_state 42) as Phase 2;
  each development patient is tested 5 times; flag if mean P(recorded class) < 0.10.
- Impossible-value checks: negative values, any `%` column > 100, Age outside 10-100,
  Menopause not 0/1. Duplicates: identical feature rows (SUBJECT_ID ignored).
- Removal and baseline both use `holdout_score()` with seed 42; baseline equals table3 XGBoost.
- Noise: run r uses numpy default_rng(42+r) to pick round(rate x 279) development labels to flip
  (no replacement, both classes); XGBoost seed stays 42; hold-out labels are never changed.
  At 0% all 10 runs are identical, so SD is 0.

## Phase 7: reproducibility
- `run_all.py` runs each phase as a separate Python process. Two full runs from scratch
  gave byte-identical tables and thresholds on Linux/CPU. Windows may differ in the last digits
  (TensorFlow and XGBoost floating point), not in conclusions.

## Phase 8: app
- Key features shown directly: HE4, CA125, CEA, AFP, CA19-9, NEU, Age, Menopause; the other 40
  in an expander. An empty box = missing (NaN), which XGBoost handles natively.
- Uploaded CSV: exactly one row; columns must be feature names (SUBJECT_ID/TYPE/y ignored);
  missing columns become blank.
- `?patient=<SUBJECT_ID>` in the URL preselects a hold-out patient (for demos).
- The hold-out patient's recorded label is shown under the result, for demo checking only.

## Phase 9: virtual device
- Reply protocol changed from `OK` to `STATE,label,r,g,b\n`; malformed lines get `ERR,reason\n`
  and the device keeps its previous state. CLAUDE.md updated.
- Accepted request: exactly 3 comma fields, label exactly LOW/HIGH/DEFER (case-sensitive),
  finite p in [0,1], finite s in [0,0.5] (the largest possible SD of values in [0,1]),
  line ends with `\n` (a `\r` before it is ignored), at most 64 characters.
- LED: LOW (0,255,0), HIGH (255,0,0), DEFER amber (255,120,0) via PWM on a common-cathode LED,
  so GPIO "state" is shown as duty 0-255 and average voltage 3.3 x duty/255.
- OLED text layout fixed in `oled_layout()` (see CLAUDE.md); max 21 chars at size 1.
- The STATE reply has no p or s, so the OLED panel uses the p and s of the line the device
  just accepted with that STATE (the same values the firmware drew). If the reply is ERR or
  missing, the panel keeps the last confirmed state; it never uses the model result directly.
- The app sends a new line only when (label, p, s) rounded to 3 decimals changes, and once
  on every Connect.

## Accuracy improvement experiment (not in the paper), 2026-12-14
- `python -m src.improve` compares 7 models with the same 5x5 CV on the development set. Tuning
  (grid search, feature selection, stacking) happens only inside training folds.
- Selection rule fixed in advance: highest mean CV AUC, then accuracy. Only the chosen model and
  the paper XGBoost are scored once on the hold-out. Results: `results/tables/improve_*.csv`.
- Outcome: no candidate beat the paper XGBoost beyond fold-to-fold noise (CV AUC 0.950-0.962 vs
  0.959). The chosen "top-20 features" XGBoost scored lower on the hold-out (acc 0.871 vs 0.914),
  so the app keeps the paper XGBoost and the 25-model ensemble.

## Virtual device output views and screen verdict (2026-12-14, requested by Mani)
- The device and app show a screening-style verdict: HIGH -> "SCREEN POSITIVE", LOW -> "SCREEN
  NEGATIVE", DEFER -> "RECHECK". Positive means the model flags high risk of malignancy and the
  patient needs specialist follow-up; it is not a cancer diagnosis, and every view says so.
- The serial protocol is unchanged (LABEL,p,s -> STATE,label,r,g,b). The verdict, the 10-segment
  LED bar (round(10 p) lit) and the buzzer pattern (GPIO 14) are derived on the device side from
  the accepted line, so the ESP32 sketch in Phase 10 can mirror them.
- App views: Device board, Result screen, Test strip (picture only), Gauge, Serial & GPIO.

## Extensions added 2026-12-21 (NOT in the paper)
- **DNN as the main model (requested by Mani).** The paper reports XGBoost as best and the DNN as
  a weaker baseline; the paper tables (II to V) are unchanged and still show the paper DNN.
  The app and device use a DNN with the paper's architecture and settings plus two changes,
  chosen by development-set 5x5 CV only (`src/improve_dnn.py`, `results/tables/improve_dnn_*.csv`):
  `log1p` on strongly right-skewed non-negative markers (skew > 1.5, found on training data),
  and the average of 5 networks that differ only in seed (42..46). The hold-out set was scored
  once, after the choice. Saved as `models/dnn_main.joblib` + `dnn_main_{0..4}.keras`.
- **Decision rule with the DNN** (`uncertainty.decide_main`): the paper's deferral rule on the
  25-model XGBoost ensemble (tau 0.50, s_max from development OOF) decides first; if it does not
  defer, HIGH/LOW comes from the DNN probability at 0.5. If the DNN and the ensemble are on
  opposite sides of 0.5 the case is deferred. This disagreement rule is our addition, fixed
  before looking at the hold-out result. SHAP still explains the single XGBoost model.
- **Scan upload** (`src/scan.py`): no labelled benign/malignant ovarian scan dataset could be
  reached from the build environment (Mendeley, Kaggle, Zenodo, figshare, TCIA are blocked; the
  public image sets found on GitHub are ultrasound for other tasks and were not used). So no
  scan model exists and the page only validates the image and shows no prediction.
  The paper itself states the data contain no imaging.
- **Buzzer sound in the virtual device**: one tone per verdict (LOW 1760 Hz 1 beep, DEFER 1320 Hz
  2 beeps, HIGH 880 Hz 3 long beeps), plays automatically when the device receives a result,
  mute toggle. The serial protocol and OLED/LED layout are unchanged for Phase 10.

## Design and AI insights (2026-12-21)
- "AI insights" is built only from the trained models and the 279 development patients: the 5 DNN
  networks and 25 XGBoost models each give a probability (dots), the key values are placed
  among the development patients (percentile), and the 5 most similar development patients are
  listed (Euclidean distance on the 12 most important markers, log1p for skewed ones, blank =
  development median). The hold-out set is never used.
- The "in plain words" text is written by fixed rules from SHAP values and votes. It is not a
  language model and says so on screen.
- Patient page tab order is Analyse (upload, run prediction, result, device panel), AI insights, Previous reports, Records, History. Upload data and the device controls were moved into the Analyse tab at Mani's request (2026-12-28).
- Animations use CSS only and are switched off when the browser asks for reduced motion.

## Login (added 2026-12-22, not in the paper)
- The app needs sign-in (`src/auth.py`, `src/auth_ui.py`). Passwords are stored only as salted PBKDF2-SHA256 hashes (600,000 rounds); accounts are keyed by SHA-256 of the e-mail, so neither the password nor the e-mail is in the repo.
- Lock-out after 5 wrong tries (5 min, doubling each time), 30 min idle timeout, 8 h session limit, sign-out button, in-memory sign-in log.
- More accounts: set `OVARIAN_USERS` (env) or Streamlit secret `auth_users` to JSON from `python -m src.auth <email>`. This replaces the built-in account.
- Limits: it is a demo-grade login (in-memory lock-out resets on app restart; no password reset or 2FA). The older optional `APP_PASSWORD` patient-records lock is unchanged.

## Phase 10 hardware (2026-12-26, not in the paper)
- **Parts differ from the first plan.** Mani's parts are a 30-pin ESP32, 0.96" I2C OLED, a red and
  a green LED, an active buzzer, a push button and a 4x4 keypad. There is no RGB LED and no
  10-segment LED bar, so: red LED on GPIO 25 = r, green LED on GPIO 26 = g, b is always 0.
  DEFER = red 255 + green 120 (both on, looks amber). The protocol, STATE reply, OLED layout and
  buzzer patterns are unchanged. GPIO 27 is now the push button (it was the unused blue channel),
  so `DeviceState.gpio` lists GPIO 25 and 26 only. The virtual LED bar stays in the app only.
- **Keypad pins** (not specified before): rows GPIO 15, 4, 16, 17; columns GPIO 5, 18, 19, 23.
  Chosen to avoid GPIO 0, 2, 12 (boot pins), 34-39 (input only) and the pins used above. The ribbon
  order R1 R2 R3 R4 C1 C2 C3 C4 is the common one; if keys come out wrong use the `D` key-test screen.
- **Keypad and button are local helpers only**: they can show demo results or clear the display.
  They send nothing on serial, so the app protocol stays exactly `LABEL,p,s` and `STATE`/`ERR`.
- **Connection check**: `SerialDevice.connect()` sends `PING`; the sketch answers `ERR,need 3 fields`
  (a harmless bad line), which proves the sketch is running. It also waits 2.5 s because the ESP32
  reboots when the port opens.
- **Sketch** boots with a 0.8 s LED and buzzer self-test, then waits ("Waiting for app").

- Report downloads (2026-12-28, Mani): the report is downloaded as a Word document (.docx) built by `src/report_docx.py` with the standard library only (no extra package). The text version is still what is stored in the patient's `reports` folder. Every report carries "Research prototype. Not a medical diagnosis." at the top and at the end.

- **Online app and the ESP32 (browser USB).** The online app runs on a server and cannot open the board's COM port, so
  `src/web_serial.py` adds a page component that uses the browser's Web Serial API (Chrome or Edge). It sends the same
  `LABEL,p,s` line and shows the `STATE` reply. The browser asks the user to pick the port once; a port allowed before is
  reused without a click. The page stays loaded and keeps the port open between runs (the app puts each new message in a hidden element the page polls), because opening or closing the port restarts the ESP32 and its screen falls back to "Waiting for app". DTR/RTS are set low right after opening; the page waits 2.5 s once after the first open. Not tested on real
  hardware from the cloud container (only against a fake serial port).
