# Claude Code Phase Prompts: Ovarian Tumour Classification

## தேவையானவை

**Software:** Claude Code, Python 3.11 அல்லது 3.12, Git, Arduino IDE (Phase 9-க்கு மட்டும்).
GPU தேவையில்லை.

**Data:** https://data.mendeley.com/datasets/th7fztbrv9/11
இதில் **Supplementary data 1** (original raw data) மட்டும் download செய்யுங்கள்.

**Hardware:** ESP32 DevKit, 0.96" SSD1306 I2C OLED, common-cathode RGB LED,
220Ω resistor × 3, breadboard, jumper wires, USB **data** cable.

## ஆரம்பிப்பது

1. `ovarian-tumour` என்று ஒரு folder உருவாக்குங்கள்.
2. `CLAUDE.md`-ஐ அந்த folder-ன் root-ல் வையுங்கள்.
3. Paper-ஐ `docs/paper.pdf` என்று வையுங்கள்.
4. Dataset file-ஐ `data/raw/` உள்ளே வையுங்கள்.
5. அந்த folder-ல் terminal திறந்து `claude` என்று run செய்யுங்கள்.

ஒவ்வொரு prompt-ஆக கொடுங்கள். Result-ஐச் சரிபார்த்த பிறகே அடுத்தது.

---

## Phase 0: Plan (code இல்லை)
Shift+Tab அழுத்தி **plan mode**-க்கு மாற்றிவிட்டு இதைக் கொடுங்கள்.

```
Read CLAUDE.md and docs/paper.pdf completely. Inspect the files in data/raw/.
Do not write code yet. Give me:
1. Your understanding of the project in at most 10 points.
2. Anything ambiguous, missing or internally inconsistent in the paper.
3. A plan for Phases 1-9 with the files you will create in each.
```
**பாருங்கள்:** Dataset-ஐக் கண்டுபிடித்ததா, plan CLAUDE.md-உடன் ஒத்துப்போகிறதா.

## Phase 1: Setup + Data

```
Phase 1 only.
- Create the folder structure, .venv, requirements.txt, .gitignore and git init.
- Write src/config.py and src/data.py: load the raw file (check all sheets and tell me which
  one you use), clean censored values, recode the label, drop CA72-4, make the split.
- Add tests: 349 rows, 171 malignant, 178 benign, 48 features, 279/70 split, class counts
  per split, no SUBJECT_ID overlap, SUBJECT_ID and TYPE not in the features.
- Print a missing-value report overall and by class.
Run the tests, show the output, then stop.
```
**பாருங்கள்:** 171 / 178 சரியாக உள்ளதா. NEU missing: benign 50%, malignant 1.2%.

## Phase 2: Models + Cross-validation

```
Phase 2 only.
- Write src/models.py with the four models exactly as in CLAUDE.md.
- Write the CV part of src/evaluate.py: 5x5 repeated stratified CV on development data only.
  All preprocessing fitted inside each training fold.
- Save results/tables/table2_cv.csv.
Run it, show the table, compare with the paper values, then stop. Do not tune anything.
```
**பாருங்கள்:** XGBoost CV accuracy சுமார் 0.90 உள்ளதா.

## Phase 3: Hold-out Evaluation

```
Phase 3 only.
- Refit each model on all development data and evaluate on the 70 hold-out patients.
- Six metrics with bootstrap 95% CI (2000 resamples), confusion matrices, ROC plot.
- Save table3_holdout.csv, fig2_roc.png and the fitted models in models/.
Show confusion-matrix counts so I can verify the metrics by hand. Then stop.
```
**பாருங்கள்:** Paper-ன் XGBoost-க்கு TP 30, FN 4, FP 1, TN 35. உங்களுடையது எவ்வளவு?

## Phase 4: SHAP

```
Phase 4 only.
- Write src/explain.py as described in CLAUDE.md "Explainability".
- Save fig3_shap_summary.png, fig4_shap_waterfall.png, a mean |SHAP| table and the NEU
  missingness and ablation results.
- Explain in 5 simple lines what the figures show. Describe associations, not causes.
Then stop.
```
**பாருங்கள்:** HE4 முதலிடத்தில் உள்ளதா.

## Phase 5: Uncertainty

```
Phase 5 only.
- Write src/uncertainty.py as in CLAUDE.md "Uncertainty".
- Choose s_max and tau from out-of-fold development predictions only, save them to
  models/thresholds.json, and only then score the hold-out set.
- Save table4_risk_coverage.csv and the 25-model ensemble.
- Write src/predict.py: one patient in; p, s, decision and SHAP values out.
- Add tests for the decision rule, including both boundaries.
Then stop.
```
**பாருங்கள்:** Flag ஆன cases எத்தனை (paper: 4/70).

## Phase 6: Label Audit + Noise Test

```
Phase 6 only.
- Write src/audit.py as in CLAUDE.md "Label audit".
- Save the flagged SUBJECT_IDs, removal comparison, table5_noise.csv and fig5_noise.png.
- State which model and seeds were used, and record this in docs/ASSUMPTIONS.md.
Then stop.
```
**பாருங்கள்:** Flag ஆன IDs paper-உடன் ஒத்துப்போகிறதா.

## Phase 7: Verify + Compare

```
Phase 7 only.
- Write run_all.py that reproduces every table and figure from the raw data.
- Delete generated outputs (never data/raw), run it from scratch and run all tests.
- Review your own code for data leakage and report what you checked.
- Write docs/comparison.md: every paper number next to our number, the difference, and the
  likely reason. Do not change the code to close gaps unless you find a real bug.
Then stop.
```
**பாருங்கள்:** இதுதான் மிக முக்கியமான phase. வேறுபாடுகள் இருந்தால் paper-ல் உங்கள் numbers-ஐப் போடுங்கள்.

## Phase 8: Web App

```
Phase 8 only. Build app/app.py with Streamlit, using src/predict.py and saved models.
- Input: pick a hold-out sample patient or upload a one-row CSV; edit HE4, CA125, CEA, AFP,
  CA19-9, NEU, age and menopause directly, other features in an expander. Blank allowed.
- Show the decision, p, s, and a SHAP waterfall.
- SHAP explains the single XGBoost model; show a note if its class differs from the ensemble.
- Warn clearly if HE4 or NEU is missing (missing NEU pushes the model towards benign).
- Show the research-prototype disclaimer. Do not add hardware code yet.
Run it, test one LOW, one HIGH and one deferred case, then stop.
```

## Phase 9: ESP32 + README

```
Phase 9 only.
- Write hardware/esp32_display/esp32_display.ino (Adafruit SSD1306 and GFX) following
  CLAUDE.md "Serial protocol and hardware". Handle bad input safely.
- Add a COM-port selector and "Send to device" button to the app using pyserial. The app
  must still work with no ESP32 connected.
- Give me the wiring table, Arduino IDE setup steps and a serial test for each LED colour.
- Write README.md with setup, run commands, a 3-minute demo script and limitations.
Tell me what you could not test without the physical board.
```

---

## ஏதாவது error வந்தால்

```
This failed: <paste the full error>. Find the root cause first and explain it in 3 lines,
then make the smallest fix, rerun, and show the output. Do not skip tests or hide errors.
```
