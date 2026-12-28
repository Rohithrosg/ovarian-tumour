# Ovarian tumour classification (benign vs malignant)

**Research prototype. Not a medical diagnosis.**

Reimplementation of "Explainable and Uncertainty-Aware Machine Learning for Ovarian Tumour
Classification from Clinical Data" on the Lu et al. public dataset (349 patients, 48 features),
plus two demo extensions that are not in the paper: a Streamlit app and a result display device
(virtual, or a real ESP32 board: see `hardware/README.md`).

## Setup (Windows 11, PowerShell)
```powershell
cd ovarian-tumour
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Put "Supplementary data 1.xlsx" (Mendeley dataset th7fztbrv9, version 11) in `data\raw\`.
(Linux/macOS: `python3.12 -m venv .venv; source .venv/bin/activate`.)

## Run
| What | Command | Time |
|---|---|---|
| Everything from raw data (all tables, figures, models) | `python run_all.py` | ~3-4 min |
| All tests (data, decision rule, device, app) | `python -m pytest -q` | ~15 s |
| Web app with the virtual device panel | `streamlit run app/app.py` | opens http://localhost:8501 |
| One patient from the command line | `python -m src.predict` | |
| Single phases | `python -m src.data`, `src.evaluate`, `src.explain`, `src.uncertainty`, `src.audit` | |

The ready-made models, tables and figures are in the repo (`models/`, `results/`, `data/processed/`),
so the app and the tests work straight after cloning. If a saved model cannot be loaded on a
machine (other library version), the app rebuilds them itself with `run_all.py`. After you change
any model code, run `python run_all.py` and commit those three folders again.
`http://localhost:8501/?patient=3` opens a hold-out patient directly.

## Online link (Streamlit Community Cloud, free)
1. Go to https://share.streamlit.io and sign in with GitHub (allow access to this repo).
2. **Create app** → "Deploy a public app from GitHub": repository `Rohithrosg/ovarian-tumour`,
   branch `main`, main file `app/app.py`. Under **Advanced settings** choose Python **3.12**.
3. Deploy. The ready-made models are in the repo, so the app starts in seconds, also after the
   free server sleeps or is rebooted (it never retrains unless a model file is unusable).

## Structure follows the IEEE paper
Section by section map (tables, figures, code, output files): `docs/paper_map.md`.
I Introduction, II Related work, VII Conclusion are the paper's text; III Methods is
`src/data.py`, `models.py`, `evaluate.py`, `explain.py`, `uncertainty.py`, `audit.py`;
IV Results are `results/tables/table2..table5` and `results/figures/fig1..fig5`;
VI Limitations are at the end of this file and on the app's About page.

## Results (real output of `python run_all.py`, 70 hold-out patients, threshold 0.5)
| Model | Accuracy | ROC-AUC | Where |
|---|---|---|---|
| DNN (paper settings) | 0.800 | 0.911 | Table III |
| Random forest | 0.914 | 0.943 | Table III |
| SVM | 0.786 | 0.885 | Table III |
| XGBoost | 0.914 | 0.970 | Table III |
| **DNN (main model, extension)** | **0.857** (CI 0.771-0.943) | **0.926** (0.851-0.978) | `table_main_dnn_holdout.csv` |

The **main model is the DNN**, as requested. It is the paper's network with log-scaled markers and
5 networks averaged; chosen on development-set CV only (CV acc 0.845, AUC 0.901 against 0.824,
0.879 for the paper DNN). It is still below XGBoost (CV 0.896 / 0.959), exactly as the paper
reports, because the data are small and have many missing values. Combined with the paper's
deferral rule (25-model XGBoost ensemble) the app defers 10 of 70 hold-out patients and is right
on 56 of the other 60 (0.933). Numbers vs the paper: `docs/comparison.md`. Choices the paper does
not fix: `docs/ASSUMPTIONS.md`.

## Scan images (CT, ultrasound)
The paper's data are blood tests and tumour markers only, no images. The **Scan upload** page
checks an uploaded image but shows **no prediction**: no labelled benign/malignant scan dataset
was reachable, and a number from a model trained on nothing would be invented. A screenshot
with several scans and captions cannot be analysed. If you supply a real labelled scan dataset,
a scan model can be trained and dropped in as `models/scan_model.keras` (`src/scan.py`).

## App views
- **Layout:** compact desktop layout; every page fits one screen (checked at 1366×768 and
  1440×900), long content is split into tabs and page buttons instead of scrolling. Left
  sidebar with five pages: Patients, Quick check, Scan upload, Model performance, About.
  Screenshots: `docs/screenshots/app_*.png`.
- **Patients:** every patient by name, grouped by the date they were created, 6 per page with Prev/Next, with search,
  date filter, sort, last upload and latest result. Click anywhere on a row to open that
  patient's own page (its own link, `?pid=P0001`); **All patients** returns to the list.
  The patient page has tabs: Analyse (upload a file, run the prediction, see the result and send it to the ESP32 or the virtual device), AI insights, Previous reports, Records, History. Create a patient (code, year of birth, notes), upload a raw-data file
  (CSV or Excel, one row per test, columns named like `HE4`, `CA125`, `Age` ...; the template
  can be downloaded in the app; the raw dataset's own column layout also works). Each patient
  gets a separate folder in `patient_data/<id>/` with the original files, the parsed records
  and a prediction history. Example files: `docs/examples/`. Set `APP_PASSWORD` (environment
  variable or Streamlit secret) to lock this tab. On the online demo the storage is temporary
  and visible to anyone with the link: use codes and anonymised data only.
- **Patient prediction:** inputs, decision banner, p and s, SHAP waterfall, a text patient
  report (download as .txt) and the Virtual device panel.
- **Model performance:** hold-out confusion matrix and classification report per model,
  accuracy graph (CV and hold-out with CIs), ROC curves, risk-coverage table.

## Virtual device
`src/device.py` defines one interface (`connect()`, `send(label, p, s)`, `read_state()`).
`VirtualDevice` emulates the ESP32 firmware with the same serial protocol as CLAUDE.md:
the app sends `LABEL,p,s\n`, the device replies `STATE,label,r,g,b\n` (or `ERR,reason\n`).
The "Virtual device" panel has five views: Device board (OLED 128x64, RGB LED, 10-LED bar,
buzzer with sound: plays by itself when a result arrives, mute switch), Result screen (big SCREEN POSITIVE / NEGATIVE / RECHECK), Test strip,
Gauge, and Serial & GPIO. It is also on each patient's page. It is drawn
only from the STATE reply, and updates after every prediction while connected.

## 3-minute demo script
1. **(0:00) Open** `streamlit run app/app.py`. Point to the red banner: research prototype,
   not a diagnosis. Say: 48 routine blood and tumour-marker values, trained on 279 patients,
   tested once on 70 patients it never saw.
2. **(0:25) LOW case.** Pick `SUBJECT_ID 184 (recorded benign)`. Green "LOW risk", DNN p 0.084.
   Click **Connect** in the Virtual device panel: serial log shows
   `TX LOW,0.084,0.024` then `RX STATE,LOW,0,255,0`; LED green, OLED shows "LOW".
3. **(0:55) HIGH case.** Pick `SUBJECT_ID 2`. Red "HIGH risk", DNN p 0.999. Panel updates by
   itself: `STATE,HIGH,255,0,0`, red LED, three long low beeps, GPIO 25 at 255. Show the SHAP waterfall: HE4 934
   and CA125 2444 push towards malignant.
4. **(1:30) Deferred case.** Pick `SUBJECT_ID 3`. Amber "Further Medical Evaluation Required":
   the DNN says 0.111 but the XGBoost ensemble says 0.330 with s 0.278 > s_max 0.194, so they
   disagree. Point to the note that the single XGBoost model would have said malignant. Device shows amber (R 255, G 120 PWM).
5. **(2:05) Missing data.** Open `SUBJECT_ID 339` (NEU blank): warning that missing NEU pushes
   towards benign. Explain this is a data-collection artefact, not biology.
6. **(2:30) Edit a value.** On patient 184 type HE4 = 900 and watch p rise and the device follow.
7. **(2:40) Model performance tab.** Confusion matrix (XGBoost ensemble TP 28, FN 6, FP 1, TN 35),
   classification report and accuracy graph, all on the 70 real hold-out patients.
8. **(2:55) Close.** Click **Disconnect**: panel goes dark. Repeat: not a diagnosis.

## Limitations
- Small single-centre dataset (349 patients); the 70-patient hold-out gives wide confidence
  intervals (about ±0.07 accuracy). No external validation.
- Missingness is informative in this data: tumour markers are missing only in malignant
  patients, NEU mostly in benign. The model uses this pattern; it would not transfer to a
  setting where tests are ordered differently.
- SHAP shows associations learned by one XGBoost model, not causes, and explains the single
  model, not the 25-model ensemble.
- The DNN (main model) is less accurate than XGBoost on this dataset, also in the paper.
- No scan (image) model exists; see Scan images above.
- Results are reproducible bit-for-bit on the same machine; other OS or library versions may
  change the last digits.
- The virtual device is a software model of the firmware. It cannot show physical faults
  (broken LED, loose wire, wrong resistor, OLED address). When the ESP32 arrives (Phase 10),
  the panel will mirror the real board's STATE reply, but still look at the board itself.
- Not a medical device. Not for clinical use.

## ESP32 hardware (Phase 10)
Wiring (picture guide `hardware/wiring_guide/picture_guide.html`, table `docs/WIRING.md`), sketch
`hardware/esp32_display/`, Windows upload steps `hardware/README.md`, tests `hardware/TEST_CHECKLIST.md`.
Quick PC check of a plugged-in board: `python tools/hw_selftest.py COM5`.
Firmware parser test (needs g++): `python -m pytest tests/test_firmware_protocol.py`.
