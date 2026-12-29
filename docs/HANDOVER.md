# Handover guide

**Research prototype. Not a medical diagnosis.** This project is a demo of an explainable, uncertainty-aware
benign-vs-malignant classifier on tabular clinical data, with a Streamlit app and an ESP32 result display.
It is not a medical device, has no regulatory clearance and must not be used for diagnosis or treatment.

## What is in the box
| Part | Where |
|---|---|
| ML pipeline (DNN, RF, SVM, XGBoost, SHAP, uncertainty, label audit) | `src/`, `run_all.py`, `results/`, `models/` |
| Streamlit app (login, patients, Analyse, AI insights, reports as Word) | `app/app.py`, `src/` |
| ESP32 firmware, wiring, self-test | `hardware/`, `docs/WIRING.md`, `tools/hw_selftest.py` |
| Choices the paper did not specify | `docs/ASSUMPTIONS.md` |
| Tests | `tests/` (run `pytest`) |

## Run it on a PC (with the board)
1. Python 3.12, `python -m venv` (use a short path such as `C:\ov` on Windows), `pip install -r requirements.txt`.
2. `streamlit run app\app.py` (or `start_app.bat`). Open http://localhost:8501.
3. Plug in the ESP32 (needs the Silicon Labs CP210x USB driver on Windows). Analyse > Run prediction: the app finds the
   board by itself, shows the result and the board beeps. Close Arduino Serial Monitor first.
4. First start on a new machine can take several minutes (models are rebuilt if the saved ones do not load).

## Online demo (Streamlit Community Cloud)
- Branch `main`, main file `app/app.py`, Python 3.12. After every merge use **Manage app > Reboot app**
  (a plain refresh can leave old code in memory).
- The online server cannot reach a USB board, so the app uses the browser (Chrome or Edge, Web Serial):
  click **Connect ESP32 (USB)** once and choose the board; later Run clicks send automatically.
- Online storage is temporary (wiped on sleep or restart). Do not put real patient data on the public demo.

## Accounts (IMPORTANT before handing over)
The repo is public. The built-in login is the previous owner's account (salted hash only, no password in the repo).
The new owner should replace it: run `python -m src.auth new-owner@example.com`, then set the output as the
environment variable `OVARIAN_USERS` (or the Streamlit secret `auth_users`). Those entries replace the built-in account.
Consider making the GitHub repository private, and rotating anything that was ever shared in chat.

## Hardware
ESP32 DevKit (38-pin tested), SSD1306 OLED on 21/22, red LED 25, green LED 26, active buzzer 14, 4x4 keypad.
Tested board needs `KEYPAD_REVERSED 1` in `esp32_display.ino` (repo default is 0). Keypad key 0 was dead on the
prototype (likely a loose wire on GPIO 5). Serial protocol: 115200 baud, `LABEL,p,s` in, `STATE,label,r,g,b` out.

## Known limits and open items
- Not validated for clinical use; model trained on one public dataset (279 development patients). Results are whatever
  the code produced; paper values were never used as targets.
- Saved patients live in `patient_data/` on the machine running the app. Lasting online storage and real access
  control (database, hosting, audit) are not built.
- Online app is slow on the free host (cold start 20 to 60 s).
- Scan-image prediction is not available (no labelled scan dataset was reachable).

## Before selling or sharing
- Hand over a copy made from GitHub `main` only. Never include `patient_data/`, saved reports or login secrets from any PC.
- Check the licence and terms of the public dataset (Lu et al., Mendeley Data) and of the paper, and credit them.
- Add a LICENSE file chosen by the owner. None is included yet.
- Do not market it as a diagnostic or medical product without the regulatory approvals for your country.
