# SpamGuard-SMS

Real-time SMS spam detection dashboard built with **Streamlit** and a **Linear SVM** classifier.

- **Live Demo:** https://spamguard-sms-ekv2g9wbg9xhwc7fbtaoww.streamlit.app
- **Notebook:** `Spam_SMS_Detection_ipynb.ipynb`
- **Model Artifact:** `spam_detection_model.pkl`
- **Sample Batch File:** `test_sms.csv`

## Screenshots

### Single SMS Classification
![Single SMS Prediction](pred_mess.png)

### Batch CSV Audit
![Batch CSV Prediction](pred_csv.png)

## Features

- **Single SMS Scanner:** Paste or load sample SMS messages to inspect `SPAM` / `HAM` verdicts, SVM decision margins, and heuristic risk signals.
- **Batch CSV Audit:** Upload a CSV file (such as `test_sms.csv`), choose the text column, view spam/ham counts, and download the classified CSV.
- **Model & Architecture Tab:** Inspect loaded model diagnostics, class labels, and pipeline notes.
- **Polarity Calibration:** Sidebar toggle (`Invert prediction polarity`) kept off by default for text labels (`spam` / `ham`), with option to invert if needed.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
