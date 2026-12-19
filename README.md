# 🛡️ SpamGuard-SMS

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://spamguard-sms-ekv2g9wbg9xhwc7fbtaoww.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Model-Linear%20SVM-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/Status-Active%20Deployment-10B981)](https://github.com/Malak-Elhusany/SpamGuard-SMS)

**SpamGuard-SMS** is an interactive SMS spam detection web application powered by a **Linear Support Vector Machine (Linear SVM)** classifier and deployed on **Streamlit Community Cloud**. It enables real-time single-message screening, batch CSV auditing, and transparent inspection of model decisions and risk signals.

---

## 🌐 Live Demo

Try the deployed application directly in your browser:  
👉 **[https://spamguard-sms-ekv2g9wbg9xhwc7fbtaoww.streamlit.app](https://spamguard-sms-ekv2g9wbg9xhwc7fbtaoww.streamlit.app)**

---

## ✨ Key Features

| Feature | Description |
| :--- | :--- |
| **💬 Single SMS Scanner** | Paste any SMS or load built-in test samples to get an instant `SPAM` / `HAM` verdict, Linear SVM decision margin, and raw estimator output. |
| **📁 Batch CSV Audit** | Upload a CSV file (such as the included `test_sms.csv`), choose the message column, inspect summary counts (`SPAM` vs. `HAM`), and download the classified CSV. |
| **🔍 Heuristic Risk Signals** | Highlights surface-level indicators alongside the ML verdict (URLs/shortlinks, urgency/promo keywords, numeric/code patterns, and ALL-CAPS emphasis). |
| **🧠 Model & Architecture** | Displays artifact diagnostics (file type, loader used, detected class labels) and pipeline documentation for full transparency. |
| **⚙️ Robust Model Loader** | Automatically detects and loads serialized models saved with `pickle`, `joblib`, or `gzip`, while clearly flagging Git LFS pointers or corrupted files. |

---

## 📸 Screenshots

### Single SMS Classification
![Single SMS Prediction](pred_mess.png)

### Batch CSV Audit
![Batch CSV Prediction](pred_csv.png)

---

## 🗂️ Repository Structure

```text
SpamGuard-SMS/
├── app.py                          # Main Streamlit web application
├── spam_detection_model.pkl        # Serialized Linear SVM model pipeline
├── Spam_SMS_Detection_ipynb.ipynb  # Data exploration, training & evaluation notebook
├── test_sms.csv                    # Sample dataset for testing Batch CSV Audit
├── requirements.txt                # Python dependencies for cloud/local deployment
├── pred_mess.png                   # Screenshot: Single SMS scanner output
├── pred_csv.png                    # Screenshot: Batch CSV audit output
└── README.md                       # Project documentation

git clone [https://github.com/Malak-Elhusany/SpamGuard-SMS.git](https://github.com/Malak-Elhusany/SpamGuard-SMS.git)
cd SpamGuard-SMS

pip install -r requirements.txt

streamlit run app.py
