# Online Payment Fraud Detection

A full-stack Machine Learning web application for detecting fraudulent financial transactions. It connects the trained scikit-learn pipelines from `notebook/fraud.ipynb` to a FastAPI backend and a clean, easy-to-use web interface.

---

## Features

- **Check Single Transaction**
  - Enter transaction type (`TRANSFER`, `CASH_OUT`, `PAYMENT`, `CASH_IN`, `DEBIT`), amount, and sender/receiver balances.
  - Predict using either **Random Forest** (`fraud_random_forest.pkl`) or **Logistic Regression** (`fraud_detection_model.pkl`).
  - Displays a simple Fraud / Legitimate verdict, probability percentage, risk level, and plain-English observations.
  - Includes one-click sample buttons for quick testing.
- **Upload CSV (Batch Check)**
  - Upload a CSV file of transactions (up to 5,000 rows) or run the included `sample_data/sample_transactions.csv`.
  - Filter results (All / Fraud Only / Legitimate Only) and download the output as a CSV file.
- **Model Summary**
  - Displays dataset statistics and the model comparison table from `notebook/fraud.ipynb`.
- **Recent Checks**
  - Keeps a session list of recent single-transaction predictions in the browser.

---

## Project Structure

```text
fraud-detection-project/
├── backend/
│   ├── __init__.py
│   ├── app.py                  # FastAPI server and routes
│   ├── config.py               # Model paths, metrics, and sample presets
│   ├── model_service.py        # Model loading, feature computation, and prediction logic
│   └── schemas.py              # Request and response schemas
├── frontend/
│   ├── index.html              # Web UI
│   ├── css/
│   │   └── styles.css          # Styling
│   └── js/
│       ├── api.js              # API calls to backend
│       └── app.js              # UI interactions and rendering
├── notebook/
│   ├── fraud.ipynb             # Data exploration, training, and model export
│   ├── fraud_random_forest.pkl # Random Forest model pipeline
│   └── fraud_detection_model.pkl # Logistic Regression model pipeline
├── sample_data/
│   └── sample_transactions.csv # Sample CSV file for batch testing
├── tests/
│   ├── __init__.py
│   └── test_backend.py         # Unit and API tests
├── .gitignore
├── requirements.txt
├── run.py                      # Starts the web server and opens the browser
├── start.bat                   # Windows launcher
├── start.ps1                   # PowerShell launcher
└── README.md
```

---

## Model Evaluation Summary (from `notebook/fraud.ipynb`)

- **Dataset:** PaySim dataset (`6,362,620` rows total, `8,213` fraud cases = `0.13%`)
- **Train/Test Split:** 70% training (`4,453,834` rows) / 30% testing (`1,908,786` rows)

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.9996 | 0.7909 | 0.8965 | 0.8404 | 0.9989 | 0.9436 |
| XGBoost | 0.9997 | 0.9559 | 0.7658 | 0.8504 | 0.9986 | 0.9401 |
| Decision Tree | 0.9997 | 0.9194 | 0.8190 | 0.8663 | 0.9862 | 0.9088 |
| Logistic Regression | 0.9991 | 0.9059 | 0.3791 | 0.5345 | 0.9841 | 0.5617 |
| AdaBoost | 0.9987 | 0.0000 | 0.0000 | 0.0000 | 0.9833 | 0.2796 |

---

## How to Run on Your PC

### Prerequisites

- Python 3.10 or higher
- `pip`

### Step 1: Open terminal in the project directory

```powershell
cd D:\project\grouppro\fraud-detection-project
```

### Step 2: Create and activate a virtual environment (optional but recommended)

Windows PowerShell:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Windows Command Prompt:
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### Step 3: Install required packages

```powershell
pip install -r requirements.txt
```

### Step 4: Start the application

```powershell
python run.py
```

Or on Windows, double-click `start.bat` (or run `.\start.ps1` in PowerShell).

Then open in your browser (if it does not open automatically):
- **Web App:** http://127.0.0.1:8000
- **API Docs:** http://127.0.0.1:8000/docs

To run on a different port or without auto-opening the browser:

```powershell
python run.py --port 8080 --no-browser
```

---

## Running Tests

```powershell
python -m unittest discover -s tests -v
```
