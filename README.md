# Customer Churn Predictor

A machine learning web app that predicts whether a telecom customer is likely
to **churn** (cancel their service), built with **scikit-learn** and
**Streamlit**. Trained on the Telco Customer Churn dataset.

Enter a customer's details (contract type, tenure, monthly charges, services
used, etc.) and the app returns a churn prediction with a probability score.

## How it works

- `train_model.py` — loads the dataset, cleans it, and trains a **Random
  Forest classifier** inside a scikit-learn `Pipeline` (handles missing
  values, scales numeric features, one-hot encodes categorical features).
  The trained pipeline is saved to `churn_model.pkl`.
- `app.py` — a Streamlit dashboard that loads `churn_model.pkl`, shows a form
  for entering customer details, and displays the prediction.

## Project structure

```
churn-predictor/
├── app.py                 # Streamlit dashboard
├── train_model.py         # Model training script
├── requirements.txt       # Python dependencies
├── README.md
└── WA_Fn-UseC_-Telco-Customer-Churn.csv   # dataset (add this yourself)
```

---

## Step-by-step: run it locally, then publish to GitHub

These steps assume you're starting from zero — no prior Git or Python project
experience needed. Follow them in order.

### 1. Install prerequisites (one-time setup)

- **Python 3.9+** — download from [python.org](https://www.python.org/downloads/).
  During install on Windows, check the box "Add Python to PATH."
- **Git** — download from [git-scm.com](https://git-scm.com/downloads).
- A **GitHub account** — you said you already have one, good.

Verify both installed correctly by opening a terminal (Command Prompt/
PowerShell on Windows, Terminal on Mac/Linux) and running:

```bash
python --version
git --version
```

You should see version numbers printed for both.

### 2. Create your project folder

Create a new folder on your computer, e.g. `churn-predictor`, and put these
files inside it:
- `app.py`
- `train_model.py`
- `requirements.txt`
- `.gitignore`

The dataset CSV must be in  the same folder and named as this one:
`WA_Fn-UseC_-Telco-Customer-Churn.csv`

### 3. Open a terminal in that folder

```bash
cd path/to/churn-predictor
```

(Replace `path/to/churn-predictor` with the actual folder path.)

### 4. Create a virtual environment (keeps dependencies isolated)

```bash
python -m venv venv
```

Activate it:

- **Windows:** `venv\Scripts\activate`
- **Mac/Linux:** `source venv/bin/activate`

You'll see `(venv)` appear at the start of your terminal prompt when it's active.

### 5. Install the required packages

```bash
pip install -r requirements.txt
```

### 6. Train the model

```bash
python train_model.py
```

This reads the CSV, trains the Random Forest, prints accuracy metrics, and
creates a new file `churn_model.pkl` in the same folder. This is the trained
model the app will use.

### 7. Run the Streamlit dashboard

```bash
streamlit run app.py
```

This opens the app automatically in your browser (usually at
`http://localhost:8501`). Fill in the form and click **Predict Churn** to
test it.

Press `Ctrl+C` in the terminal to stop the app when you're done.

