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

Then add your **full** dataset CSV into the same folder, named exactly:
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

### 8. Put your project on GitHub (public repo)

**a) Create the repository on GitHub:**
1. Go to [github.com](https://github.com) and log in.
2. Click the **+** icon (top right) → **New repository**.
3. Name it something like `customer-churn-predictor`.
4. Set visibility to **Public**.
5. Do **not** check "Add a README" (you already have one) — leave it empty.
6. Click **Create repository**. GitHub will show you a page with setup
   commands — keep that page open, you'll need the repository URL from it.

**b) Push your local project to GitHub:**

Back in your terminal, still inside the `churn-predictor` folder, run these
commands one at a time:

```bash
git init
git add .
git commit -m "Initial commit: churn prediction app"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/customer-churn-predictor.git
git push -u origin main
```

Replace `YOUR-USERNAME` and the repository name with your actual GitHub
username and the repo name you created. GitHub may prompt you to log in
(via browser or a personal access token) the first time you push.

**c) Refresh your GitHub repository page** — your files should now appear
there, with your README rendered on the front page.

### 9. (Optional) Deploy it live for free with Streamlit Community Cloud

This lets anyone open your app in a browser without installing anything —
great for a portfolio link.

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with
   your GitHub account.
2. Click **New app**, select your `customer-churn-predictor` repository,
   branch `main`, and main file path `app.py`.
3. Click **Deploy**.

One important note: your `.gitignore` doesn't exclude `churn_model.pkl`, but
if the file is large, GitHub and Streamlit Cloud handle it fine as long as
it's under 100MB. If you'd rather not commit the trained model file, you can
add `churn_model.pkl` to `.gitignore` and instead have Streamlit Cloud run
`train_model.py` on startup — ask me if you'd like that setup instead.

---

## Notes

- This is a portfolio/demo project. The model's predictions are only as good
  as the training data and should not be used for real business decisions
  without further validation, testing, and monitoring.
- The dataset used is the well-known [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
