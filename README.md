# 🎓 Smart Outcome Predictor

An ensemble-learning project that predicts two outcomes for students on an online learning platform:

- **Classification:** will the student successfully **complete the course**? (`completion_status`)
- **Regression:** what will the student's **final score** be? (`final_score`)

The project compares bagging, boosting, voting and stacking methods in a Jupyter notebook, then deploys the chosen models in an interactive **Streamlit** web app.

---

## 📌 Table of Contents

- [Problem Statement](#-problem-statement)
- [Dataset](#-dataset)
- [Project Workflow](#-project-workflow)
- [Models Implemented](#-models-implemented)
- [Evaluation Metrics](#-evaluation-metrics)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Streamlit App](#-streamlit-app)
- [Troubleshooting](#-troubleshooting)
- [Tech Stack](#-tech-stack)

---

## 🧩 Problem Statement

An EdTech analytics company wants a **Smart Outcome Predictor** that can:

1. Predict whether a student will complete an online course (classification).
2. Predict the student's final performance score (regression).

The goal is to show how ensemble methods improve generalization, stability and performance compared with a single base model.

## 📊 Dataset

`Smart_Outcome_Predictor_Dataset_5200.xlsx` contains **5,200 student records** and **19 columns**, covering:

| Category | Examples |
|---|---|
| Demographics | age, country/region, device type, educational background |
| Learning behaviour | sessions attended, time spent studying, videos watched, quiz attempts, assignments submitted, attendance rate |
| Course info | course start date |
| Targets | `completion_status` (classification), `final_score` (regression) |

`student_id` is dropped before training.

> Place the dataset file in the project root and update the path in the notebook's *Data Acquisition* cell if needed.

## 🔄 Project Workflow

1. **Data acquisition**: load the Excel dataset and check for missing values.
2. **Feature/target split**: separate features from `completion_status` and `final_score`.
3. **Train–test split**: 80/20 split with `random_state=42`.
4. **Preprocessing**
   - `course_start_date` is converted to `course_year`, `course_month` and `course_day`.
   - Numeric columns: median imputation.
   - Categorical columns: most-frequent imputation, then one-hot encoding.
   - Standard scaling (during the experimentation phase).
5. **Model building**: bagging, boosting, voting and stacking, each compared with a single decision tree baseline.
6. **Evaluation and comparison**: the best model per task is selected.
7. **Deployment**: the final preprocessing and model are wrapped in scikit-learn `Pipeline`s, saved with `joblib`, and served via Streamlit.

## 🤖 Models Implemented

| Technique | Classification | Regression |
|---|---|---|
| Baseline | Decision Tree | Decision Tree |
| Bagging | `BaggingClassifier` (100 trees, OOB score) | `BaggingRegressor` (100 trees, OOB score) |
| Boosting | `AdaBoostClassifier`, `XGBClassifier` | `AdaBoostRegressor`, `XGBRegressor` |
| Voting | Hard and soft voting (Logistic Regression, Decision Tree, Random Forest, AdaBoost) | n/a |
| Stacking | `StackingClassifier` (meta-learner: Logistic Regression) | `StackingRegressor` (meta-learner: Linear Regression) |

The notebook also includes an analysis of how AdaBoost's performance changes as the number of weak learners grows (1, 10, 20, 50, 100).

**Models used in the deployed app**

- Classification: `AdaBoostClassifier` (100 estimators, learning rate 0.5)
- Regression: `XGBRegressor` (500 estimators, learning rate 0.05, max depth 6)

## 📏 Evaluation Metrics

- **Classification:** Accuracy, Precision, Recall, F1-Score, ROC-AUC
- **Regression:** MAE, RMSE, R² Score

Run the final comparison cells in the notebook to see the full results table and the best-performing model for each task.

## 📁 Project Structure

```
.
├── pr5.ipynb                                   # Experiments, model comparison, model saving
├── app.py                                      # Streamlit web app
├── Smart_Outcome_Predictor_Dataset_5200.xlsx   # Dataset
├── models/
│   ├── classification_model.pkl                # Saved classification pipeline
│   ├── regression_model.pkl                    # Saved regression pipeline
│   └── metadata.json                           # Columns, defaults, category options, class labels
├── requirements.txt
└── README.md
```

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

**`requirements.txt`** (suggested)

```
pandas
numpy
scikit-learn
xgboost
joblib
openpyxl
streamlit
jupyter
```

> 💡 For best results, pin the exact versions from the environment where you trained the models (`pip freeze > requirements.txt`).

## ▶️ Usage

### 1. Train and save the models

Open `pr5.ipynb` in Jupyter or VS Code and run all cells. The final *Streamlit Model Saving Code* cell creates the `models/` folder with the two pipelines and `metadata.json`.

### 2. Launch the app

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal (usually http://localhost:8501).

## 🖥️ Streamlit App

The app loads the saved pipelines and builds its input form from `metadata.json`:

- A **date picker** for the course start date (converted to year, month and day automatically)
- **Number inputs** for numeric features, defaulting to the training medians
- **Dropdowns** for categorical features
- Output: **predicted completion status** with confidence, a **class probability chart**, and the **predicted final score**

## 🛠️ Troubleshooting

**`TypeError: __cinit__() takes exactly 4 positional arguments` / `InconsistentVersionWarning`**
The `.pkl` files were saved with a different scikit-learn version than the one loading them. Either install the same scikit-learn version used for training, or re-run the saving cell in the notebook using the same environment that runs the app.

**`missing ScriptRunContext` warnings**
Run the app with `streamlit run app.py`, not `python app.py`.

## 🧰 Tech Stack

- Python
- pandas, NumPy
- scikit-learn
- XGBoost
- joblib
- Streamlit
- Jupyter Notebook
