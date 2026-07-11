# 🚢 Titanic Survival Prediction

Predicting passenger survival on the Titanic using exploratory data analysis, feature engineering, and machine learning — built end-to-end in a Jupyter Notebook and submitted to Kaggle's *Titanic: Machine Learning from Disaster* competition.

**Kaggle Public Score: 0.7799** | **Cross-Validation Accuracy: 83.4%**

---

## 📌 Project Overview

This project analyzes the passenger manifest from the RMS Titanic to identify the key factors that influenced survival, then builds a classification model to predict survival outcomes on unseen passenger data. The workflow follows a complete, production-style ML pipeline: data exploration → feature engineering → missing-value imputation → model benchmarking → hyperparameter tuning → final prediction.

## 🎯 Objective

Given passenger attributes (class, sex, age, fare, etc.), predict whether a passenger survived (1) or did not survive (0), and submit predictions to Kaggle's leaderboard.

## 🗂️ Dataset

- **Source:** [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic)
- **Training set:** 891 passengers with known outcomes
- **Test set:** 418 passengers (outcomes predicted by this model)
- **Features:** Passenger class, name, sex, age, siblings/spouses aboard, parents/children aboard, ticket, fare, cabin, port of embarkation

## 🔍 Exploratory Data Analysis

Key patterns uncovered before modeling:

| Feature | Insight |
|---|---|
| **Sex** | Women survived at ~74% vs. men at ~19% |
| **Pclass** | 1st class survival (~63%) nearly triple that of 3rd class (~24%) |
| **Embarked** | Passengers from Cherbourg (C) had the highest survival rate |
| **Age** | Children under 12 had notably higher survival odds |

These findings directly shaped the feature engineering strategy below.

## 🛠️ Feature Engineering

Raw columns were transformed into more predictive features:

- **`Title`** — extracted from passenger names (Mr/Mrs/Miss/Master/Rare), capturing age and social-status signals that raw `Sex` misses (e.g., `Master` → young boys survived at ~58% vs. `Mr` at ~16%)
- **`FamilySize`** & **`IsAlone`** — derived from siblings/spouses + parents/children aboard
- **`Deck`** — extracted from cabin number (missing cabins flagged as `Unknown`)
- **`TicketGroup`** — number of passengers sharing a ticket number, as a proxy for group travel
- **`AgeBin`** / **`FareBin`** — binned continuous variables to reduce noise and overfitting

## 🧩 Handling Missing Data

- **Age** (177 missing in train, 86 in test) → imputed using the median age grouped by `Title` and `Pclass`, rather than a single overall median
- **Embarked** (2 missing) → imputed with the mode
- **Fare** (1 missing in test) → imputed with the median fare for that passenger's `Pclass`

## 🤖 Modeling & Evaluation

Five algorithms were benchmarked using **5-fold stratified cross-validation** to get a robust estimate of generalization performance:

| Model | CV Accuracy |
|---|---|
| Logistic Regression | 81.0% |
| SVC (RBF kernel) | 82.9% |
| Gradient Boosting | 83.3% |
| **Random Forest (tuned)** | **83.4%** |
| KNN | 79.5% |

**Random Forest** was selected and further optimized via `GridSearchCV` across `n_estimators`, `max_depth`, `min_samples_split`, and `min_samples_leaf`.

### Top Predictive Features
1. `Sex` (36.6%)
2. `Title` (19.1%)
3. `Pclass` (11.6%)
4. `Deck` (8.0%)

## 📁 Repository Structure

```
titanic-survival-prediction/
├── data/
│   ├── train.csv                          # Training data (891 passengers)
│   └── test.csv                           # Test data (418 passengers)
├── Titanic_Survival_Prediction.ipynb      # Full analysis & modeling notebook
├── submission.csv                         # Final Kaggle predictions
└── README.md
```

## ⚙️ Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `Matplotlib` · `Seaborn` · `Jupyter Notebook`

## ▶️ How to Run

```bash
# Clone the repository
git clone https://github.com/yourusername/titanic-survival-prediction.git
cd titanic-survival-prediction

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn jupyter

# Launch the notebook
jupyter notebook Titanic_Survival_Prediction.ipynb
```
Run all cells to reproduce the analysis and regenerate `submission.csv`.

## 📈 Results

- **Cross-validation accuracy:** 83.4%
- **Kaggle public leaderboard score:** 0.7799
- Outperformed the naive baseline (predict all women survive, ~0.766) by feature engineering and ensemble tree-based modeling

## 🚀 Future Improvements

- Incorporate gradient boosting libraries (XGBoost, LightGBM) for potential accuracy gains
- Engineer interaction features (e.g., `Sex × Pclass`)
- Build a stacked ensemble combining tree-based and linear models
- Deploy the model as a simple web app (Streamlit/Flask) for interactive predictions

## 👩‍💻 Author

**Khushi Malviya**
B.Tech CSE, VIT Bhopal University | Aspiring Data Scientist / Data Analyst
Pursuing Advanced Certification in Data Science & AI, iHUB IIT Roorkee

---

⭐ If you found this project useful, consider giving it a star!
