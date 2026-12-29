# 04 — Titanic Survival Prediction (Logistic Regression)

Build Log #4 of my **ML Build Log** series — moving from Regression into Binary Classification using Logistic Regression on the classic Titanic dataset.

## Dataset
* **Source:** `seaborn.load_dataset('titanic')`
* **Original Shape:** 891 rows × 15 columns
* **Cleaned Shape:** 889 rows × 9 columns (`survived`, `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`, `alone`)

## Workflow
1. **Data Cleaning:** Dropped redundant/high-missing columns (`deck`, `embark_town`, `alive`, `class`, `who`, `adult_male`), imputed missing `age` values with the mean, and dropped 2 rows with missing `embarked` values.
2. **Encoding:** Applied `LabelEncoder` to `sex` and `embarked` and converted features to integer format.
3. **Modeling:** Trained a `LogisticRegression` classifier on an 80/20 train-test split (`random_state=42`).
4. **Evaluation:** Assessed performance using Accuracy, Confusion Matrix, Precision, Recall, and F1-score.

## Results (Test Set — 178 Passengers)
* **Accuracy:** `80.34%`
* **Confusion Matrix:** `[[90, 19], [16, 53]]`
* **Not Survived (0):** Precision `0.85` | Recall `0.83` | F1 `0.84`
* **Survived (1):** Precision `0.74` | Recall `0.77` | F1 `0.75`

## Tech Stack
* **Language:** Python
* **Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`
