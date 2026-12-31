# 05 — Titanic Survival: Logistic Regression vs. KNN

Build Log #5 of my **ML Build Log** series — comparing a linear classifier (**Logistic Regression**) against a distance-based classifier (**K-Nearest Neighbors**) on the Titanic dataset.

## Dataset
* **Source:** `seaborn.load_dataset('titanic')`
* **Cleaned Shape:** 889 rows × 9 columns (`survived`, `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`, `alone`)

## Workflow
1. **Data Cleaning & Encoding:** Dropped redundant/high-missing columns, imputed missing `age` with mean, dropped 2 rows missing `embarked`, and encoded `sex` and `embarked` with `LabelEncoder`.
2. **Feature Scaling:** Applied `StandardScaler` to training and test sets so large-range features (`age`, `fare`) do not dominate KNN's Euclidean distance calculations.
3. **Hyperparameter Tuning:** Tested odd values of `K` (1–25) using an error-rate elbow curve to avoid tie votes and find the optimal neighbor count.
4. **Model Comparison:** Evaluated **Logistic Regression**, **KNN (k=5, Scaled)**, and **Tuned KNN (best K, Scaled)** side-by-side using Accuracy, Precision, Recall, F1-Score, and Confusion Matrices.

## Key Takeaway
* Feature scaling is essential for distance-based models like KNN, while Logistic Regression provides a strong, interpretable linear baseline without needing distance calculations.

## Tech Stack
* **Language:** Python
* **Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`
