# ML-Projects-Journey
# 01 — Medical Insurance Cost: EDA & Statistical Feature Selection

Part 1 of my **ML Build Log** series. This notebook focuses on exploratory data analysis, data cleaning, feature engineering, and statistically backed feature selection on the Medical Insurance dataset before model training.

## Dataset
* **Source:** `insurance.csv`
* **Original Shape:** 1,338 rows × 7 columns (`age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`)
* **Cleaned Shape:** 1,337 rows (1 duplicate removed, 0 missing values)

## Workflow
1. **Exploratory Data Analysis (EDA):** Visualized numerical distributions (histograms + KDE), checked outliers (boxplots), and plotted a correlation heatmap.
2. **Data Cleaning & Encoding:** Removed duplicate records, binary-mapped `sex` (`is_female`) and `smoker` (`is_smoker`), and one-hot encoded `region`.
3. **Feature Engineering:** Binned continuous `bmi` into standard health categories (`Underweight`, `Normal`, `Overweight`, `Obese`) and one-hot encoded them.
4. **Feature Scaling:** Standardized `age`, `bmi`, and `children` using `StandardScaler`.
5. **Statistical Feature Selection:**
   * **Pearson Correlation** to measure linear relationships with `charges`.
   * **Chi-Square Test ($\alpha = 0.05$)** against quartile-binned `charges` to filter categorical features.

## Key Findings
* **Strongest Predictor:** Smoking status (`is_smoker`) dominates insurance costs ($r = 0.787$, $\chi^2 = 848.22$, $p < 0.001$).
* **Moderate Numerical Drivers:** `age` ($r = 0.298$) and `bmi` ($r = 0.198$).
* **Feature Reduction:** Most regional and non-obese BMI dummy variables failed the Chi-Square significance test and were dropped, leaving a compact final feature set (`age`, `is_female`, `bmi`, `children`, `is_smoker`, `region_southeast`, `bmi_category_Obese`).

## Tech Stack
* **Language:** Python
* **Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `scipy`

## Next Steps (Part 2)
* Train and compare regression models (Linear Regression, Ridge/Lasso, Random Forest, XGBoost) on the selected features to predict medical charges.
```[cite: 1]
