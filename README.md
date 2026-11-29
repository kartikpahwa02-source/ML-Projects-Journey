# 01 — Medical Insurance Cost Prediction (End-to-End ML)

Build Log #1 of my **ML Build Log** series — covering exploratory data analysis, statistical feature selection, and regression model benchmarking on the Medical Insurance dataset.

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
   * **Pearson Correlation** for linear relationships with `charges`.
   * **Chi-Square Test ($\alpha = 0.05$)** against quartile-binned `charges` to filter categorical features.
6. **Model Training & Benchmarking:** Evaluated Linear Regression, Ridge Regression, Decision Tree, and Random Forest using $R^2$, Adjusted $R^2$, MAE, and RMSE.

## Key Findings
* **Strongest Predictor:** Smoking status (`is_smoker`) dominates medical charges ($r = 0.787$, $\chi^2 = 848.22$, $p < 0.001$).
* **Non-Linearity Matters:** Linear and Ridge Regression plateau at $R^2 \approx 0.80$, whereas Random Forest (`max_depth=5`) captures the non-linear jump between smoking and obesity, reaching $R^2 \approx 0.89$ and cutting MAE nearly in half.

## Tech Stack
* **Language:** Python
* **Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `scipy`
```[cite: 1]

