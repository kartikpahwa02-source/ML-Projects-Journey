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

---

### 2. Post on LinkedIn
Upload **3 images** to your post:
1. The **Model Comparison + Actual vs. Predicted** side-by-side plot (put this first!).
2. Your **Correlation Heatmap**[cite: 1].
3. Your **Chi-Square Decision Table** (or the `results_df` metrics table)[cite: 1].

#### Updated LinkedIn Caption (Use `Ctrl + Shift + V` to paste)
```text
ML Build Log #1: End-to-End Medical Insurance Cost Prediction 📊

Kicking off a series where I’ll be documenting my machine learning projects from the fundamentals all the way to advanced, production-ready systems.

For this first build, I worked through the full ML pipeline on the Medical Insurance dataset (1,338 records)—focusing not just on model accuracy, but on statistically proving which features actually belong in the model.

What I built in this project:

🔹 EDA & Data Cleaning: Analyzed distributions, checked outliers, and removed duplicate records.

🔹 Feature Engineering & Scaling: Binned continuous BMI into standard clinical categories (Underweight, Normal, Overweight, Obese), encoded categorical variables, and standardized numerical features with StandardScaler.

🔹 Statistical Feature Selection: Filtered out noisy features using Pearson Correlation for numerical variables and Chi-Square Tests (α = 0.05) against quartile-binned charges for categorical features.

🔹 Model Benchmarking: Trained and evaluated Linear Regression, Ridge, Decision Tree, and Random Forest models using R², Adjusted R², MAE, and RMSE.

Key Takeaways from the Results:

• Smoking status is by far the strongest cost driver (r = 0.79, χ² = 848.2, p < 0.001).
• Linear & Ridge Regression plateaued at R² ≈ 0.80 because medical charges spike non-linearly when smoking and obesity overlap.
• Random Forest (max_depth=5) captured that non-linear interaction automatically—jumping to R² ≈ 0.89 and cutting the Mean Absolute Error nearly in half.

Full Jupyter Notebook and dataset are linked in the comments 👇

#MachineLearning #DataScience #EDA #FeatureEngineering #Python #BuildInPublic
```[cite: 1]

Hit **Post**, paste your GitHub folder URL in the first comment, and you're ready for Build Log #2!
