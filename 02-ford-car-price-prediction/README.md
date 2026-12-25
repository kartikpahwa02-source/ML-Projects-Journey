# 03 — Ford Car Price Prediction (Linear Regression)

Build Log #3 of my **ML Build Log** series — covering EDA, feature encoding, scaling, and Multiple Linear Regression on the Ford Used Car dataset.

## Dataset
* **Source:** `ford.csv`
* **Shape:** 17,966 rows × 9 columns (`model`, `year`, `price`, `transmission`, `mileage`, `fuelType`, `tax`, `mpg`, `engineSize`)
* **Data Quality:** 0 missing values

## Workflow
1. **Exploratory Data Analysis (EDA):** Visualized `price` distribution, correlation heatmap, and relationships with `year`, `mileage`, `engineSize`, `transmission`, `fuelType`, and `model`.
2. **Encoding & Scaling:** Compared **One-Hot Encoding** vs. **Label Encoding** for categorical features (`model`, `transmission`, `fuelType`) and standardized numerical columns (`year`, `mileage`, `tax`, `mpg`, `engineSize`) using `StandardScaler`.
3. **Modeling:** Trained and evaluated a **Linear Regression** model on an 80/20 train-test split using $R^2$ and Adjusted $R^2$[cite: 5].

## Key Findings
* **Strongest Price Drivers:** `year`, `engineSize`, and `mileage` show the clearest impact on used car pricing[cite: 5].
* **Encoding Matters:** One-Hot Encoding prevents the model from assuming false ordinal relationships between car models or fuel types.

## Tech Stack
* **Language:** Python
* **Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`[cite: 5]
