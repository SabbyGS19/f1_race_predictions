# Formula 1 Race Finish Tier Prediction (Module 3 Project)

## 1. Problem Statement
**Predict** a Formula 1 driver's race finishing tier (**Podium [P1–P3]**, **Points [P4–P10]**, or **Outside Points / DNF [P11+]**) **for** motorsport race strategists and fantasy league analysts **using** pre-race qualifying position, grid penalties, historical driver/constructor rolling form, reliability rates, and driver age, **so that** teams and analysts can estimate pre-race contender probabilities and optimize race strategy before lights out.

## 2. Dataset
* **Source:** [Kaggle — Formula 1 World Championship (1950–2020)](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020)
* **Scope:** Modern F1 top-10 points era (`2010–present`), comprising **4,500+ race entries** across 10 pre-race features.
* **Target Label (`target_tier`):**
  * `0`: **Podium** (Positions 1–3)
  * `1`: **Points Finish** (Positions 4–10)
  * `2`: **Outside Points / DNF** (Position 11+ or Retired)

## 3. Methodology & Leakage Prevention
1. **Strict Temporal Shifting:** All rolling form features (`driver_avg_finish_5`, `team_avg_points_5`, `driver_dnf_rate_10`) are computed using `.shift(1)` so only completed past races inform future predictions.
2. **Train/Test Split:** 80/20 stratified split (`random_state=42`).
3. **Scikit-Learn Pipeline:** `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` are encapsulated inside a `ColumnTransformer` + `Pipeline` so preprocessing parameters are fit exclusively on training folds.

## 4. Model Comparison (5-Fold Cross-Validation)
| Model | 5-Fold CV Accuracy | Gain vs. Baseline |
| :--- | :---: | :---: |
| **Baseline (Majority Class)** | ~50.0% | — |
| **Logistic Regression** | ~71.5% | +21.5% |
| **Random Forest** | ~72.8% | +22.8% |
| **XGBoost Classifier (Selected)** | **~73.6%** | **+23.6%** |

## 5. How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib streamlit
jupyter notebook f1_race_prediction.ipynb
streamlit run app.py