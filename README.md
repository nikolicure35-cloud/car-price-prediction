# Used Car Price Prediction

A machine learning regression project that estimates used-car listing prices in USD from vehicle characteristics such as make, model, year, mileage, fuel type, and condition.

Built with Python and scikit-learn, the project covers exploratory data analysis (EDA), data cleaning, feature engineering, model benchmarking, evaluation, and inference using a saved preprocessing and regression pipeline.

## Key Results

| Metric | Result |
|---|---:|
| Cleaned dataset | 56,244 listings |
| Training / hold-out split | 44,995 / 11,249 |
| Models compared | 5 |
| Best model | Extra Trees Regressor |
| Mean Absolute Error (MAE) | $1,114.89 |
| Root Mean Squared Error (RMSE) | $2,726.85 |
| R² | 0.8866 |

Extra Trees achieved the lowest MAE on the shared hold-out split, explaining approximately 88.7% of the variance in listing prices on that split. Its MAE was approximately 49% lower than Ridge Regression's.

## Technology Stack

Python 3.10+ · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter · joblib

## Machine Learning Workflow

1. **Data cleaning:** normalize column names, remove invalid or non-positive target prices, and treat suspicious vehicle year, mileage, and engine displacement values as missing.
2. **Feature engineering:** derive vehicle age, engine displacement in liters, annual mileage, a high-mileage indicator, and a combined make/model feature.
3. **Preprocessing:** impute numeric values with medians and categorical values with the most frequent category; scale numeric features and one-hot encode categorical features. Unseen categories are handled at inference time.
4. **Training and benchmarking:** fit five regression models using the same 80/20 split (random seed 42). Fit learned preprocessing transformations on training data only through scikit-learn pipelines.
5. **Evaluation and selection:** compare MAE, MSE, RMSE, and R²; select the model with the lowest hold-out MAE.
6. **Inference:** save the selected fitted pipeline, feature schema, and reference year using joblib and reuse them to predict prices for new vehicles.

## Model Comparison

| Model | MAE (USD) | RMSE (USD) | R² |
|---|---:|---:|---:|
| **Extra Trees** | **1,115** | **2,727** | **0.887** |
| Random Forest | 1,150 | 2,807 | 0.880 |
| HistGradientBoosting | 1,264 | 2,856 | 0.876 |
| Decision Tree | 1,349 | 3,258 | 0.838 |
| Ridge Regression | 2,202 | 4,371 | 0.709 |

Results are from the committed [model comparison report](reports/model_comparison.csv) and [training summary](reports/training_summary.json). See [sample predictions](reports/sample_predictions.csv) for actual prices, predictions, and absolute errors.

MAE represents the average absolute prediction error in dollars, not a guaranteed error bound. The larger RMSE indicates that some predictions have substantially larger errors.

## Repository Structure

```text
car-price-prediction/
├── data/
│   └── cars.csv
├── notebooks/
│   └── 01_eda_and_modeling.ipynb
├── src/
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── model_comparison.py
│   ├── model_evaluation.py
│   └── predict.py
├── models/
│   └── car_price_model.joblib
├── reports/
│   ├── model_comparison.csv
│   ├── sample_predictions.csv
│   └── training_summary.json
├── requirements.txt
└── README.md
```

## Getting Started

Requires Python 3.10 or later.

```bash
git clone https://github.com/nikolicure35-cloud/car-price-prediction.git
cd car-price-prediction
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies, train the models, and inspect the results:

```bash
pip install -r requirements.txt
python src/model_training.py
python src/model_evaluation.py
python src/predict.py
```

Training performs cleaning and feature engineering automatically and generates the model and reports. To export a cleaned dataset separately, run `python src/data_cleaning.py`. To repeat the model comparison, run `python src/model_comparison.py`.

For exploratory analysis, open the [EDA and modeling notebook](notebooks/01_eda_and_modeling.ipynb) in Jupyter.

## Example Prediction

After training, run the example in `src/predict.py` or import the prediction function from the repository root:

```python
from src.predict import predict_price

car = {
    "make": "volkswagen",
    "model": "golf",
    "year": 2014,
    "condition": "with mileage",
    "mileage_km": 180000,
    "fuel_type": "diesel",
    "volume_cm3": 1600,
    "color": "black",
    "transmission": "mechanics",
    "drive_unit": "front-wheel drive",
    "segment": "c",
}

print(f"Estimated price: ${predict_price(car):,.2f}")
```

The output is an estimated listing price in USD. The prediction function also accepts the original CSV field names `mileage(kilometers)` and `volume(cm3)`. Do not supply the target price as an input.

## Limitations and Next Steps

- The dataset contains listing prices, not confirmed transaction prices.
- The model does not account for geographic location, service history, equipment, or detailed vehicle damage.
- Valid extreme prices are retained, which can contribute to large individual prediction errors.
- The same hold-out split is used for model selection and reporting; a separate final test set or nested cross-validation would provide a more independent performance estimate.
- Future improvements include temporal validation, hyperparameter tuning, and calibrated prediction intervals. Retraining results may vary with dependency versions and the reference year used for feature engineering.

This project is a portfolio demonstration of an end-to-end regression workflow, not a certified vehicle appraisal tool.

## Author

Uroš Nikolić — [GitHub](https://github.com/nikolicure35-cloud)
