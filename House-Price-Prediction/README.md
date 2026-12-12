# House Price Prediction Using Regression Models

A terminal-based Python machine learning project that estimates house prices using regression algorithms from scikit-learn.

## Features

- Dataset inspection and summary statistics
- Missing-value analysis
- Feature engineering (total bathrooms, house age, and total floor area)
- Correlation analysis and heatmap
- Training and comparison of Linear Regression, Decision Tree, Random Forest, and Gradient Boosting
- Evaluation using MAE, MSE, RMSE, and R²
- Saving the best-performing model
- Interactive terminal-based house price prediction

## Dataset

This project uses the **Kaggle House Prices – Advanced Regression Techniques** dataset.

Download `train.csv` from:
https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data

Place the downloaded file here:

```text
data/train.csv
```

The dataset must contain the target column `SalePrice` and the standard Kaggle feature columns used by this project.

> The Boston Housing dataset is no longer included in newer scikit-learn versions due to ethical concerns. The Kaggle dataset is used instead.

## Project structure

```text
House-Price-Prediction/
│
├── data/
│   └── train.csv
│
├── models/
│   ├── best_model.joblib       # generated after training
│   ├── model_results.csv       # generated after training
│   └── correlation_heatmap.png
│
├── main.py
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10 or later
- Internet connection to download the dataset and packages

## Installation and execution

Open a terminal in the project folder.

### 1. Create and activate a virtual environment (recommended)

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the dataset

Download `train.csv` from Kaggle and place it inside the `data` folder.

### 4. Run the program

```bash
python main.py
```

## Terminal menu

```text
==========================================================
             HOUSE PRICE PREDICTION SYSTEM
==========================================================
1. View Dataset Information
2. Perform Data Analysis
3. Show Correlation Analysis
4. Train Regression Models
5. Compare Model Performance
6. Predict House Price
7. Exit
==========================================================
Enter your choice (1-7):
```

### Menu options

| Option | Description |
|---|---|
| 1 | Displays dataset size, sample records, data types, and missing values. |
| 2 | Displays descriptive statistics and SalePrice summary. |
| 3 | Calculates correlations with SalePrice and saves a heatmap. |
| 4 | Splits the data, trains four regression models, evaluates them, and saves the best pipeline. |
| 5 | Displays the saved model comparison. |
| 6 | Takes house details from the user and predicts an estimated price. |
| 7 | Exits the program. |

## Machine learning workflow

```text
       Kaggle Housing Dataset
                 |
                 v
        Data Inspection
                 |
                 v
       Feature Engineering
                 |
                 v
      Missing Value Handling
                 |
                 v
        Correlation Analysis
                 |
                 v
        Train-Test Split
                 |
                 v
         Model Training
                 |
                 v
       Model Evaluation
                 |
                 v
       Select Best Model
                 |
                 v
         Save Model
                 |
                 v
      Terminal Price Prediction
```

## Feature engineering

The program creates three additional features:

- **TotalBathrooms:** combines full and half bathrooms, including basement bathrooms.
- **HouseAge:** calculates the age of the property using the year it was sold and the year it was built.
- **TotalSF:** combines basement, first-floor, and second-floor area.

The model uses a selected set of numerical features so the user can provide the required values through a manageable terminal form. Missing feature values in the training data are handled with median imputation.

## Regression algorithms

1. **Linear Regression:** models a linear relationship between property features and price.
2. **Decision Tree Regressor:** predicts using decision rules.
3. **Random Forest Regressor:** combines multiple decision trees.
4. **Gradient Boosting Regressor:** builds trees sequentially to improve prediction.

## Evaluation metrics

- **MAE:** average absolute prediction error. Lower is better.
- **MSE:** average squared prediction error. Lower is better.
- **RMSE:** square root of MSE, in the target's units. Lower is better.
- **R² Score:** measures the proportion of target variation explained by the model. Higher is generally better.

The model with the lowest test-set RMSE is saved as the best model. Results depend on the dataset and the train/test split.

## Important notes

- Train the models using option **4** before using option **6**.
- The trained pipeline is saved in `models/best_model.joblib`.
- Model comparison metrics are saved in `models/model_results.csv`.
- The correlation heatmap is saved in `models/correlation_heatmap.png`.
- The prediction form uses selected features. Its estimate is a machine-learning prediction, not an official property valuation.
- The prediction form asks for the year of sale/valuation and calculates `HouseAge` from that year and the construction year, matching the training feature logic.

## Future improvements

- Add Ridge and Lasso regression.
- Perform hyperparameter tuning with cross-validation.
- Add more property features, including location.
- Export individual predictions to CSV.
- Build a GUI or web version.

## Conclusion

This project demonstrates a complete introductory regression workflow: data preparation, feature engineering, correlation analysis, model training, model evaluation, model saving, and terminal-based prediction using Python and scikit-learn.
