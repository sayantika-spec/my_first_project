"""
House Price Prediction Using Regression Models
Terminal-based machine learning project.

Dataset:
Kaggle House Prices - Advanced Regression Techniques
Place train.csv inside the data/ directory.
"""

from pathlib import Path
import sys
import warnings

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "train.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
RESULTS_PATH = MODEL_DIR / "model_results.csv"
HEATMAP_PATH = MODEL_DIR / "correlation_heatmap.png"

# Features selected because they are useful and can be entered easily
# through the terminal prediction form.
BASE_FEATURES = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "FullBath",
    "BedroomAbvGr",
    "YearBuilt",
    "LotArea",
    "TotRmsAbvGrd",
]
ENGINEERED_FEATURES = ["TotalBathrooms", "HouseAge", "TotalSF"]
FEATURES = BASE_FEATURES + ENGINEERED_FEATURES
TARGET = "SalePrice"


def print_header():
    print("\n" + "=" * 58)
    print("             HOUSE PRICE PREDICTION SYSTEM")
    print("=" * 58)


def pause():
    input("\nPress Enter to return to the main menu...")


def load_dataset():
    if not DATA_PATH.exists():
        print("\nDataset not found!")
        print(f"Please place the Kaggle train.csv file here:\n{DATA_PATH}")
        return None

    try:
        data = pd.read_csv(DATA_PATH)
        if TARGET not in data.columns:
            print(f"\nThe dataset must contain a '{TARGET}' column.")
            return None
        return data
    except Exception as error:
        print(f"\nCould not read the dataset: {error}")
        return None


def create_features(data):
    """Create derived features without changing the original dataframe."""
    df = data.copy()

    # Total bathrooms: full bathrooms count as 1, half bathrooms as 0.5.
    df["TotalBathrooms"] = (
        df.get("FullBath", 0).fillna(0)
        + 0.5 * df.get("HalfBath", 0).fillna(0)
        + df.get("BsmtFullBath", 0).fillna(0)
        + 0.5 * df.get("BsmtHalfBath", 0).fillna(0)
    )

    # Age of the house when it was sold.
    if "YrSold" in df.columns and "YearBuilt" in df.columns:
        df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
    elif "YearBuilt" in df.columns:
        df["HouseAge"] = 2026 - df["YearBuilt"]
    else:
        df["HouseAge"] = pd.NA

    # Total usable floor area.
    df["TotalSF"] = (
        df.get("TotalBsmtSF", 0).fillna(0)
        + df.get("1stFlrSF", 0).fillna(0)
        + df.get("2ndFlrSF", 0).fillna(0)
    )

    # Make sure all model columns exist, even if a different compatible
    # housing CSV is supplied.
    for column in BASE_FEATURES:
        if column not in df.columns:
            df[column] = pd.NA

    return df


def show_dataset_information():
    data = load_dataset()
    if data is None:
        return

    print("\nDATASET INFORMATION")
    print("-" * 58)
    print(f"Number of rows    : {data.shape[0]}")
    print(f"Number of columns : {data.shape[1]}")
    print("\nFirst five records:")
    print(data.head().to_string(index=False))
    print("\nColumn data types:")
    print(data.dtypes.to_string())
    print("\nMissing values (top 15):")
    missing = data.isnull().sum().sort_values(ascending=False)
    print(missing.head(15).to_string())


def perform_data_analysis():
    data = load_dataset()
    if data is None:
        return

    print("\nDATA ANALYSIS")
    print("-" * 58)
    print("\nSummary statistics:")
    print(data.describe(include="all").transpose().head(25).to_string())
    print(f"\nAverage sale price : {data[TARGET].mean():,.2f}")
    print(f"Median sale price  : {data[TARGET].median():,.2f}")
    print(f"Minimum sale price : {data[TARGET].min():,.2f}")
    print(f"Maximum sale price : {data[TARGET].max():,.2f}")


def perform_correlation_analysis():
    data = load_dataset()
    if data is None:
        return

    engineered = create_features(data)
    numeric = engineered.select_dtypes(include="number")
    if TARGET not in numeric.columns:
        print("Target column is not numeric; correlation cannot be calculated.")
        return

    correlations = numeric.corr(numeric_only=True)[TARGET].drop(TARGET)
    correlations = correlations.sort_values(key=abs, ascending=False)

    print("\nFEATURE CORRELATION WITH SALE PRICE")
    print("-" * 58)
    print(correlations.head(15).round(3).to_string())

    try:
        MODEL_DIR.mkdir(exist_ok=True)
        plt.figure(figsize=(12, 8))
        selected = correlations.head(12).index.tolist() + [TARGET]
        sns.heatmap(
            engineered[selected].corr(numeric_only=True),
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            linewidths=0.5,
        )
        plt.title("Correlation Heatmap - Important Features")
        plt.tight_layout()
        plt.savefig(HEATMAP_PATH, dpi=150)
        plt.show()
        print(f"\nHeatmap saved to: {HEATMAP_PATH}")
    except Exception as error:
        print(f"\nCould not display/save heatmap: {error}")


def prepare_training_data(data):
    engineered = create_features(data)

    # The model uses the same columns that are requested during prediction.
    X = engineered[FEATURES].copy()
    y = pd.to_numeric(engineered[TARGET], errors="coerce")

    valid_rows = y.notna()
    X = X.loc[valid_rows]
    y = y.loc[valid_rows]

    for column in FEATURES:
        X[column] = pd.to_numeric(X[column], errors="coerce")

    return X, y


def build_models():
    numeric_preprocessing = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessing = ColumnTransformer(
        transformers=[("numeric", numeric_preprocessing, FEATURES)]
    )

    estimators = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=12, min_samples_leaf=3, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=250, max_depth=None, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=2,
            random_state=42
        ),
    }

    return {
        name: Pipeline(
            steps=[
                ("preprocessing", preprocessing),
                ("regressor", estimator),
            ]
        )
        for name, estimator in estimators.items()
    }


def train_models():
    data = load_dataset()
    if data is None:
        return

    X, y = prepare_training_data(data)
    if len(X) < 10:
        print("The dataset has too few valid rows to train a model.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    print("\nTRAINING REGRESSION MODELS...")
    print("-" * 58)
    models = build_models()
    results = []
    fitted_models = {}

    for name, model in models.items():
        print(f"Training {name}...")
        try:
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            mae = mean_absolute_error(y_test, predictions)
            mse = mean_squared_error(y_test, predictions)
            rmse = mse ** 0.5
            r2 = r2_score(y_test, predictions)

            results.append(
                {"Model": name, "MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}
            )
            fitted_models[name] = model
        except Exception as error:
            print(f"  Could not train {name}: {error}")

    if not results:
        print("No model could be trained. Check the dataset columns.")
        return

    results_df = pd.DataFrame(results).sort_values("RMSE")
    best_name = results_df.iloc[0]["Model"]
    best_model = fitted_models[best_name]

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "features": FEATURES,
        },
        MODEL_PATH,
    )
    results_df.to_csv(RESULTS_PATH, index=False)

    print("\nMODEL PERFORMANCE (TEST DATA)")
    print("-" * 78)
    print(results_df.to_string(index=False, formatters={
        "MAE": "{:,.2f}".format,
        "MSE": "{:,.2f}".format,
        "RMSE": "{:,.2f}".format,
        "R2": "{:.4f}".format,
    }))
    print("-" * 78)
    print(f"Best model (lowest RMSE): {best_name}")
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved comparison to: {RESULTS_PATH}")


def compare_model_performance():
    if not RESULTS_PATH.exists():
        print("\nNo model results found. Please train the models first (option 4).")
        return

    results = pd.read_csv(RESULTS_PATH).sort_values("RMSE")
    print("\nMODEL COMPARISON")
    print("-" * 78)
    print(results.to_string(index=False, formatters={
        "MAE": "{:,.2f}".format,
        "MSE": "{:,.2f}".format,
        "RMSE": "{:,.2f}".format,
        "R2": "{:.4f}".format,
    }))
    print("\nLower MAE/RMSE is better. A higher R2 is generally better.")


def ask_number(prompt, minimum=None, maximum=None, integer=False):
    while True:
        raw = input(prompt).strip()
        try:
            value = int(raw) if integer else float(raw)
            if minimum is not None and value < minimum:
                print(f"Please enter a value greater than or equal to {minimum}.")
                continue
            if maximum is not None and value > maximum:
                print(f"Please enter a value less than or equal to {maximum}.")
                continue
            return value
        except ValueError:
            print("Invalid input. Please enter a valid number.")


def predict_house_price():
    if not MODEL_PATH.exists():
        print("\nNo trained model found. Please choose option 4 first.")
        return

    try:
        saved = joblib.load(MODEL_PATH)
        model = saved["model"]
        model_name = saved["model_name"]
    except Exception as error:
        print(f"Could not load the saved model: {error}")
        return

    print("\nENTER HOUSE DETAILS")
    print("-" * 58)
    print("Enter the property details below.")
    values = {
        "OverallQual": ask_number("Overall quality (1-10): ", 1, 10, True),
        "GrLivArea": ask_number("Above-ground living area (sq ft): ", 1, None),
        "GarageCars": ask_number("Garage capacity (number of cars): ", 0, 10, True),
        "TotalBsmtSF": ask_number("Total basement area (sq ft): ", 0, None),
        "FullBath": ask_number("Number of full bathrooms: ", 0, 10, True),
        "BedroomAbvGr": ask_number("Bedrooms above ground: ", 0, 20, True),
        "YearBuilt": ask_number("Year the house was built: ", 1800, 2026, True),
        "YearSold": ask_number("Year of sale / valuation: ", 1800, 2100, True),
        "LotArea": ask_number("Lot area (sq ft): ", 1, None),
        "TotRmsAbvGrd": ask_number("Rooms above ground (excluding bathrooms): ", 1, 30, True),
    }

    # For a newly entered property, assume no additional half or basement
    # bathrooms unless included in the simple terminal form.
    values["TotalBathrooms"] = values["FullBath"]
    values["HouseAge"] = values["YearSold"] - values["YearBuilt"]
    values["TotalSF"] = values["TotalBsmtSF"] + values["GrLivArea"]

    input_df = pd.DataFrame([values], columns=FEATURES)
    try:
        predicted_price = model.predict(input_df)[0]
        print("\n" + "-" * 58)
        print(f"Model used             : {model_name}")
        print(f"Estimated house price  : {predicted_price:,.2f}")
        print("-" * 58)
        print("Note: This is an estimated value, not an official market valuation.")
    except Exception as error:
        print(f"Prediction failed: {error}")


def main():
    while True:
        print_header()
        print("1. View Dataset Information")
        print("2. Perform Data Analysis")
        print("3. Show Correlation Analysis")
        print("4. Train Regression Models")
        print("5. Compare Model Performance")
        print("6. Predict House Price")
        print("7. Exit")
        print("=" * 58)

        choice = input("Enter your choice (1-7): ").strip()

        if choice == "1":
            show_dataset_information()
            pause()
        elif choice == "2":
            perform_data_analysis()
            pause()
        elif choice == "3":
            perform_correlation_analysis()
            pause()
        elif choice == "4":
            train_models()
            pause()
        elif choice == "5":
            compare_model_performance()
            pause()
        elif choice == "6":
            predict_house_price()
            pause()
        elif choice == "7":
            print("\nThank you for using House Price Prediction System!")
            print("Exiting...")
            break
        else:
            print("\nInvalid choice. Please enter a number from 1 to 7.")


if __name__ == "__main__":
    main()
