
# =====================================================
# GAS TURBINE EMISSIONS PREDICTION
# PART B: MODEL TRAINING AND EVALUATION
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.base import clone

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import warnings
warnings.filterwarnings('ignore')


# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "Data" / "raw" / "Gas_Turbine_Dataset.csv"

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. LOAD DATASET
# =====================================================

df = pd.read_csv(DATA_PATH)

df['Timestamp'] = pd.to_datetime(
    df['Timestamp'],
    format='%d-%m-%Y %H:%M',
    errors='coerce'
)

# Remove invalid timestamps
df = df.dropna(subset=['Timestamp'])

# Sort records chronologically
df = df.sort_values('Timestamp').reset_index(drop=True)

print("\nDataset Loaded Successfully")
print("Dataset Shape:", df.shape)


# =====================================================
# 3. INPUT AND TARGET VARIABLES
# =====================================================

features = [
    'AT', 'AP', 'AH', 'AFDP', 'GTEP',
    'TIT', 'TAT', 'TEY', 'CDP'
]

targets = ['CO', 'NOX']

X = df[features]


# =====================================================
# 4. CHRONOLOGICAL DATA SPLITTING
# =====================================================

total_records = len(df)

train_end = int(total_records * 0.70)

validation_end = int(total_records * 0.85)

# First 70% for training
X_train = X.iloc[:train_end]

# Next 15% for validation
X_val = X.iloc[train_end:validation_end]

# Last 15% for testing
X_test = X.iloc[validation_end:]

print("\n========== DATA SPLITTING ==========")

print("Total Records:", total_records)
print("Training Records:", len(X_train))
print("Validation Records:", len(X_val))
print("Testing Records:", len(X_test))

print("\nTraining Period:")
print(df['Timestamp'].iloc[0], "to",
      df['Timestamp'].iloc[train_end - 1])

print("\nValidation Period:")
print(df['Timestamp'].iloc[train_end], "to",
      df['Timestamp'].iloc[validation_end - 1])

print("\nTesting Period:")
print(df['Timestamp'].iloc[validation_end], "to",
      df['Timestamp'].iloc[-1])


# =====================================================
# 5. DEFINE MACHINE LEARNING MODELS
# =====================================================

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
}


# =====================================================
# 6. MODEL EVALUATION FUNCTION
# =====================================================

def evaluate_model(model, X_data, y_data):

    predictions = model.predict(X_data)

    mae = mean_absolute_error(
        y_data, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_data, predictions)
    )

    r2 = r2_score(
        y_data, predictions
    )

    return mae, rmse, r2, predictions


# =====================================================
# 7. TRAIN AND COMPARE MODELS
# =====================================================

final_results = []

for target in targets:

    print("\n========================================")
    print("PREDICTION TARGET:", target)
    print("========================================")

    # Select target column
    y = df[target]

    y_train = y.iloc[:train_end]
    y_val = y.iloc[train_end:validation_end]
    y_test = y.iloc[validation_end:]

    validation_results = {}

    # Train both algorithms
    for model_name, algorithm in models.items():

        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('model', clone(algorithm))
        ])

        # Train using training data only
        pipeline.fit(X_train, y_train)

        # Evaluate using validation data
        mae, rmse, r2, predictions = evaluate_model(
            pipeline, X_val, y_val
        )

        validation_results[model_name] = {
            'pipeline': pipeline,
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2
        }

        print("\nModel:", model_name)
        print("Validation MAE:", round(mae, 4))
        print("Validation RMSE:", round(rmse, 4))
        print("Validation R2:", round(r2, 4))

    # Select model with lowest validation RMSE
    best_model_name = min(
        validation_results,
        key=lambda name: validation_results[name]['RMSE']
    )

    print("\nSelected Model:", best_model_name)

    # Get selected model
    best_pipeline = validation_results[
        best_model_name
    ]['pipeline']

    # Refit selected model using training + validation data
    X_train_val = pd.concat([X_train, X_val])

    y_train_val = pd.concat([y_train, y_val])

    best_pipeline.fit(X_train_val, y_train_val)

    # Evaluate on final test data
    test_mae, test_rmse, test_r2, test_predictions = evaluate_model(
        best_pipeline, X_test, y_test
    )

    print("\n========== FINAL TEST PERFORMANCE ==========")

    print("Target:", target)
    print("Selected Model:", best_model_name)

    print("Test MAE:", round(test_mae, 4))
    print("Test RMSE:", round(test_rmse, 4))
    print("Test R2:", round(test_r2, 4))

    # Save trained model
    model_path = MODEL_DIR / f"{target.lower()}_model.pkl"

    joblib.dump(best_pipeline, model_path)

    print("\nModel Saved:", model_path)

    # Store final results
    final_results.append({
        'Target': target,
        'Best Model': best_model_name,
        'Test MAE': test_mae,
        'Test RMSE': test_rmse,
        'Test R2': test_r2
    })

    # =================================================
    # 8. ACTUAL VS PREDICTED GRAPH
    # =================================================

    test_timestamps = df['Timestamp'].iloc[validation_end:]

    plt.figure(figsize=(14, 5))

    plt.plot(
        test_timestamps,
        y_test.values,
        label='Actual',
        linewidth=1
    )

    plt.plot(
        test_timestamps,
        test_predictions,
        label='Predicted',
        linewidth=1
    )

    plt.title(f"Actual vs Predicted {target}")

    plt.xlabel("Timestamp")
    plt.ylabel(f"{target} (mg/m3)")

    plt.legend()
    plt.xticks(rotation=45)

    plt.tight_layout()

    graph_path = OUTPUT_DIR / f"{target}_actual_vs_predicted.png"

    plt.savefig(graph_path)

    plt.close()

    print("Graph Saved:", graph_path)


# =====================================================
# 9. FINAL MODEL COMPARISON
# =====================================================

results_df = pd.DataFrame(final_results)

print("\n========================================")
print("FINAL MODEL PERFORMANCE")
print("========================================")

print(results_df.to_string(index=False))

# Save results to CSV
results_path = OUTPUT_DIR / "model_evaluation_results.csv"

results_df.to_csv(results_path, index=False)

print("\nEvaluation Results Saved:", results_path)

print("\n========== MODEL TRAINING COMPLETED ==========")
