# Gas Turbine Emission Prediction System

## Project Overview

This project analyzes gas turbine operating data and builds machine learning models to estimate two emissions:

- Carbon Monoxide (CO)
- Nitrogen Oxides (NOX)

It also includes a Streamlit dashboard where a user can enter turbine operating parameters, obtain CO and NOX predictions, and compare the predictions with illustrative thresholds.

**Important:** The threshold values used in the dashboard (CO = 10 mg/m³ and NOX = 80 mg/m³) are assignment defaults for demonstration. They are not presented as regulatory limits. Model predictions are estimates, not direct sensor measurements or safety certifications.

## Dataset

Place the supplied dataset at:

```text
Data/raw/Gas_Turbine_Dataset.csv
```

The project uses these nine input features:

| Feature | Dashboard name |
|---|---|
| AT | Ambient Temperature |
| AP | Ambient Pressure |
| AH | Ambient Humidity |
| AFDP | Air Filter Differential Pressure |
| GTEP | Gas Turbine Exhaust Pressure |
| TIT | Turbine Inlet Temperature |
| TAT | Turbine Exhaust Temperature |
| TEY | Turbine Energy Yield |
| CDP | Compressor Discharge Pressure |

The prediction targets are `CO` and `NOX`.

Check the assignment dataset documentation for the authoritative definitions and units of each sensor variable.

## Project Structure

```text
Gas_Emission/
├── Data/
│   └── raw/
│       └── Gas_Turbine_Dataset.csv
├── models/
│   ├── co_model.pkl
│   └── nox_model.pkl
├── outputs/
│   ├── cleaned_gas_turbine_data.csv
│   ├── model_evaluation_results.csv
│   ├── CO_actual_vs_predicted.png
│   ├── NOX_actual_vs_predicted.png
│   ├── CO_feature_importance.csv
│   ├── NOX_feature_importance.csv
│   ├── CO_feature_importance.png
│   └── NOX_feature_importance.png
├── src/
│   ├── data_inspection.py
│   ├── eda.py
│   ├── train_models.py
│   └── feature_importance.py
├── app.py
├── requirements.txt
└── README.md
```

Some output files are created only after the corresponding script has been run.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
- Streamlit

## Setup Instructions

### 1. Open the project folder

Open `Gas_Emission` in Visual Studio Code.

### 2. Create and activate a virtual environment (recommended)

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## How to Run the Project

Run commands from the main `Gas_Emission` project directory.

### Step 1: Inspect the dataset

```bash
python src/data_inspection.py
```

This script inspects the dataset structure, data types, missing values, duplicate records, timestamps, sampling intervals, and descriptive statistics.

### Step 2: Perform exploratory data analysis

```bash
python src/eda.py
```

This script creates exploratory plots and saves EDA outputs in the `outputs` folder.

### Step 3: Train and evaluate the models

```bash
python src/train_models.py
```

The training script:

1. Uses the nine sensor features to predict CO and NOX separately.
2. Splits records chronologically into 70% training, 15% validation, and 15% test sets.
3. Compares Linear Regression and Random Forest models using validation performance.
4. Selects a model for each target.
5. Refits the selected model using the training and validation portions.
6. Evaluates the final model on the held-out test portion.
7. Saves the trained models and evaluation outputs.

Evaluation metrics include MAE, RMSE, and R². The script saves model files in `models/` and evaluation results and actual-versus-predicted plots in `outputs/`.

### Step 4: Calculate feature importance

```bash
python src/feature_importance.py
```

This script calculates permutation feature importance and saves CSV files and plots in `outputs/`.

**Interpretation note:** The current feature-importance script uses the first 70% of records for its analysis, while the saved models were refitted on the first 85%. Therefore, these importance results are exploratory and are not an independent validation of feature effects.

### Step 5: Launch the Streamlit dashboard

```bash
streamlit run app.py
```

The dashboard allows a user to:

- Enter the nine turbine operating parameters.
- Generate CO and NOX predictions.
- Compare predictions with the illustrative assignment thresholds.
- Check whether entered values are within the observed dataset ranges.

## Model Inputs and Outputs

**Inputs:** AT, AP, AH, AFDP, GTEP, TIT, TAT, TEY, and CDP.

**Outputs:** Predicted CO and predicted NOX.

The dashboard uses readable labels for the inputs but passes the original dataset column names to the trained models.

## Limitations

- Predictions depend on the quality and coverage of the supplied dataset and the trained models.
- The dashboard's threshold values are illustrative assignment defaults, not regulatory compliance limits.
- The current dashboard restricts entered values to the minimum and maximum observed values in the dataset. Its range check therefore confirms that values are within those limits; it does not test arbitrary out-of-range inputs.
- A prediction does not prove that a combination of operating conditions is physically achievable or safe.
- The model estimates associations learned from historical data. A change in a prediction during a What-if experiment does not by itself establish a causal physical relationship.
- TEY is included because it is one of the assignment-specified input features. Its availability at the exact time of operational prediction should be considered before real-world deployment.

## Reproducibility

Use the same dataset file and Python environment when reproducing the results. The trained model files are generated by `src/train_models.py`. If the dataset or training code changes, retrain the models before running the dashboard.

## Author

Add your name, course, institution, and submission date here before submitting the project.
