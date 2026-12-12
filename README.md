# Crash Severity Analysis

An explainable machine-learning project for predicting traffic-crash injury severity using the `most_severe_injury` target.

## Project workflow

1. Load and explore traffic accident data.
2. Clean missing values and engineer date-related features.
3. Encode categorical features and scale numeric features.
4. Train and compare multiple classifiers:
   - Artificial Neural Network (ANN)
   - XGBoost
   - Random Forest
   - Support Vector Machine (SVM)
   - Logistic Regression
   - Decision Tree
   - K-Nearest Neighbors (KNN)
5. Evaluate models with classification metrics and confusion matrices.
6. Explain predictions with LIME.
7. Explore feature effects with Individual Conditional Expectation (ICE) and Partial Dependence Plots (PDP).

## Dataset

The notebook expects a traffic-accident CSV file containing a column named `most_severe_injury`. The original working path was:

`/content/drive/MyDrive/XAI/traffic_accidents.csv`

The dataset is not included in this repository. Place the CSV at `data/traffic_accidents.csv` or pass its path using the command-line option shown below.

## Run locally

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
python main.py --data data/traffic_accidents.csv
```

For Google Colab, upload or mount the dataset and provide its path with `--data`.

## Repository files

- `main.py` — reproducible training, evaluation, and explainability workflow.
- `requirements.txt` — Python dependencies.
- `Crash_Severity_Analysis.ipynb` — notebook entry point.

## Important note

Model results depend on the dataset, preprocessing choices, random seed, and environment. This project is for academic analysis and should not be used as the sole basis for real-world emergency or road-safety decisions.
