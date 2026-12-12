"""Crash Severity Analysis: model training, evaluation, and explainability."""

import argparse
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lime.lime_tabular import LimeTabularExplainer
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import PartialDependenceDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
TARGET = "most_severe_injury"


def load_and_prepare(path):
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"Dataset must contain target column: {TARGET}")

    df = df.dropna(subset=[TARGET]).copy()
    y = df[TARGET].astype(str)
    X = df.drop(columns=[TARGET])

    if "crash_date" in X.columns:
        date = pd.to_datetime(X["crash_date"], errors="coerce")
        X["crash_year"] = date.dt.year
        X["crash_month"] = date.dt.month
        X["crash_day"] = date.dt.day
        X["crash_day_of_week"] = date.dt.dayofweek
        X = X.drop(columns=["crash_date"])

    # Keep the analysis reproducible and reasonably fast on large datasets.
    if len(X) > 20000:
        X, _, y, _ = train_test_split(
            X, y, train_size=20000, stratify=y, random_state=RANDOM_STATE
        )

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()

    numeric_pipe = __import__("sklearn").pipeline.make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler()
    )
    categorical_pipe = __import__("sklearn").pipeline.make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    preprocessor = ColumnTransformer(
        [("num", numeric_pipe, numeric), ("cat", categorical_pipe, categorical)]
    )

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, stratify=y_encoded,
        random_state=RANDOM_STATE
    )
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    feature_names = list(numeric)
    if categorical:
        ohe = preprocessor.named_transformers_["cat"].named_steps["onehotencoder"]
        for col, values in zip(categorical, ohe.categories_):
            feature_names.extend([f"{col}__{value}" for value in values])

    return X_train, X_test, y_train, y_test, encoder, feature_names


def build_ann(input_size, class_count):
    model = Sequential([
        Dense(128, activation="relu", input_shape=(input_size,)),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(class_count, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def main(data_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    X_train, X_test, y_train, y_test, encoder, feature_names = load_and_prepare(data_path)
    class_count = len(encoder.classes_)

    models = {
        "XGBoost": XGBClassifier(
            n_estimators=250, max_depth=6, learning_rate=0.08,
            subsample=0.9, colsample_bytree=0.9, eval_metric="mlogloss",
            random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "SVM": SVC(probability=True, random_state=RANDOM_STATE),
        "Logistic Regression": LogisticRegression(max_iter=1500),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }

    results = []
    fitted = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        fitted[name] = model
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, prediction),
            "Weighted F1": f1_score(y_test, prediction, average="weighted"),
        })
        print(classification_report(
            y_test, prediction, target_names=encoder.classes_, zero_division=0
        ))

    print("Training Artificial Neural Network...")
    ann = build_ann(X_train.shape[1], class_count)
    ann.fit(X_train, y_train, validation_split=0.15, epochs=30,
            batch_size=64, verbose=0,
            callbacks=[tf.keras.callbacks.EarlyStopping(
                patience=5, restore_best_weights=True
            )])
    ann_prob = ann.predict(X_test, verbose=0)
    ann_pred = ann_prob.argmax(axis=1)
    results.append({
        "Model": "ANN",
        "Accuracy": accuracy_score(y_test, ann_pred),
        "Weighted F1": f1_score(y_test, ann_pred, average="weighted"),
    })

    metrics = pd.DataFrame(results).sort_values("Weighted F1", ascending=False)
    metrics.to_csv(os.path.join(output_dir, "model_comparison.csv"), index=False)
    print("\nModel comparison:")
    print(metrics.to_string(index=False))

    # Confusion matrix for the best classical model.
    best_name = metrics.iloc[0]["Model"]
    best_model = ann if best_name == "ANN" else fitted[best_name]
    best_pred = ann_pred if best_name == "ANN" else best_model.predict(X_test)
    cm = confusion_matrix(y_test, best_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=encoder.classes_, yticklabels=encoder.classes_)
    plt.title(f"Confusion Matrix — {best_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "best_model_confusion_matrix.png"), dpi=160)
    plt.close()

    # LIME: explain one held-out observation using the best model.
    predict_fn = ann.predict if best_name == "ANN" else best_model.predict_proba
    explainer = LimeTabularExplainer(
        X_train, feature_names=feature_names,
        class_names=list(encoder.classes_), mode="classification",
        discretize_continuous=True, random_state=RANDOM_STATE
    )
    explanation = explainer.explain_instance(
        X_test[0], predict_fn, num_features=min(12, len(feature_names))
    )
    explanation.save_to_file(os.path.join(output_dir, "lime_explanation.html"))

    # ICE and PDP for Random Forest, using the first available transformed feature.
    rf = fitted["Random Forest"]
    feature_idx = next(
        (i for i, name in enumerate(feature_names) if "crash_hour" in name), 0
    )
    target_class = min(1, class_count - 1)
    for kind, filename in [("individual", "ice_random_forest.png"),
                           ("average", "pdp_random_forest.png")]:
        fig, ax = plt.subplots(figsize=(9, 5))
        PartialDependenceDisplay.from_estimator(
            rf, X_train[:min(1000, len(X_train))],
            features=[feature_idx], feature_names=feature_names,
            kind=kind, target=target_class, ax=ax
        )
        ax.set_title(f"{kind.upper()} — Random Forest")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, filename), dpi=160)
        plt.close()

    print(f"\nFinished. Reports and plots saved in: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Explainable crash severity analysis")
    parser.add_argument("--data", required=True, help="Path to traffic accident CSV")
    parser.add_argument("--output", default="results", help="Output directory")
    args = parser.parse_args()
    main(args.data, args.output)
