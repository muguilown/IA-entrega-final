"""Run reproducible model selection with an independent final holdout."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split

from modelos import calcular_metricas, criar_modelos

SEED = 42
DEFAULT_DATA = Path(__file__).resolve().parent / "dataset.csv"


def split_data(X, y):
    """60% train, 20% validation and 20% untouched test, stratified."""
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=SEED, stratify=y_dev
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def load_dataset(path):
    df = pd.read_csv(path)
    if not {"ID", "Y"}.issubset(df):
        raise ValueError("Dataset must contain ID and Y columns.")
    X = df.drop(columns=["ID", "Y"]).astype("float32")
    y = df["Y"]
    if set(y.unique()) != {0, 1} or X.isna().any().any():
        raise ValueError("Expected binary labels 0/1 and complete numeric features.")
    return X, y.astype("int8")


def synthetic_data():
    X, y = make_classification(
        n_samples=1000, n_features=20, n_informative=8,
        weights=[0.2, 0.8], random_state=SEED
    )
    return pd.DataFrame(X), pd.Series(y)


def select_model(candidates, X_train, y_train, X_val, y_val):
    """Only validation data is available during candidate selection."""
    records = []
    for name, estimator in candidates.items():
        fitted = clone(estimator)
        start = perf_counter()
        fitted.fit(X_train, y_train)
        pred = fitted.predict(X_val)
        records.append({"Model": name, **calcular_metricas(y_val, pred),
                        "Seconds": perf_counter() - start})
    scores = pd.DataFrame(records).sort_values("F1 Macro", ascending=False, kind="stable")
    return scores.iloc[0]["Model"], scores


def candidates():
    models = criar_modelos()
    models["Majority baseline"] = DummyClassifier(strategy="most_frequent")
    base = models["Random Forest"]
    for n, depth, split, leaf in [(100, 15, 2, 1), (150, 20, 5, 2),
                                  (200, None, 5, 2), (200, 20, 10, 4)]:
        models[f"RF n={n} depth={depth} split={split} leaf={leaf}"] = clone(base).set_params(
            n_estimators=n, max_depth=depth,
            min_samples_split=split, min_samples_leaf=leaf
        )
    return models


def run_experiment(X, y, models, output, data_source):
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    winner, scores = select_model(models, X_train, y_train, X_val, y_val)
    final_model = clone(models[winner])
    final_model.fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))
    # Evaluate the chosen model once, only after selection and refitting.
    metrics = calcular_metricas(y_test, final_model.predict(X_test))
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / "validation_scores.csv", index=False)
    report = {"data_source": data_source, "seed": SEED, "selected_model": winner,
              "split_sizes": {"train": len(y_train), "validation": len(y_val), "test": len(y_test)},
              "test_metrics": metrics}
    (output / "test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    source.add_argument("--demo", action="store_true", help="Use synthetic data, not credit records.")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.demo:
        X, y = synthetic_data()
    else:
        if not args.dataset.is_file():
            parser.error("Dataset not found. Supply --dataset PATH or use --demo.")
        X, y = load_dataset(args.dataset)
    report = run_experiment(X, y, candidates(), args.output, "synthetic demo" if args.demo else "user-provided dataset")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
