from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.data import process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    performance_on_categorical_slice,
    save_model,
    train_model,
)


def main():
    project_path = Path(__file__).resolve().parent
    data = pd.read_csv(project_path / "data" / "census.csv")

    train, test = train_test_split(
        data,
        test_size=0.2,
        random_state=42,
        stratify=data["salary"],
    )

    cat_features = [
        "workclass",
        "education",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "native-country",
    ]

    X_train, y_train, encoder, lb = process_data(
        train,
        categorical_features=cat_features,
        label="salary",
        training=True,
    )

    X_test, y_test, _, _ = process_data(
        test,
        categorical_features=cat_features,
        label="salary",
        training=False,
        encoder=encoder,
        lb=lb,
    )

    model = train_model(X_train, y_train)

    model_dir = project_path / "model"
    model_dir.mkdir(exist_ok=True)

    save_model(model, model_dir / "model.pkl")
    save_model(encoder, model_dir / "encoder.pkl")
    save_model(lb, model_dir / "lb.pkl")

    model = load_model(model_dir / "model.pkl")
    preds = inference(model, X_test)

    p, r, fb = compute_model_metrics(y_test, preds)

    print(f"Total records: {len(data):,}")
    print(f"Training records: {len(train):,}")
    print(f"Testing records: {len(test):,}")
    print(f"Precision: {p:.4f}")
    print(f"Recall: {r:.4f}")
    print(f"F1 score: {fb:.4f}")

    with open(project_path / "slice_output.txt", "w") as f:
        for col in cat_features:
            for slicevalue in sorted(test[col].unique()):
                count = test[test[col] == slicevalue].shape[0]

                p, r, fb = performance_on_categorical_slice(
                    test,
                    col,
                    slicevalue,
                    cat_features,
                    "salary",
                    encoder,
                    lb,
                    model,
                )

                print(f"{col}: {slicevalue}, Count: {count:,}", file=f)
                print(
                    f"Precision: {p:.4f} | Recall: {r:.4f} | F1: {fb:.4f}",
                    file=f,
                )
                print(file=f)

    print("Model artifacts saved successfully.")
    print("Categorical slice results saved to slice_output.txt.")


if __name__ == "__main__":
    main()
