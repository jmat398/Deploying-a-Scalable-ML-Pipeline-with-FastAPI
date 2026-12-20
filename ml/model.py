import pickle

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score

from ml.data import process_data


def train_model(X_train, y_train):
    """Train and return a Random Forest classifier."""
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def compute_model_metrics(y, preds):
    """Calculate precision, recall, and F1 score."""
    fbeta = fbeta_score(y, preds, beta=1, zero_division=1)
    precision = precision_score(y, preds, zero_division=1)
    recall = recall_score(y, preds, zero_division=1)
    return precision, recall, fbeta


def inference(model, X):
    """Generate predictions using the trained model."""
    return model.predict(X)


def save_model(model, path):
    """Save a trained model or preprocessing object."""
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path):
    """Load a previously saved model or preprocessing object."""
    with open(path, "rb") as f:
        return pickle.load(f)


def performance_on_categorical_slice(
    data, column_name, slice_value, categorical_features,
    label, encoder, lb, model
):
    """Evaluate model performance for a categorical subgroup."""
    data_slice = data.loc[data[column_name] == slice_value]

    X_slice, y_slice, _, _ = process_data(
        data_slice,
        categorical_features=categorical_features,
        label=label,
        training=False,
        encoder=encoder,
        lb=lb,
    )

    preds = inference(model, X_slice)

    return compute_model_metrics(y_slice, preds)
