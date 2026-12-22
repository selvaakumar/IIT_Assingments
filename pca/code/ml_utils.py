"""Reusable utilities for binary-classification neural-network workflows.

Example:
    from ml_utils import (
        split_data,
        standard_scaler,
        build_model,
        train_model,
        evaluate_model,
    )

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    X_train_s, X_val_s, X_test_s, scaler = standard_scaler(
        X_train, X_val, X_test
    )
    model = build_model(X_train_s.shape[1])
    history = train_model(model, X_train_s, y_train, X_val_s, y_val)
    results = evaluate_model(y_test, model.predict(X_test_s).ravel())
"""

from matplotlib import pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping


def split_data(X, y, test_size=0.20, val_size=0.20, random_state=42):
    """Split data into train, validation, and test sets.

    test_size is the fraction reserved for testing.
    val_size is the fraction of the remaining data reserved for validation.
    Stratification preserves class proportions in each split.
    """
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=val_size,
        random_state=random_state,
        stratify=y_train_full,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def standard_scaler(X_train, X_val, X_test):
    """Fit StandardScaler on training data only; transform all splits."""
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def build_model(input_features, learning_rate=0.001):
    """Build and compile a binary-classification neural network."""
    from tensorflow.keras.optimizers import Adam

    model = Sequential(
        [
            Input(shape=(input_features,)),
            Dense(64, activation="relu"),
            Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(16, activation="relu"),
            Dropout(0.2),
            Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model


def train_model(
    model,
    X_train_scaled,
    y_train,
    X_val_scaled,
    y_val,
    epochs=100,
    batch_size=32,
    patience=10,
    verbose=1,
):
    """Train the model with early stopping and restore its best weights."""
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train_scaled,
        y_train,
        validation_data=(X_val_scaled, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=verbose,
    )

    return history


def evaluate_model(y_test, y_prob, threshold=0.5):
    """Evaluate binary predictions and return metrics in a dictionary.

    y_prob should contain the model's predicted probabilities for class 1.
    """
    y_prob = np.asarray(y_prob).ravel()
    y_pred = (y_prob >= threshold).astype(int)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, zero_division=0
    )
    matrix = confusion_matrix(y_test, y_pred)

    # ROC AUC requires both classes to be present in y_test.
    auc = (
        roc_auc_score(y_test, y_prob)
        if len(np.unique(y_test)) == 2
        else None
    )

    print(f"Threshold: {threshold:.2f}")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)
    print("\nROC AUC:", f"{auc:.4f}" if auc is not None else "Not defined")
    print("\nConfusion Matrix:")
    print(matrix)

    return {
        "accuracy": accuracy,
        "classification_report": report,
        "roc_auc": auc,
        "confusion_matrix": matrix,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def correlation_analysis(df):
    correlation_matrix = df.select_dtypes(include=[np.number]).corr()
    print("\nCorrelation Matrix:\n", correlation_matrix)
    plt.figure(figsize=(12, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Correlation Matrix Heatmap')
    plt.show()

# Data Exploration Function 
def data_exploration(df):
    print("Data Exploration:")
    print("Shape of the dataset:", df.shape)
    print("\nData Types:\n", df.dtypes)
    print("\nMissing Values:\n", df.isnull().sum())
    print("\nStatistical Summary:\n", df.describe())
    print("\nUnique Values:\n", df.nunique())
    categorical_features = df.select_dtypes(include=[object]).columns.tolist()
    print("\nCategorical Features:", categorical_features)
    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    print("\nNumeric Features:", numeric_features)


def label_encode_categorical(df, categorical_features):
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    for col in categorical_features:
        df[col] = le.fit_transform(df[col].astype(str))
    return df

def col_to_drop(df, cols):
    for col in cols:
        df = df.drop(col, axis = 1)

    return df