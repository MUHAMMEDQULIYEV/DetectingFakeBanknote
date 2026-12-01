from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_NAMES = ["variance", "skewness", "curtosis", "entropy"]
TARGET_NAME = "class"
LABEL_MAP = {0: "Real Banknote", 1: "Fake Banknote"}


class GaussianNaiveBayes:
    """Gaussian Naive Bayes classifier implemented from scratch using NumPy."""

    def __init__(self, eps: float = 1e-9):
        self.eps = eps
        self.classes = None
        self.means = None
        self.variances = None
        self.priors = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNaiveBayes":
        """Compute per-class mean, variance, and prior probability."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        n_samples, n_features = X.shape
        self.classes = np.unique(y)
        n_classes = len(self.classes)

        self.means = np.zeros((n_classes, n_features), dtype=float)
        self.variances = np.zeros((n_classes, n_features), dtype=float)
        self.priors = np.zeros(n_classes, dtype=float)

        for idx, c in enumerate(self.classes):
            X_c = X[y == c]

            # Mean for class c: mu_c = (1 / N_c) * sum(x)
            self.means[idx] = np.mean(X_c, axis=0)

            # Variance for class c: sigma_c^2 = (1 / N_c) * sum((x - mu_c)^2)
            self.variances[idx] = np.var(X_c, axis=0)

            # Prior probability for class c: P(y = c) = N_c / N
            self.priors[idx] = X_c.shape[0] / float(n_samples)

        return self

    def _gaussian_likelihood(self, x: np.ndarray, class_idx: int) -> np.ndarray:
        """
        Gaussian Probability Density Function (Likelihood):
            P(x_i | y = c) = (1 / sqrt(2 * pi * (var + eps))) * exp(-((x_i - mean)^2) / (2 * (var + eps)))
        """
        mean = self.means[class_idx]
        var = self.variances[class_idx] + self.eps

        numerator = np.exp(-((x - mean) ** 2) / (2.0 * var))
        denominator = np.sqrt(2.0 * np.pi * var)
        return numerator / denominator

    def _log_gaussian_likelihood(self, x: np.ndarray, class_idx: int) -> np.ndarray:
        """
        Log of the Gaussian PDF (avoids floating-point underflow on extreme values):
            log P(x_i | y = c) = -0.5 * log(2 * pi * (var + eps)) - ((x_i - mean)^2) / (2 * (var + eps))
        """
        mean = self.means[class_idx]
        var = self.variances[class_idx] + self.eps
        return -0.5 * np.log(2.0 * np.pi * var) - ((x - mean) ** 2) / (2.0 * var)

    def _compute_log_posteriors(self, X: np.ndarray) -> np.ndarray:
        """
        Compute log posterior scores for each sample and each class:
            log P(y = c | x) proportional to log P(y = c) + sum_i log P(x_i | y = c)
        """
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        n_samples = X.shape[0]
        n_classes = len(self.classes)
        log_posteriors = np.zeros((n_samples, n_classes), dtype=float)

        for idx in range(n_classes):
            log_prior = np.log(self.priors[idx] + self.eps)
            log_likelihood = self._log_gaussian_likelihood(X, idx)
            log_posteriors[:, idx] = log_prior + np.sum(log_likelihood, axis=1)

        return log_posteriors

    def predict_proba(self, X: np.ndarray) -> list:
        """Return normalized posterior probabilities for each class as a Python list."""
        log_posteriors = self._compute_log_posteriors(X)
        # Log-sum-exp trick for numerical stability
        max_log = np.max(log_posteriors, axis=1, keepdims=True)
        exp_scores = np.exp(log_posteriors - max_log)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        return probs.tolist()

    def predict(self, X: np.ndarray) -> list:
        """Predict class labels for samples in X and return as a Python list via .tolist()."""
        log_posteriors = self._compute_log_posteriors(X)
        best_class_indices = np.argmax(log_posteriors, axis=1)
        predictions = self.classes[best_class_indices]
        return predictions.tolist()


def train_test_split_np(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train/test split implemented from scratch with NumPy."""
    rng = np.random.default_rng(random_state)
    train_indices = []
    test_indices = []

    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_test = max(1, int(len(idx) * test_size))
        test_indices.extend(idx[:n_test])
        train_indices.extend(idx[n_test:])

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def evaluate_binary_predictions(y_true: np.ndarray, y_pred: list[int]) -> dict:
    """Compute accuracy, precision, recall, F1, and confusion matrix for binary classes (0/1)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    tp = int(np.sum((y_true == 1) & (y_pred_arr == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred_arr == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred_arr == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred_arr == 0)))

    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def load_and_train(
    csv_path: str | Path = "banknote_authentication.csv",
    test_size: float = 0.2,
    random_state: int = 42,
    eps: float = 1e-9,
) -> dict:
    """Load the Banknote CSV, deduplicate, split 80/20, train GNB, and evaluate on test data."""
    df = pd.read_csv(csv_path)
    original_rows = len(df)

    # Drop exact duplicates before splitting to prevent train/test data leakage
    df = df.drop_duplicates().reset_index(drop=True)
    clean_rows = len(df)

    # Handle any missing numeric values using median if skewed, else mean
    for col in FEATURE_NAMES:
        if df[col].isnull().any():
            skew = float(df[col].skew())
            fill_val = df[col].median() if abs(skew) > 0.5 else df[col].mean()
            df[col] = df[col].fillna(fill_val)

    X = df[FEATURE_NAMES].to_numpy(dtype=float)
    y = df[TARGET_NAME].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split_np(
        X, y, test_size=test_size, random_state=random_state
    )

    model = GaussianNaiveBayes(eps=eps)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = evaluate_binary_predictions(y_test, y_pred)

    return {
        "model": model,
        "metrics": metrics,
        "dataset_info": {
            "original_rows": original_rows,
            "rows_after_dedup": clean_rows,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        },
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
    }


def predict_banknote(
    model: GaussianNaiveBayes,
    variance: float,
    skewness: float,
    curtosis: float,
    entropy: float,
) -> dict:
    """Predict whether a single banknote is Real (0) or Fake (1) from its 4 features."""
    sample = np.array([[variance, skewness, curtosis, entropy]], dtype=float)
    pred = int(model.predict(sample)[0])
    probs = model.predict_proba(sample)[0]

    return {
        "input": {
            "variance": float(variance),
            "skewness": float(skewness),
            "curtosis": float(curtosis),
            "entropy": float(entropy),
        },
        "prediction": pred,
        "label": LABEL_MAP.get(pred, str(pred)),
        "probabilities": {
            "real_0": round(float(probs[0]), 4),
            "fake_1": round(float(probs[1]), 4),
        },
        "confidence": round(float(max(probs)), 4),
    }


if __name__ == "__main__":
    csv_file = Path(__file__).parent / "banknote_authentication.csv"
    result = load_and_train(csv_file)

    model = result["model"]
    metrics = result["metrics"]
    info = result["dataset_info"]
    y_test = result["y_test"]
    y_pred = result["y_pred"]

    print("=== Dataset Split ===")
    print(f"Original rows:       {info['original_rows']}")
    print(f"After deduplication: {info['rows_after_dedup']}")
    print(f"Train / Test rows:   {info['train_rows']} / {info['test_rows']}")

    print("\n=== Learned Gaussian Parameters ===")
    print("Features: ", FEATURE_NAMES)
    print("Classes:  ", model.classes.tolist())
    print("Priors:   ", np.round(model.priors, 4).tolist())
    print("Means:    ", np.round(model.means, 4).tolist())
    print("Variances:", np.round(model.variances, 4).tolist())

    print("\n=== Test Set Evaluation ===")
    print(f"Accuracy:         {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision (Fake): {metrics['precision'] * 100:.2f}%")
    print(f"Recall (Fake):    {metrics['recall'] * 100:.2f}%")
    print(f"F1-Score (Fake):  {metrics['f1_score'] * 100:.2f}%")
    print("Confusion Matrix:", metrics["confusion_matrix"])
    print("First 15 True:   ", y_test[:15].tolist())
    print("First 15 Pred:   ", y_pred[:15])

    print("\n=== Passing Actual Banknote Values ===")
    custom_samples = [
        {"name": "Sample A (typically real)", "values": (3.6216, 8.6661, -2.8073, -0.44699)},
        {"name": "Sample B (typically fake)", "values": (-2.5526, -7.3625, 6.9259, -0.66811)},
        {"name": "Sample C (borderline)",     "values": (0.3292, -4.4552, 4.5718, -0.9888)},
    ]
    for item in custom_samples:
        out = predict_banknote(model, *item["values"])
        print(
            f"{item['name']}: pred={out['prediction']} ({out['label']}) | "
            f"probs={out['probabilities']} | confidence={out['confidence'] * 100:.2f}%"
        )
