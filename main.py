from pathlib import Path

import matplotlib

# Use a non-interactive backend so scripts also work in headless environments.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kurtosis, skew
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "photonics_surgical_navigation_3243K.csv"


def load_data():
    if DATA_FILE.exists():
        df = pd.read_csv(DATA_FILE)
        if "Target" not in df.columns:
            raise ValueError("Dataset must contain a 'Target' column.")

        y = df["Target"].copy()
        X = df.drop(columns=["Target"])

        # PCA and the model require numeric features.
        X = X.select_dtypes(include=[np.number]).copy()
        X = X.fillna(X.median())

        if X.empty:
            raise ValueError("No numeric feature columns were found.")
        if y.isna().any():
            raise ValueError("The 'Target' column contains missing values.")
        if y.nunique() != 2:
            raise ValueError("The 'Target' column must contain exactly two classes.")

        if y.dtype.kind in "ifu":
            y = y.astype(int)
            if set(y.unique()) != {0, 1}:
                unique_values = sorted(y.unique())
                y = y.map({unique_values[0]: 0, unique_values[1]: 1})
        else:
            label_map = {
                "0": 0,
                "1": 1,
                "healthy": 0,
                "normal": 0,
                "benign": 0,
                "no": 0,
                "cancer": 1,
                "malignant": 1,
                "yes": 1,
            }
            normalized = y.astype(str).str.strip().str.lower()
            y = normalized.map(label_map)
            if y.isna().any():
                unique_values = sorted(normalized.unique())
                y = normalized.map(
                    {unique_values[0]: 0, unique_values[1]: 1}
                )
        y = y.astype(int)
        return X, y

    print("Dataset not found. Generating synthetic data for demonstration...")
    rng = np.random.default_rng(42)
    columns = [
        "TEF_405nm",
        "TEF_500nm",
        "LDF_Total",
        "LDF_Card",
        "LDF_Resp",
        "Tissue_Density",
        "Albumin",
        "AFP_Level",
        "Bilirubin",
    ]
    data = rng.normal(size=(100, len(columns)))
    data[:, 0] *= 5
    data[:, 2] = rng.exponential(scale=2.0, size=100)
    X = pd.DataFrame(data, columns=columns)

    # Create an imbalanced binary target from a linear risk score.
    risk = 1.2 * data[:, 0] - 0.8 * data[:, 2] + rng.normal(scale=2.0, size=100)
    y = (risk > np.percentile(risk, 75)).astype(int)
    return X, y


def plot_statistical_moments(X):
    stats = pd.DataFrame(
        {
            "Mean": X.mean(),
            "Variance": X.var(),
            "Skewness": X.apply(skew),
            "Kurtosis": X.apply(kurtosis),
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Statistical Profiling of Biomedical Sensors", fontsize=20)

    moments = ["Mean", "Variance", "Skewness", "Kurtosis"]
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f1c40f"]

    for i, moment in enumerate(moments):
        ax = axes[i // 2, i % 2]
        stats[moment].plot(kind="bar", ax=ax, color=colors[i])
        ax.set_title(f"Feature {moment}", fontsize=14)
        ax.set_ylabel("Value")
        ax.tick_params(axis="x", rotation=45)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(BASE_DIR / "statistical_profiling.png")
    plt.close(fig)
    return stats


def plot_eigen_analysis(X):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA().fit(X_scaled)
    eigenvalues = pca.explained_variance_

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].plot(
        range(1, len(eigenvalues) + 1),
        eigenvalues,
        "o-",
        color="darkblue",
        linewidth=2,
    )
    axes[0].set_title("Scree Plot (Eigenvalues)", fontsize=16)
    axes[0].set_xlabel("Principal Component Index")
    axes[0].set_ylabel("Eigenvalue (Variance Explained)")
    axes[0].grid(True, linestyle="--", alpha=0.7)

    cumulative = np.cumsum(pca.explained_variance_ratio_)
    axes[1].step(
        range(1, len(cumulative) + 1),
        cumulative,
        where="mid",
        color="green",
        linewidth=2,
    )
    axes[1].axhline(y=0.9, color="r", linestyle="--", label="90% Threshold")
    axes[1].set_title("Cumulative Explained Variance", fontsize=16)
    axes[1].set_xlabel("Number of Components")
    axes[1].set_ylabel("Cumulative Variance Ratio")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.7)

    fig.tight_layout()
    fig.savefig(BASE_DIR / "eigen_analysis.png")
    plt.close(fig)
    return eigenvalues


def balance_training_data(X_train, y_train):
    y_train = np.asarray(y_train).astype(int)
    classes, counts = np.unique(y_train, return_counts=True)
    if len(classes) != 2:
        raise ValueError("SMOTE requires exactly two classes.")

    try:
        from imblearn.over_sampling import SMOTE

        smote = SMOTE(random_state=42)
        X_res, y_res = smote.fit_resample(X_train, y_train)
    except ImportError:
        # Deterministic fallback that does not add a required dependency.
        rng = np.random.default_rng(42)
        majority_count = counts.max()
        X_res_parts = [X_train]
        y_res_parts = [y_train]
        for class_value, class_count in zip(classes, counts):
            if class_count < majority_count:
                indices = np.flatnonzero(y_train == class_value)
                chosen = rng.choice(indices, size=majority_count - class_count, replace=True)
                X_res_parts.append(X_train.iloc[chosen] if hasattr(X_train, "iloc") else X_train[chosen])
                y_res_parts.append(np.full(majority_count - class_count, class_value))
        X_res = np.vstack([np.asarray(part) for part in X_res_parts])
        y_res = np.concatenate(y_res_parts)

    return X_res, y_res


def plot_smote_comparison(X, y):
    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_norm = scaler.fit_transform(X_train)
    X_train_norm_df = pd.DataFrame(X_train_norm, columns=X.columns)
    X_res, y_res = balance_training_data(
        X_train_norm_df,
        y_train,
    )

    pca = PCA(n_components=2)
    X_train_pca = pca.fit_transform(X_train_norm_df)
    X_res_pca = pca.transform(pd.DataFrame(X_res, columns=X.columns))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    sns.scatterplot(
        x=X_train_pca[:, 0],
        y=X_train_pca[:, 1],
        hue=y_train,
        palette="viridis",
        alpha=0.6,
        ax=axes[0],
    )
    axes[0].set_title("Pre-SMOTE: Imbalanced Feature Space")
    axes[0].set_xlabel("Principal Component 1")
    axes[0].set_ylabel("Principal Component 2")

    sns.scatterplot(
        x=X_res_pca[:, 0],
        y=X_res_pca[:, 1],
        hue=y_res,
        palette="magma",
        alpha=0.4,
        ax=axes[1],
    )
    axes[1].set_title("Post-SMOTE: Augmented Feature Space")
    axes[1].set_xlabel("Principal Component 1")
    axes[1].set_ylabel("Principal Component 2")

    labels = ["Pre-SMOTE", "Post-SMOTE"]
    healthy_counts = [
        np.count_nonzero(y_train == 0),
        np.count_nonzero(y_res == 0),
    ]
    cancer_counts = [
        np.count_nonzero(y_train == 1),
        np.count_nonzero(y_res == 1),
    ]
    x = np.arange(len(labels))
    width = 0.35
    axes[2].bar(x - width / 2, healthy_counts, width, label="Healthy", color="#3498db")
    axes[2].bar(x + width / 2, cancer_counts, width, label="Cancer", color="#e74c3c")
    axes[2].set_xticks(x, labels)
    axes[2].set_ylabel("Number of Samples")
    axes[2].set_title("Class Balance Recovery")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(BASE_DIR / "smote_comparison.png")
    plt.close(fig)


def create_hybrid_model(input_dim):
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("PyTorch is not installed; skipping HybridQLSTM creation.")
        return None

    class HybridQLSTM(nn.Module):
        def __init__(self, feature_dim, hidden_dim=32, quantum_dim=4):
            super().__init__()
            self.lstm = nn.LSTM(
                feature_dim,
                hidden_dim,
                batch_first=True,
                bidirectional=True,
            )
            self.dropout = nn.Dropout(0.3)
            self.quantum_bridge = nn.Linear(hidden_dim * 2, quantum_dim)
            self.fc_out = nn.Linear(quantum_dim, 1)

        def forward(self, x):
            lstm_out, _ = self.lstm(x)
            context = lstm_out[:, -1, :]
            q_angles = torch.tanh(self.quantum_bridge(self.dropout(context)))
            return torch.sigmoid(self.fc_out(q_angles))

    return HybridQLSTM(feature_dim=input_dim)


def main():
    X, y = load_data()
    stats = plot_statistical_moments(X)
    eigenvalues = plot_eigen_analysis(X)
    plot_smote_comparison(X, y)
    model = create_hybrid_model(input_dim=X.shape[1])

    print("Stats Summary:\n", stats)
    print("\nTop 4 Eigenvalues:", eigenvalues[:4])
    if model is not None:
        print("\nHybridQLSTM model:", model)


if __name__ == "__main__":
    main()
