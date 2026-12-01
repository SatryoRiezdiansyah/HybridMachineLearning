"""Exploratory PCA, WCSS elbow, and K-Means analysis for student data.

This module intentionally fits preprocessing and clustering on the full dataset
for exploratory figures, following the paper's unsupervised analysis. Do not use
these full-data transforms as a held-out model evaluation in Stage 4; there,
fit encoders, the scaler, PCA, and K-Means on the training split only.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from Data_cleaning import load_and_clean_data
from Data_preprocessing import encode_features

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / 'outputs' / 'clustering'
WCSS_K_VALUES = range(2, 21)
CLUSTER_K_VALUES = (2, 3, 4)
PCA_VARIANCE_TARGET = 0.95
RANDOM_STATE = 42
KMEANS_N_INIT = 10


def prepare_scaled_features(df, rare_threshold=15):
    """One-hot encode the features and standardize them for PCA/K-Means.

    Returns ``(X_scaled, y, feature_names, label_encoder, scaler)``. The target
    is returned only for reporting/plot coloring; it is not used in clustering.
    """
    X_encoded, y, label_encoder = encode_features(df, rare_threshold=rare_threshold)
    if X_encoded.shape[1] < 2:
        raise ValueError('PCA visualization requires at least two encoded features.')

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_encoded)
    return X_scaled, y, X_encoded.columns.tolist(), label_encoder, scaler


def fit_variance_pca(X_scaled, variance_target=PCA_VARIANCE_TARGET):
    """Fit PCA retaining at least ``variance_target`` of total variance."""
    if not 0 < variance_target <= 1:
        raise ValueError('variance_target must be greater than 0 and at most 1')
    pca = PCA(n_components=variance_target, svd_solver='full')
    X_reduced = pca.fit_transform(X_scaled)
    return X_reduced, pca


def compute_wcss(X_reduced, k_values=WCSS_K_VALUES):
    """Return WCSS (K-Means inertia) for each requested cluster count."""
    k_values = tuple(k_values)
    if not k_values or min(k_values) < 1 or max(k_values) >= len(X_reduced):
        raise ValueError('Each K must be at least 1 and less than the row count.')

    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=KMEANS_N_INIT)
        model.fit(X_reduced)
        rows.append({'k': k, 'wcss': float(model.inertia_)})
    return pd.DataFrame(rows)


def fit_requested_clusters(X_reduced, k_values=CLUSTER_K_VALUES):
    """Fit K-Means for K=2, 3, and 4; return models and row assignments."""
    models = {}
    assignments = {}
    for k in k_values:
        if k >= len(X_reduced):
            raise ValueError(f'K={k} must be less than the number of rows.')
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=KMEANS_N_INIT)
        assignments[k] = model.fit_predict(X_reduced)
        models[k] = model
    return models, assignments


def save_wcss_plot(wcss, output_path):
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(wcss['k'], wcss['wcss'], marker='o', linewidth=1.8)
    ax.set_xticks(wcss['k'])
    ax.set_xlabel('Number of clusters (K)')
    ax.set_ylabel('Within-Cluster Sum of Squares (WCSS)')
    ax.set_title('K-Means Elbow Curve (PCA features retaining 95% variance)')
    ax.grid(True, alpha=0.25)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_target_projection_plot(X_2d, target_labels, label_encoder, output_path):
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    class_names = label_encoder.inverse_transform(np.unique(target_labels))
    for class_id, class_name in zip(np.unique(target_labels), class_names):
        mask = target_labels == class_id
        ax.scatter(
            X_2d[mask, 0], X_2d[mask, 1], s=20, alpha=0.65,
            label=str(class_name), edgecolors='none'
        )
    ax.set_xlabel('Principal Component 1')
    ax.set_ylabel('Principal Component 2')
    ax.set_title('PCA Projection Colored by Performance Class')
    ax.legend(title='Performance class')
    ax.grid(True, alpha=0.2)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_cluster_projection_plot(X_2d, assignments, output_path):
    fig, axes = plt.subplots(1, len(assignments), figsize=(16, 5), constrained_layout=True)
    for ax, (k, labels) in zip(axes, assignments.items()):
        scatter = ax.scatter(
            X_2d[:, 0], X_2d[:, 1], c=labels, cmap='viridis',
            s=18, alpha=0.65, edgecolors='none'
        )
        ax.set_title(f'K-Means: K={k}')
        ax.set_xlabel('Principal Component 1')
        ax.set_ylabel('Principal Component 2')
        ax.grid(True, alpha=0.2)
    fig.colorbar(scatter, ax=axes, label='Cluster label', shrink=0.85)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def run_stage3(df, output_dir=DEFAULT_OUTPUT_DIR, rare_threshold=15):
    """Run exploratory PCA, WCSS K=2..20, and K-Means K=2..4."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X_scaled, y, feature_names, label_encoder, _ = prepare_scaled_features(
        df, rare_threshold=rare_threshold
    )
    X_reduced, pca = fit_variance_pca(X_scaled)
    if X_reduced.shape[1] < 2:
        raise ValueError('The retained PCA representation has fewer than two components.')

    wcss = compute_wcss(X_reduced)
    models, assignments = fit_requested_clusters(X_reduced)
    X_2d = X_reduced[:, :2]

    wcss.to_csv(output_dir / 'wcss_elbow_values.csv', index=False)
    save_wcss_plot(wcss, output_dir / 'wcss_elbow.png')
    save_target_projection_plot(
        X_2d, y, label_encoder, output_dir / 'pca_projection_by_performance_class.png'
    )
    save_cluster_projection_plot(
        X_2d, assignments, output_dir / 'kmeans_clusters_pca_2d.png'
    )

    projection = pd.DataFrame(
        X_2d, index=df.index, columns=['PC1', 'PC2']
    )
    projection['Performance_Class'] = df['Performance_Class'].astype(str).to_numpy()
    for k, labels in assignments.items():
        projection[f'Cluster_K{k}'] = labels
    projection.to_csv(output_dir / 'pca_coordinates_and_cluster_labels.csv', index_label='row_index')

    print(f'Jumlah baris: {len(df)}')
    print(f'Fitur setelah One-Hot Encoding: {len(feature_names)}')
    print(
        f'Komponen PCA untuk >= {PCA_VARIANCE_TARGET:.0%} varians: '
        f'{pca.n_components_} (varians kumulatif: '
        f'{pca.explained_variance_ratio_.sum():.4f})'
    )
    print(
        'Varians yang dijelaskan dua komponen pada plot: '
        f'{pca.explained_variance_ratio_[:2].sum():.4f}'
    )
    print('WCSS untuk K=2..20:')
    print(wcss.to_string(index=False, formatters={'wcss': '{:.3f}'.format}))
    for k, model in models.items():
        counts = pd.Series(assignments[k]).value_counts().sort_index().to_dict()
        print(f'K={k}: WCSS={model.inertia_:.3f}; ukuran cluster={counts}')
    print(f'Output tersimpan di: {output_dir}')
    return {
        'wcss': wcss,
        'pca': pca,
        'pca_coordinates': projection,
        'models': models,
        'assignments': assignments,
    }


if __name__ == '__main__':
    run_stage3(load_and_clean_data())
