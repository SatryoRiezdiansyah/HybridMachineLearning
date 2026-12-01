"""Compare classical baseline classifiers with cluster-specific classifiers.

All preprocessing, PCA, and K-Means models are fit on the training split only.
The full-data unsupervised results from Stage 3 are exploratory and are not
reused for this held-out evaluation.
"""

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from Data_cleaning import load_and_clean_data
from Data_preprocessing import COLS_TO_DROP, ENGLISH_PROFICIENCY_MAP, FREE_TEXT_COLS

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / 'outputs' / 'supervised'
TEST_SIZE = 0.20
RANDOM_STATE = 42
CLUSTER_K_VALUES = (2, 3, 4)
RARE_CATEGORY_THRESHOLD = 15
PCA_VARIANCE_TARGET = 0.95
MODEL_NAMES = ('KNN', 'SVM', 'NB', 'RF', 'DT')


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Group train-only rare values in each supplied categorical column."""

    def __init__(self, threshold=RARE_CATEGORY_THRESHOLD):
        self.threshold = threshold

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=object)
        self.rare_values_ = []
        for column_index in range(values.shape[1]):
            observed = [value for value in values[:, column_index] if not pd.isna(value)]
            counts = Counter(observed)
            self.rare_values_.append(
                {value for value, count in counts.items() if count < self.threshold}
            )
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=object).copy()
        for column_index, rare_values in enumerate(self.rare_values_):
            for row_index, value in enumerate(values[:, column_index]):
                if not pd.isna(value) and value in rare_values:
                    values[row_index, column_index] = 'other'
        return values


def make_classifier(model_name, n_samples=None):
    """Create an unfitted classifier with fixed, reproducible parameters."""
    if model_name == 'KNN':
        neighbors = 5 if n_samples is None else min(5, n_samples)
        return KNeighborsClassifier(n_neighbors=neighbors)
    if model_name == 'SVM':
        return SVC(kernel='rbf', C=1.0, gamma='scale')
    if model_name == 'NB':
        return GaussianNB()
    if model_name == 'RF':
        return RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    if model_name == 'DT':
        return DecisionTreeClassifier(random_state=RANDOM_STATE)
    raise ValueError(f'Unknown model name: {model_name}')


def build_preprocessor(X_train):
    """Build train-fitted imputation, encoding, and final Z-score scaling."""
    english_col = 'Status of your English language proficiency'
    X_train = X_train.copy()
    if english_col not in X_train.columns:
        raise KeyError(f'Required feature is missing: {english_col!r}')
    X_train[english_col] = X_train[english_col].astype('string').str.strip()
    unknown_english = sorted(
        set(X_train[english_col].dropna().unique()) - set(ENGLISH_PROFICIENCY_MAP)
    )
    if unknown_english:
        raise ValueError(f'Unknown English proficiency categories: {unknown_english}')
    X_train[english_col] = X_train[english_col].map(ENGLISH_PROFICIENCY_MAP)

    numeric_cols = [
        col for col in X_train.select_dtypes(include=[np.number]).columns
        if col != english_col
    ]
    categorical_cols = [
        col for col in X_train.columns if col not in numeric_cols and col != english_col
    ]
    free_text_cols = [col for col in FREE_TEXT_COLS if col in categorical_cols]
    regular_categorical_cols = [
        col for col in categorical_cols if col not in free_text_cols
    ]

    transformers = []
    if numeric_cols:
        transformers.append((
            'numeric',
            SimpleImputer(strategy='median'),
            numeric_cols,
        ))
    transformers.append((
        'english_ordinal',
        Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('ordinal', 'passthrough'),
        ]),
        [english_col],
    ))
    if regular_categorical_cols:
        transformers.append((
            'categorical',
            Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(
                    drop='first', handle_unknown='ignore', sparse_output=False
                )),
            ]),
            regular_categorical_cols,
        ))
    if free_text_cols:
        transformers.append((
            'free_text',
            Pipeline([
                ('rare', RareCategoryGrouper(threshold=RARE_CATEGORY_THRESHOLD)),
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(
                    drop='first', handle_unknown='ignore', sparse_output=False
                )),
            ]),
            free_text_cols,
        ))

    encoder = ColumnTransformer(transformers, remainder='drop', verbose_feature_names_out=False)
    return Pipeline([
        ('encode', encoder),
        ('scale', StandardScaler()),
    ]), X_train


def evaluate_predictions(y_true, y_pred, labels):
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'kappa': cohen_kappa_score(y_true, y_pred, labels=labels),
        'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }


def append_confusion_rows(rows, scope, model_name, y_true, y_pred, labels, class_names):
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    for true_index, predicted_index in np.ndindex(matrix.shape):
        rows.append({
            'scope': scope,
            'model': model_name,
            'true_class': class_names[true_index],
            'predicted_class': class_names[predicted_index],
            'count': int(matrix[true_index, predicted_index]),
        })


def fit_branch_classifier(model_name, X, y):
    """Fit a classifier; use a constant fallback for single-class clusters."""
    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        model = DummyClassifier(strategy='most_frequent')
    else:
        model = make_classifier(model_name, n_samples=len(y))
    model.fit(X, y)
    return model, len(unique_classes) < 2


def plot_metric_comparison(metrics, metric_name, output_path):
    order = ['baseline', '2K', '3K', '4K']
    table = metrics.pivot(index='model', columns='setup', values=metric_name)
    table = table.reindex(index=MODEL_NAMES, columns=order)
    ax = table.plot(kind='bar', figsize=(10, 5), rot=0, ylim=(0, 1), width=0.82)
    ax.set_xlabel('Classifier')
    ax.set_ylabel(metric_name.replace('_', ' ').title())
    ax.set_title(f'Baseline vs Clustered Classifiers: {metric_name.replace("_", " ").title()}')
    ax.legend(title='Setup')
    ax.grid(axis='y', alpha=0.25)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def run_stage4(df, output_dir=DEFAULT_OUTPUT_DIR):
    """Run stratified 80/20 baseline and hybrid cluster-wise comparisons."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    required = [*COLS_TO_DROP, 'Status of your English language proficiency']
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise KeyError(f'Required columns are missing: {missing}')

    y_text = df['Performance_Class'].astype(str).to_numpy()
    positions = np.arange(len(df))
    train_positions, test_positions = train_test_split(
        positions,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_text,
    )
    train_df = df.iloc[train_positions]
    test_df = df.iloc[test_positions]
    X_train_raw = train_df.drop(columns=COLS_TO_DROP).copy()
    X_test_raw = test_df.drop(columns=COLS_TO_DROP).copy()

    # The target encoder sees only training labels; stratification keeps every
    # class in both partitions for this dataset.
    target_encoder = LabelEncoder()
    y_train = target_encoder.fit_transform(train_df['Performance_Class'].astype(str))
    y_test = target_encoder.transform(test_df['Performance_Class'].astype(str))
    class_ids = np.arange(len(target_encoder.classes_))
    class_names = target_encoder.classes_.tolist()

    preprocessor, X_train_raw = build_preprocessor(X_train_raw)
    english_col = 'Status of your English language proficiency'
    X_test_raw[english_col] = X_test_raw[english_col].astype('string').str.strip()
    unknown_test_english = sorted(
        set(X_test_raw[english_col].dropna().unique()) - set(ENGLISH_PROFICIENCY_MAP)
    )
    if unknown_test_english:
        raise ValueError(f'Unknown English proficiency categories in test: {unknown_test_english}')
    X_test_raw[english_col] = X_test_raw[english_col].map(ENGLISH_PROFICIENCY_MAP)

    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    metrics_rows = []
    confusion_rows = []
    predictions = pd.DataFrame({
        'row_index': test_df.index.to_numpy(),
        'true_class': target_encoder.inverse_transform(y_test),
    })
    fitted_baselines = {}

    # Non-clustered baseline classifiers.
    for model_name in MODEL_NAMES:
        model, _ = fit_branch_classifier(model_name, X_train, y_train)
        y_pred = model.predict(X_test)
        fitted_baselines[model_name] = model
        metrics_rows.append({
            'setup': 'baseline', 'model': model_name,
            'train_rows': len(train_positions), 'test_rows': len(test_positions),
            **evaluate_predictions(y_test, y_pred, class_ids),
        })
        predictions[f'baseline_{model_name}'] = target_encoder.inverse_transform(y_pred)
        append_confusion_rows(
            confusion_rows, 'baseline', model_name, y_test, y_pred, class_ids, class_names
        )

    # Fit PCA and K-Means on training rows only. Classifiers still consume the
    # complete encoded feature space, as in the hybrid cluster-then-classify flow.
    pca = PCA(n_components=PCA_VARIANCE_TARGET, svd_solver='full')
    train_pca = pca.fit_transform(X_train)
    test_pca = pca.transform(X_test)
    cluster_size_rows = []

    for k in CLUSTER_K_VALUES:
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        train_clusters = kmeans.fit_predict(train_pca)
        test_clusters = kmeans.predict(test_pca)

        for cluster_id in range(k):
            train_mask = train_clusters == cluster_id
            test_mask = test_clusters == cluster_id
            cluster_size_rows.append({
                'k': k,
                'cluster_id': cluster_id,
                'train_rows': int(train_mask.sum()),
                'test_rows': int(test_mask.sum()),
                'classes_in_train': int(np.unique(y_train[train_mask]).size),
            })

        for model_name in MODEL_NAMES:
            branch_models = {}
            fallback_clusters = []
            for cluster_id in range(k):
                train_mask = train_clusters == cluster_id
                if not np.any(train_mask):
                    branch_models[cluster_id] = fitted_baselines[model_name]
                    fallback_clusters.append(cluster_id)
                    continue
                branch, used_constant_fallback = fit_branch_classifier(
                    model_name, X_train[train_mask], y_train[train_mask]
                )
                branch_models[cluster_id] = branch
                if used_constant_fallback:
                    fallback_clusters.append(cluster_id)

            y_pred = np.empty(len(test_positions), dtype=int)
            for cluster_id in range(k):
                test_mask = test_clusters == cluster_id
                if np.any(test_mask):
                    y_pred[test_mask] = branch_models[cluster_id].predict(X_test[test_mask])

            setup = f'{k}K'
            metrics_rows.append({
                'setup': setup, 'model': model_name,
                'train_rows': len(train_positions), 'test_rows': len(test_positions),
                'fallback_cluster_count': len(fallback_clusters),
                **evaluate_predictions(y_test, y_pred, class_ids),
            })
            predictions[f'{setup}_{model_name}'] = target_encoder.inverse_transform(y_pred)
            append_confusion_rows(
                confusion_rows, setup, model_name, y_test, y_pred, class_ids, class_names
            )

    metrics = pd.DataFrame(metrics_rows)
    metrics['fallback_cluster_count'] = metrics['fallback_cluster_count'].fillna(0).astype(int)
    metrics.to_csv(output_dir / 'evaluation_metrics.csv', index=False)
    pd.DataFrame(confusion_rows).to_csv(output_dir / 'confusion_matrices.csv', index=False)
    pd.DataFrame(cluster_size_rows).to_csv(output_dir / 'cluster_sizes.csv', index=False)
    predictions.to_csv(output_dir / 'test_predictions.csv', index=False)
    split_rows = pd.concat([
        pd.DataFrame({
            'row_index': df.index.to_numpy()[train_positions],
            'partition': 'train',
        }),
        pd.DataFrame({
            'row_index': df.index.to_numpy()[test_positions],
            'partition': 'test',
        }),
    ], ignore_index=True)
    split_rows.to_csv(output_dir / 'train_test_split_indices.csv', index=False)
    plot_metric_comparison(metrics, 'accuracy', output_dir / 'accuracy_comparison.png')
    plot_metric_comparison(metrics, 'f1_macro', output_dir / 'macro_f1_comparison.png')

    print(f'Train/test: {len(train_positions)}/{len(test_positions)} rows')
    print(f'Class order: {class_names}')
    print(f'Encoded features: {X_train.shape[1]}')
    print(
        f'Train-fit PCA for clustering: {pca.n_components_} components, '
        f'{pca.explained_variance_ratio_.sum():.4f} cumulative variance'
    )
    print('\nAccuracy and macro F1 by setup and classifier:')
    print(metrics.pivot(index='model', columns='setup', values=['accuracy', 'f1_macro']).round(4).to_string())
    print('\nTrain/test cluster sizes:')
    print(pd.DataFrame(cluster_size_rows).to_string(index=False))
    print(f'Output tersimpan di: {output_dir}')
    return metrics, predictions, pd.DataFrame(cluster_size_rows)


if __name__ == '__main__':
    run_stage4(load_and_clean_data())
