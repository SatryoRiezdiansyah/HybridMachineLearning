"""Stage 5: aggregate and per-class evaluation of Stage 4 test predictions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parent
PREDICTIONS_PATH = ROOT / 'outputs' / 'supervised' / 'test_predictions.csv'
DEFAULT_OUTPUT_DIR = ROOT / 'outputs' / 'evaluation'
MODEL_NAMES = ('KNN', 'SVM', 'NB', 'RF', 'DT')
SETUPS = ('baseline', '2K', '3K', '4K')


def calculate_metrics(predictions):
    """Calculate overall and one-vs-rest metrics for each saved test model."""
    required = {'true_class'} | {
        f'{setup}_{model}' for setup in SETUPS for model in MODEL_NAMES
    }
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise KeyError(f'Missing prediction columns: {missing}')

    y_true = predictions['true_class'].astype(str).to_numpy()
    classes = sorted(np.unique(y_true))
    supports = pd.Series(y_true).value_counts().reindex(classes, fill_value=0)
    minority_class = supports.idxmin()

    aggregate_rows = []
    class_rows = []
    for setup in SETUPS:
        for model in MODEL_NAMES:
            y_pred = predictions[f'{setup}_{model}'].astype(str).to_numpy()
            precision, recall, f1, support = precision_recall_fscore_support(
                y_true, y_pred, labels=classes, zero_division=0
            )
            aggregate_rows.append({
                'setup': setup,
                'model': model,
                'accuracy': accuracy_score(y_true, y_pred),
                'cohen_kappa': cohen_kappa_score(y_true, y_pred, labels=classes),
                'precision_macro': precision_recall_fscore_support(
                    y_true, y_pred, labels=classes, average='macro', zero_division=0
                )[0],
                'recall_macro': precision_recall_fscore_support(
                    y_true, y_pred, labels=classes, average='macro', zero_division=0
                )[1],
                'f1_macro': precision_recall_fscore_support(
                    y_true, y_pred, labels=classes, average='macro', zero_division=0
                )[2],
                'precision_weighted': precision_recall_fscore_support(
                    y_true, y_pred, labels=classes, average='weighted', zero_division=0
                )[0],
                'recall_weighted': precision_recall_fscore_support(
                    y_true, y_pred, labels=classes, average='weighted', zero_division=0
                )[1],
                'f1_weighted': precision_recall_fscore_support(
                    y_true, y_pred, labels=classes, average='weighted', zero_division=0
                )[2],
                'test_rows': len(y_true),
            })
            for class_name, p, r, score, n in zip(classes, precision, recall, f1, support):
                class_rows.append({
                    'setup': setup,
                    'model': model,
                    'class': class_name,
                    'precision': p,
                    'recall': r,
                    'f1_score': score,
                    'support': int(n),
                    'is_minority_class': class_name == minority_class,
                })

    return pd.DataFrame(aggregate_rows), pd.DataFrame(class_rows), minority_class


def plot_fig6_comparison(overall, output_path):
    """Create a two-panel Accuracy/Kappa comparison inspired by paper Fig. 6."""
    setup_order = list(SETUPS)
    x = np.arange(len(MODEL_NAMES))
    width = 0.19
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True, constrained_layout=True)
    for ax, metric, title in zip(
        axes,
        ('accuracy', 'cohen_kappa'),
        ('Accuracy', "Cohen's Kappa"),
    ):
        for i, setup in enumerate(setup_order):
            values = (
                overall[overall['setup'] == setup]
                .set_index('model')
                .reindex(MODEL_NAMES)[metric]
            )
            ax.bar(x + (i - 1.5) * width, values, width, label=setup)
        ax.set_title(title)
        ax.set_xticks(x, MODEL_NAMES)
        ax.set_xlabel('Classifier')
        ax.set_ylim(0, 1)
        ax.grid(axis='y', alpha=0.25)
    axes[0].set_ylabel('Score')
    axes[1].legend(title='Training setup')
    fig.suptitle('Baseline vs Clustered Classical Classifiers')
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_minority_class_metrics(per_class, minority_class, output_path):
    """Plot precision, recall, and F1 for the least-supported test class."""
    subset = per_class[per_class['class'] == minority_class]
    x = np.arange(len(MODEL_NAMES))
    width = 0.19
    metrics = ('precision', 'recall', 'f1_score')
    titles = ('Precision', 'Recall', 'F1-score')
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True, constrained_layout=True)
    for ax, metric, title in zip(axes, metrics, titles):
        for i, setup in enumerate(SETUPS):
            values = (
                subset[subset['setup'] == setup]
                .set_index('model')
                .reindex(MODEL_NAMES)[metric]
            )
            ax.bar(x + (i - 1.5) * width, values, width, label=setup)
        ax.set_title(title)
        ax.set_xticks(x, MODEL_NAMES)
        ax.set_xlabel('Classifier')
        ax.set_ylim(0, 1)
        ax.grid(axis='y', alpha=0.25)
    axes[0].set_ylabel(f'Score for minority class: {minority_class}')
    axes[-1].legend(title='Training setup')
    fig.suptitle(f'Minority-class Performance ({minority_class})')
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def run_evaluation(predictions_path=PREDICTIONS_PATH, output_dir=DEFAULT_OUTPUT_DIR):
    """Recompute Stage 5 metrics from the held-out predictions and save reports."""
    predictions_path = Path(predictions_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_csv(predictions_path)
    overall, per_class, minority_class = calculate_metrics(predictions)
    overall.to_csv(output_dir / 'overall_metrics.csv', index=False)
    per_class.to_csv(output_dir / 'per_class_metrics.csv', index=False)
    plot_fig6_comparison(overall, output_dir / 'accuracy_kappa_comparison.png')
    plot_minority_class_metrics(
        per_class, minority_class, output_dir / 'minority_class_metrics.png'
    )

    supports = (
        per_class[per_class['setup'] == 'baseline']
        .groupby('class', as_index=False)['support'].first()
        .sort_values('support')
    )
    print(f'Test rows: {len(predictions)}')
    print('Test class supports (ascending):')
    print(supports.to_string(index=False))
    print(f'Minority class: {minority_class}')
    print("\nAccuracy, Cohen's Kappa, macro precision/recall/F1:")
    print(
        overall[['setup', 'model', 'accuracy', 'cohen_kappa',
                 'precision_macro', 'recall_macro', 'f1_macro']]
        .to_string(index=False, formatters={
            metric: '{:.4f}'.format for metric in (
                'accuracy', 'cohen_kappa', 'precision_macro', 'recall_macro', 'f1_macro'
            )
        })
    )
    print(f'Output tersimpan di: {output_dir}')
    return overall, per_class


if __name__ == '__main__':
    run_evaluation()
