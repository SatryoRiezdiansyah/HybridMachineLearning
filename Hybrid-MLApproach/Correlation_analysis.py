"""Pairwise Pearson analysis for numeric student-performance features.

Run this module after installing pandas, openpyxl, and matplotlib. It writes
the correlation matrix, a Fig. 2-style heatmap, and a list of highly correlated
pairs to the ``outputs/correlation`` folder beside this file.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from Data_cleaning import load_and_clean_data

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / 'outputs' / 'correlation'
TARGET_COLUMN = 'Performance_Class'
RAW_TARGET_COLUMN = 'What is your current CGPA?'
TARGET_ORDER = {'Weak': 0, 'Fair': 1, 'Good': 2}
DEFAULT_CORRELATION_THRESHOLD = 0.75
NUMERIC_FEATURES = [
    'University Admission year',
    'Age',
    'H.S.C passing year',
    'Current Semester',
    'How many hour do you study daily?',
    'How many times do you seat for study in a day?',
    'How many hour do you spent daily in social media?',
    'Average attendance on class',
    'How many hour do you spent daily on your skill development?',
    'What was your previous SGPA?',
    'How many Credit did you have completed?',
    'What is your monthly family income?',
]


def build_correlation_matrix(df):
    """Return numeric predictor correlations and the ordered target.

    Nominal categorical columns are intentionally excluded: assigning arbitrary
    integer labels to them would make Pearson correlations misleading. The raw
    CGPA is also excluded because ``Performance_Class`` is derived from it.
    """
    if TARGET_COLUMN not in df.columns:
        raise KeyError(f"Required target column is missing: {TARGET_COLUMN!r}")

    missing_features = [col for col in NUMERIC_FEATURES if col not in df.columns]
    if missing_features:
        raise KeyError(f"Required numeric feature columns are missing: {missing_features}")

    # Some quantitative survey answers are stored as text in a small number of
    # Excel cells. Coercion keeps valid numeric observations and treats the rest
    # as missing; Pearson then uses pairwise complete observations.
    numeric_features = df[NUMERIC_FEATURES].apply(pd.to_numeric, errors='coerce')
    numeric_features = numeric_features.loc[
        :, numeric_features.nunique(dropna=True) > 1
    ]

    ordered_target = (
        df[TARGET_COLUMN].map(TARGET_ORDER).astype(float).rename(TARGET_COLUMN)
    )
    if ordered_target.isna().any():
        unknown = sorted(df.loc[ordered_target.isna(), TARGET_COLUMN].dropna().astype(str).unique())
        raise ValueError(f"Unexpected or missing target classes: {unknown}")

    correlation_data = pd.concat([numeric_features, ordered_target], axis=1)
    correlation_data = correlation_data.dropna(axis=1, how='all')
    return correlation_data.corr(method='pearson')


def find_correlated_pairs(correlation_matrix, threshold=DEFAULT_CORRELATION_THRESHOLD):
    """Return predictor-pair correlations meeting the absolute threshold."""
    if not 0 < threshold <= 1:
        raise ValueError('threshold must be greater than 0 and at most 1')

    pairs = []
    columns = list(correlation_matrix.columns)
    for row_index, left in enumerate(columns):
        for right in columns[row_index + 1:]:
            # Keep target associations visible in the matrix, but only report
            # feature-to-feature redundancy as a feature-selection candidate.
            if TARGET_COLUMN in (left, right):
                continue
            value = correlation_matrix.loc[left, right]
            if pd.notna(value) and abs(value) >= threshold:
                pairs.append((left, right, float(value)))
    return sorted(pairs, key=lambda item: abs(item[2]), reverse=True)


def save_correlation_heatmap(correlation_matrix, output_path):
    """Save a labeled Pearson correlation heatmap in the style of Fig. 2."""
    size = max(7, min(16, 0.7 * len(correlation_matrix.columns) + 3))
    fig, ax = plt.subplots(figsize=(size, size * 0.82), constrained_layout=True)
    image = ax.imshow(correlation_matrix, cmap='coolwarm', vmin=-1, vmax=1)
    labels = list(correlation_matrix.columns)
    ax.set_xticks(range(len(labels)), labels=labels, rotation=70, ha='right')
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_title('Pairwise Pearson Correlation (numeric features + target)')
    fig.colorbar(image, ax=ax, label='Pearson correlation coefficient (r)')

    if len(labels) <= 12:
        for row in range(len(labels)):
            for col in range(len(labels)):
                value = correlation_matrix.iloc[row, col]
                if pd.notna(value):
                    ax.text(col, row, f'{value:.2f}', ha='center', va='center', fontsize=8)

    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def analyze_correlations(
    df,
    output_dir=DEFAULT_OUTPUT_DIR,
    threshold=DEFAULT_CORRELATION_THRESHOLD,
):
    """Create the matrix, heatmap, and strong-pair report; return both tables."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    correlation_matrix = build_correlation_matrix(df)
    pairs = find_correlated_pairs(correlation_matrix, threshold=threshold)
    correlation_matrix.to_csv(output_dir / 'pearson_correlation_matrix.csv', index=True)
    pd.DataFrame(pairs, columns=['feature_1', 'feature_2', 'pearson_r']).to_csv(
        output_dir / 'high_correlation_pairs.csv', index=False
    )
    save_correlation_heatmap(correlation_matrix, output_dir / 'pearson_correlation_heatmap.png')

    print(f'Fitur dan target di matriks korelasi: {len(correlation_matrix.columns)}')
    print(f'Pasangan fitur dengan |r| >= {threshold:.2f}:')
    if pairs:
        for left, right, value in pairs:
            print(f'  {left} <-> {right}: r={value:.3f}')
    else:
        print('  Tidak ada pasangan yang melewati ambang.')
    print(f'Output tersimpan di: {output_dir}')
    return correlation_matrix, pairs


if __name__ == '__main__':
    analyze_correlations(load_and_clean_data())
