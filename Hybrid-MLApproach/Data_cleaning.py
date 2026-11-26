from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parent / 'Students_Performance_data_set.xlsx'
)
DEFAULT_SHEET_NAME = 'Students_Performance_data_set'


def parse_attendance(val):
    """Parse attendance values, converting range strings like '94-98' to their midpoint."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if '-' in s:
        low, high = s.split('-', maxsplit=1)
        return (float(low) + float(high)) / 2.0
    return float(s)


def load_and_clean_data(
    filepath=DEFAULT_DATASET_PATH, sheet_name=DEFAULT_SHEET_NAME
):
    """Load the student performance Excel dataset and apply cleaning steps."""
    # 1. Load dataset
    df = pd.read_excel(filepath, sheet_name=sheet_name)

    # 2. Hapus kolom konstan ('Program' hanya berisi 'BCSE')
    if 'Program' in df.columns:
        df = df.drop(columns=['Program'])

    # 3. Bersihkan kolom 'Average attendance on class' (konversi rentang '94-98' -> 96.0)
    df['Average attendance on class'] = df['Average attendance on class'].apply(
        parse_attendance
    )

    # 4. Standardisasi inkonsistensi kategori & imputasi missing value
    df['Do you have any health issues?'] = (
        df['Do you have any health issues?']
        .astype(str)
        .str.strip()
        .replace({'no': 'No', 'N': 'No'})
    )

    df['What is you interested area?'] = (
        df['What is you interested area?']
        .astype(str)
        .str.strip()
        .replace({
            'Data Schince': 'Data Science',
            'NETWORKING': 'Networking',
            'Web development': 'Web Development',
            'Web developing': 'Web Development',
            'Cyber security': 'Cyber Security',
            'Syber Security': 'Cyber Security',
            'Cybersecurity': 'Cyber Security',
        })
    )

    df['What is your relationship status?'] = (
        df['What is your relationship status?']
        .astype(str)
        .str.strip()
        .replace({'In a relationship': 'Relationship'})
    )

    # Imputasi 1 nilai 'None' yang dibaca sebagai NaN oleh pandas.read_excel
    skills_col = 'What are the skills do you have ?'
    df[skills_col] = df[skills_col].fillna('None').astype(str).str.strip()

    # 5. Bentuk target multi-class dari 'What is your current CGPA?'
    bins = [-0.01, 2.999, 3.499, 4.01]
    labels = ['Weak', 'Fair', 'Good']
    df['Performance_Class'] = pd.cut(
        df['What is your current CGPA?'], bins=bins, labels=labels
    )

    return df


if __name__ == '__main__':
    df_clean = load_and_clean_data()
    print(f'Ukuran dataset setelah cleaning: {df_clean.shape}')
    print(f'Total missing values: {int(df_clean.isna().sum().sum())}')
    print('\nDistribusi Kelas Target:')
    print(df_clean['Performance_Class'].value_counts())
