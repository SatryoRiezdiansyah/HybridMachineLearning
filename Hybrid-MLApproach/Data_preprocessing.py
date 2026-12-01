import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from Data_cleaning import load_and_clean_data

COLS_TO_DROP = [
    'What is your current CGPA?',
    'Performance_Class',
    # Kandidat redundansi dari screening Pearson pada Correlation_analysis.py
    # (ambang adaptasi |r| >= 0.75; verifikasi lewat laporan hasil aktual).
    'Current Semester',
    'H.S.C passing year',
]

FREE_TEXT_COLS = [
    'What are the skills do you have ?',
    'What is you interested area?',
]

ENGLISH_PROFICIENCY_MAP = {
    'Basic': 0,
    'Intermediate': 1,
    'Advance': 2,
}


def encode_features(df, rare_threshold=15):
    """Select features, group rare categories, and encode inputs and target."""
    # 1. Hapus kolom target mentah & fitur dengan multikolinearitas tinggi (|r| > 0.80)
    X_raw = df.drop(columns=COLS_TO_DROP).copy()
    le = LabelEncoder()
    y = le.fit_transform(df['Performance_Class'])  # Fair=0, Good=1, Weak=2

    # 2. Kelompokkan kategori langka (frekuensi < rare_threshold) pada kolom teks bebas
    for col in FREE_TEXT_COLS:
        freq = X_raw[col].value_counts()
        rare_cats = freq[freq < rare_threshold].index
        X_raw[col] = X_raw[col].replace(rare_cats, 'other')

    # 3. Ordinal encoding untuk tingkat kemahiran bahasa Inggris
    eng_col = 'Status of your English language proficiency'
    X_raw[eng_col] = X_raw[eng_col].str.strip().map(ENGLISH_PROFICIENCY_MAP)

    # 4. One-Hot Encoding untuk sisa kolom kategorikal (sesuai Bagian 3.2 paper)
    X_encoded = pd.get_dummies(X_raw, drop_first=True, dtype=float)

    return X_encoded, y, le


def preprocess_data(df, rare_threshold=15):
    """Encode features and apply Z-score standardization (Persamaan 1 paper)."""
    X_encoded, y, le = encode_features(df, rare_threshold=rare_threshold)

    # 5. Z-Score Standardization: z = (x - mean) / std
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_encoded)
    X_scaled_df = pd.DataFrame(
        X_scaled, columns=X_encoded.columns, index=X_encoded.index
    )

    return X_scaled_df, y, scaler, le


if __name__ == '__main__':
    df_clean = load_and_clean_data()
    X_scaled_df, y, scaler, le = preprocess_data(df_clean)
    print(f'Dimensi fitur setelah encoding & scaling: {X_scaled_df.shape}')
    print(f'Total missing values fitur: {int(X_scaled_df.isna().sum().sum())}')
    print('Mapping kelas target:', dict(zip(le.classes_, le.transform(le.classes_))))
