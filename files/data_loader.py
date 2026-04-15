"""
Utility to prepare C-NMC dataset for CNN training.
Reads CSV labels and organizes images into:
  data/train/ALL/, data/train/HEM/
  data/val/ALL/,   data/val/HEM/
  data/test/ALL/,  data/test/HEM/

Usage:
  python data/data_loader.py
"""
import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

CSV_PATH  = 'data/C-NMC_test_prelim_phase_data_labels.csv'
IMGS_DIR  = 'data/images'
OUT_DIR   = 'data'

LABEL_MAP = {1: 'ALL', 0: 'HEM'}

def prepare_splits(test_size=0.15, val_size=0.15, random_state=42):
    df = pd.read_csv(CSV_PATH)
    df = df[df['new_names'].apply(lambda x: os.path.exists(os.path.join(IMGS_DIR, x)))]
    print(f"Found {len(df)} images on disk.")

    # Split: train / val / test
    df_train, df_test = train_test_split(
        df, test_size=test_size, stratify=df['labels'], random_state=random_state)
    df_train, df_val = train_test_split(
        df_train, test_size=val_size/(1-test_size),
        stratify=df_train['labels'], random_state=random_state)

    print(f"Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")

    for split_name, split_df in [('train', df_train), ('val', df_val), ('test', df_test)]:
        for label_int, label_str in LABEL_MAP.items():
            dest = os.path.join(OUT_DIR, split_name, label_str)
            os.makedirs(dest, exist_ok=True)
            subset = split_df[split_df['labels'] == label_int]
            for _, row in subset.iterrows():
                src = os.path.join(IMGS_DIR, row['new_names'])
                shutil.copy2(src, os.path.join(dest, row['new_names']))
        print(f"  {split_name}: ALL={len(split_df[split_df['labels']==1])}, HEM={len(split_df[split_df['labels']==0])}")

    print("\nDone! Directory structure created for CNN training.")

if __name__ == '__main__':
    prepare_splits()
