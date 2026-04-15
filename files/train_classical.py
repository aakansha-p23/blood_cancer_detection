"""
Train Random Forest and SVM classifiers on C-NMC blood cancer dataset.

Usage:
  python training/train_classical.py

Expects:
  data/C-NMC_test_prelim_phase_data_labels.csv
  data/images/  (directory with .bmp image files)

Outputs:
  models/rf_model.pkl
  models/svm_model.pkl
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'models'))

from random_forest import load_dataset, train_random_forest
from svm_classifier import train_svm

CSV_PATH  = 'data/C-NMC_test_prelim_phase_data_labels.csv'
IMGS_DIR  = 'data/images'

if __name__ == '__main__':
    print("=" * 55)
    print("  C-NMC Blood Cancer Detection — Classical ML Training")
    print("=" * 55)

    print("\n[1/3] Loading dataset and extracting features...")
    X, y = load_dataset(CSV_PATH, IMGS_DIR)
    print(f"Feature matrix: {X.shape}  |  Labels: ALL={int((y==1).sum())} HEM={int((y==0).sum())}")

    print("\n[2/3] Training Random Forest (300 trees, SMOTE, 5-fold CV)...")
    rf_model = train_random_forest(X, y, save_path='models/rf_model.pkl')

    print("\n[3/3] Training SVM with RBF kernel (GridSearchCV, PCA-128)...")
    svm_model = train_svm(X, y, save_path='models/svm_model.pkl')

    print("\n" + "=" * 55)
    print("  Training complete. Models saved to models/")
    print("  Launch the app:  python app/app.py")
    print("=" * 55)
