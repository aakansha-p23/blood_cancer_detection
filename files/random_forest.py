import numpy as np
import pandas as pd
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE
from feature_extractor import extract_features


def load_dataset(csv_path, images_dir):
    """Load images and labels from C-NMC dataset CSV."""
    df = pd.read_csv(csv_path)
    X, y = [], []
    skipped = 0
    for _, row in df.iterrows():
        img_path = os.path.join(images_dir, row['new_names'])
        if os.path.exists(img_path):
            try:
                feats = extract_features(img_path)
                X.append(feats)
                y.append(row['labels'])
            except Exception as e:
                print(f"  Skipping {row['new_names']}: {e}")
                skipped += 1
        else:
            skipped += 1
    print(f"Loaded: {len(X)} samples, skipped: {skipped}")
    return np.array(X), np.array(y)


def train_random_forest(X, y, save_path='models/rf_model.pkl'):
    """
    Train Random Forest on HOG+LBP+color features.
    Handles class imbalance with SMOTE. Evaluates with 5-fold CV.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )

    # Oversample minority class (HEM) with SMOTE
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE — ALL: {(y_res==1).sum()}, HEM: {(y_res==0).sum()}")

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_split=5,
        class_weight='balanced',
        n_jobs=-1,
        random_state=42,
        oob_score=True
    )

    # 5-fold stratified cross validation on training set
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(rf, X_res, y_res, cv=cv, scoring='f1')
    print(f"\nCV F1:  {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    rf.fit(X_res, y_res)
    print(f"OOB Score: {rf.oob_score_:.3f}")

    # Final evaluation on held-out test set
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]
    print("\n" + classification_report(y_test, y_pred, target_names=['HEM', 'ALL']))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.3f}")

    # Top feature importances
    top_idx = np.argsort(rf.feature_importances_)[::-1][:10]
    print(f"\nTop 10 feature indices: {top_idx}")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(rf, save_path)
    print(f"\nModel saved → {save_path}")
    return rf


def predict(model_path, image_path):
    """Predict ALL vs HEM for a single image using trained Random Forest."""
    model = joblib.load(model_path)
    feats = extract_features(image_path)
    prob = model.predict_proba([feats])[0]
    label = "ALL" if prob[1] > 0.5 else "HEM"
    return {
        "label": label,
        "confidence_ALL": round(float(prob[1]), 4),
        "confidence_HEM": round(float(prob[0]), 4),
        "tree_vote_ratio": round(float(prob[1]), 4)
    }


if __name__ == '__main__':
    X, y = load_dataset(
        'data/C-NMC_test_prelim_phase_data_labels.csv',
        'data/images'
    )
    train_random_forest(X, y)
