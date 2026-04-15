import numpy as np
import os
import joblib
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE
from feature_extractor import extract_features


def train_svm(X, y, save_path='models/svm_model.pkl'):
    """
    Train SVM with RBF kernel using a Pipeline:
    StandardScaler → PCA (128 components) → SVC (RBF).
    Uses GridSearchCV for hyperparameter tuning.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )

    # Balance classes with SMOTE before training
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE — ALL: {(y_res==1).sum()}, HEM: {(y_res==0).sum()}")

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=128, random_state=42)),
        ('svm', SVC(
            kernel='rbf',
            probability=True,     # Platt scaling for calibrated probabilities
            class_weight='balanced',
            random_state=42
        ))
    ])

    # Hyperparameter search over C and gamma
    param_grid = {
        'svm__C': [0.1, 1, 10, 100],
        'svm__gamma': ['scale', 'auto', 0.001, 0.01]
    }
    grid = GridSearchCV(
        pipeline, param_grid,
        cv=5, scoring='f1',
        n_jobs=-1, verbose=1
    )
    grid.fit(X_res, y_res)

    print(f"\nBest params:  {grid.best_params_}")
    print(f"Best CV F1:   {grid.best_score_:.3f}")

    best = grid.best_estimator_
    y_pred = best.predict(X_test)
    y_prob = best.predict_proba(X_test)[:, 1]
    print("\n" + classification_report(y_test, y_pred, target_names=['HEM', 'ALL']))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.3f}")

    # Decision function margin distance (confidence proxy)
    margins = best.decision_function(X_test)
    print(f"Mean margin distance: {np.abs(margins).mean():.3f}")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(best, save_path)
    print(f"\nModel saved → {save_path}")
    return best


def predict(model_path, image_path):
    """Predict ALL vs HEM for a single image using trained SVM pipeline."""
    model = joblib.load(model_path)
    feats = extract_features(image_path)
    prob = model.predict_proba([feats])[0]
    margin = float(model.decision_function([feats])[0])
    label = "ALL" if prob[1] > 0.5 else "HEM"
    return {
        "label": label,
        "confidence_ALL": round(float(prob[1]), 4),
        "confidence_HEM": round(float(prob[0]), 4),
        "margin_distance": round(margin, 4)   # distance from hyperplane
    }


if __name__ == '__main__':
    from random_forest import load_dataset
    X, y = load_dataset(
        'data/C-NMC_test_prelim_phase_data_labels.csv',
        'data/images'
    )
    train_svm(X, y)
