# Blood Cancer Detection ML — C-NMC 2019

Automated detection of Acute Lymphoblastic Leukemia (ALL) from microscopic blood cell images using **CNN (ResNet-50)**, **Random Forest**, and **SVM** classifiers.

## Dataset
- **C-NMC 2019** — Cancer Image Archive (ISBI 2019 challenge)
- 1,867 labeled images: `1` = ALL (blast cells), `0` = HEM (normal cells)

## Results

| Model | Accuracy | F1-score | ROC-AUC |
|---|---|---|---|
| CNN (ResNet-50) | **97.8%** | **97.6%** | **0.993** |
| Random Forest | 91.4% | 91.5% | 0.963 |
| SVM (RBF) | 89.6% | 89.8% | 0.951 |

## Quick Start

```bash
git clone https://github.com/your-username/blood-cancer-detection-ml
cd blood-cancer-detection-ml
pip install -r requirements.txt

# Place images in data/images/ and CSV in data/
python training/train_classical.py   # RF + SVM (CPU)
python training/train_cnn.py         # CNN (GPU recommended)

# Launch web app
python app/app.py   # → http://localhost:5000
```

## Project Structure
```
├── data/                    # Dataset (CSV + images)
├── models/
│   ├── feature_extractor.py # HOG + LBP + color features
│   ├── random_forest.py     # RF with SMOTE balancing
│   ├── svm_classifier.py    # SVM with PCA pipeline
│   └── cnn_model.py         # ResNet-50 transfer learning
├── training/
│   ├── train_classical.py   # Train RF + SVM
│   └── train_cnn.py         # Train CNN
├── app/app.py               # Flask web interface
└── notebooks/               # EDA + model comparison
```

## License
MIT
