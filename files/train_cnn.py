"""
Train CNN (ResNet-50) on C-NMC blood cancer dataset.

Usage:
  python training/train_cnn.py

Expects images organized as:
  data/train/ALL/  (cancer cell images)
  data/train/HEM/  (normal cell images)
  data/val/ALL/
  data/val/HEM/

Use data_loader.py to create this split from the CSV first.

Output:
  models/cnn_model.h5
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'models'))

from cnn_model import train_cnn

TRAIN_DIR = 'data/train'
VAL_DIR   = 'data/val'
SAVE_PATH = 'models/cnn_model.h5'

if __name__ == '__main__':
    print("=" * 55)
    print("  C-NMC Blood Cancer Detection — CNN Training")
    print("  Model: ResNet-50 transfer learning")
    print("  Input: 224×224 RGB  |  Classes: ALL / HEM")
    print("=" * 55)

    if not os.path.isdir(TRAIN_DIR):
        print(f"\nERROR: {TRAIN_DIR} not found.")
        print("Run data_loader.py to create train/val splits first.")
        sys.exit(1)

    model, history = train_cnn(TRAIN_DIR, VAL_DIR, SAVE_PATH)

    print("\n" + "=" * 55)
    print("  CNN training complete.")
    print(f"  Best val accuracy: {max(history.history['val_accuracy']):.4f}")
    print(f"  Model saved → {SAVE_PATH}")
    print("=" * 55)
