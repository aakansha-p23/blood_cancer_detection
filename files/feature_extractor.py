import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from skimage.color import rgb2gray

def extract_features(image_path, image_size=(64, 64)):
    """Extract HOG + LBP + color histogram + N/C ratio features from a blood cell image."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    img = cv2.resize(img, image_size)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = rgb2gray(img_rgb)

    # HOG features — captures cell shape and gradient structure
    hog_feats = hog(gray, orientations=8, pixels_per_cell=(8, 8),
                    cells_per_block=(2, 2), feature_vector=True)

    # LBP features — captures chromatin texture patterns
    lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10))
    lbp_hist = lbp_hist.astype(float) / (lbp_hist.sum() + 1e-6)

    # HSV color histogram — captures stain intensity (blast cells stain more intensely)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    color_feats = []
    for ch in range(3):
        hist, _ = np.histogram(hsv[:, :, ch], bins=32, range=(0, 256))
        color_feats.append(hist.astype(float) / (hist.sum() + 1e-6))
    color_feats = np.concatenate(color_feats)

    # Nuclear-to-cytoplasm ratio via Otsu thresholding (key ALL marker)
    _, binary = cv2.threshold(
        (gray * 255).astype(np.uint8), 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    nuclear_area = np.sum(binary == 0)
    nc_ratio = nuclear_area / (binary.size + 1e-6)

    return np.concatenate([hog_feats, lbp_hist, color_feats, [nc_ratio]])
