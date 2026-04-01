import cv2
import numpy as np


def preprocess_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Image not found: {image_path}")
    thresh, _ = _process(img)
    return thresh


def preprocess_array(img_array):
    """Accepts a numpy RGB array (used by streamlit_app.py). Returns (thresh, mode)."""
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY) \
           if len(img_array.shape) == 3 else img_array
    return _process(gray)


def _process(gray):
    mean_brightness = np.mean(gray)
    print(f"  [preprocess] mean brightness={mean_brightness:.1f}")

    if mean_brightness < 127:
        # ── DARK BACKGROUND (digital drawing) ──────────────────────────
        # High contrast, no paper noise. Simple Otsu global threshold.
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mode = "Otsu (dark bg)"
        print(f"  [preprocess] {mode}")

        # Light closing only — merges broken strokes without eroding thin ones
        kernel = np.ones((3, 3), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    else:
        # ── LIGHT BACKGROUND (paper / whiteboard) ──────────────────────
        # Paper grain creates noise. Strategy:
        #   1. Stronger blur to suppress grain before thresholding
        #   2. Large block + high C for adaptive threshold
        #   3. Median blur to kill speckles
        #   4. NO morphological open — open erodes thin strokes like minus signs
        #   5. Gentle closing only to reconnect any broken strokes

        blurred = cv2.GaussianBlur(gray, (7, 7), 0)

        thresh = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31, 10
        )

        # Median blur removes salt-and-pepper speckles without eroding strokes
        # kernel=3 is safe — larger values start to thin real strokes
        thresh = cv2.medianBlur(thresh, 3)

        # Stroke thickening: dilate slightly so thin minus strokes survive
        # the area filter in segmentation. Use a horizontal kernel so we
        # only thicken horizontally — this helps minus/dash without bloating digits.
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
        thresh = cv2.dilate(thresh, h_kernel, iterations=1)

        # Light closing to reconnect broken strokes
        close_kernel = np.ones((2, 2), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel)

        mode = "Adaptive (light bg)"
        print(f"  [preprocess] {mode}")

    return thresh, mode