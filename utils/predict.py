import cv2
import numpy as np
from tensorflow.keras.models import load_model

#model = load_model("model/model_retrained.h5")

import os
_base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = load_model(os.path.join(_base, "model", "model_retrained.h5"))

class_map = {
    0:'0', 1:'1', 2:'2', 3:'3', 4:'4',
    5:'5', 6:'6', 7:'7', 8:'8', 9:'9',
    10:'+', 11:'-', 12:'*', 13:'/'
}


# ── SHAPE-BASED DETECTORS ─────────────────────────────────────

def is_plus(img):
    edges = cv2.Canny(img, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 10, minLineLength=10, maxLineGap=5)
    if lines is None:
        return False
    vertical, horizontal = 0, 0
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if abs(x1 - x2) < 3: vertical   += 1
        if abs(y1 - y2) < 3: horizontal += 1
    return vertical >= 2 and horizontal >= 2


def is_multiply(img):
    edges = cv2.Canny(img, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 10, minLineLength=10, maxLineGap=5)
    if lines is None:
        return False
    diag1, diag2 = 0, 0
    for line in lines:
        x1, y1, x2, y2 = line[0]
        dx = x2 - x1
        dy = y2 - y1
        if abs(dx) < 5:
            continue
        slope = dy / dx
        if  0.5 < slope <  2: diag1 += 1
        if -2   < slope < -0.5: diag2 += 1
    return diag1 >= 2 and diag2 >= 2


def is_minus(img):
    """Detect '-': wide relative to height, horizontal pixels in center band,
    horizontal Hough lines present, no vertical lines."""
    h, w = img.shape

    # Shape: minus is much wider than tall
    if w < h * 1.5:
        return False

    # Pixel density: most white pixels should be in vertical center band
    mid_top  = h // 3
    mid_bot  = 2 * h // 3
    center_px = float(np.sum(img[mid_top:mid_bot, :]))
    total_px  = float(np.sum(img))
    if total_px == 0 or (center_px / total_px) < 0.5:
        return False

    # Hough: at least one horizontal line, no vertical lines
    edges = cv2.Canny(img, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 8, minLineLength=8, maxLineGap=5)
    if lines is None:
        return False
    horizontal, vertical = 0, 0
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if abs(y1 - y2) < 4: horizontal += 1
        if abs(x1 - x2) < 4: vertical   += 1
    return horizontal >= 1 and vertical == 0


def is_divide(img):
    """Detect '/': single diagonal line, no vertical or horizontal lines."""
    edges = cv2.Canny(img, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 10, minLineLength=10, maxLineGap=5)
    if lines is None:
        return False
    diagonal, vertical, horizontal = 0, 0, 0
    for line in lines:
        x1, y1, x2, y2 = line[0]
        dx = x2 - x1
        dy = y2 - y1
        if abs(dx) < 3:
            vertical += 1
            continue
        slope = dy / dx
        if abs(slope) < 0.2:
            horizontal += 1
        elif 0.5 < slope < 2:
            diagonal += 1
    return diagonal >= 1 and vertical == 0 and horizontal == 0


# ── MAIN PREDICTION ───────────────────────────────────────────

def predict_symbol(img):
    h, w = img.shape
    if w < 8 or h < 8:
        return ''

    # ── Special case: minus sign pre-check ──────────────────
    # The minus sign is thin and short — the ML model often misses it
    # or gets low confidence because it looks like noise. Check it first
    # using the shape rule, BEFORE running ML. Only do this if the image
    # is significantly wider than tall (aspect ratio > 2), which rules
    # out digits that happen to be wide.
    if w > h * 2.0 and is_minus(img):
        print(f"  [rule-pre] detected '-' (aspect={w/h:.1f})")
        return '-'

    # ── ML prediction ────────────────────────────────────────
    img_norm = img / 255.0
    img_norm = img_norm.reshape(1, 28, 28, 1)
    pred       = model.predict(img_norm, verbose=0)
    label      = int(np.argmax(pred))
    confidence = float(np.max(pred))
    symbol     = class_map.get(label, '')

    print(f"  [ML] top={symbol!r} confidence={confidence:.2f}")

    # High confidence — trust ML directly
    if confidence >= 0.75:
        return symbol

    # Low confidence — try shape rules as fallback
    if is_plus(img):
        print("  [rule] overriding to '+'")
        return '+'
    if is_multiply(img):
        print("  [rule] overriding to '*'")
        return '*'
    if is_minus(img):
        print("  [rule] overriding to '-'")
        return '-'
    if is_divide(img):
        print("  [rule] overriding to '/'")
        return '/'

    if confidence >= 0.5:
        return symbol

    print(f"  [skip] confidence too low ({confidence:.2f}), dropping token")
    return ''