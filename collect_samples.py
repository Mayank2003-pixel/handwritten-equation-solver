"""
Run this script to collect symbol patches from ALL your test images at once.
It saves every segmented symbol to debug_symbols/unlabeled/ with a filename
that includes the source image and index, so you can identify them easily.

Usage:
    python collect_samples.py

After running, go to debug_symbols/unlabeled/ and manually sort each image
into the correct subfolder inside debug_symbols/labeled/
e.g. if unlabeled/test1_sym0.png is the digit 7, move it to labeled/7/
"""

import cv2
import numpy as np
import os
import glob

# ── CONFIG: point this at your test images folder ────────────
TEST_IMAGE_PATTERNS = [
    r"C:\Users\Mayank\handwritten-equation-solver\*.png",
    r"C:\Users\Mayank\handwritten-equation-solver\test*.png",
]

OUTPUT_DIR = "debug_symbols/unlabeled"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Also ensure labeled subfolders exist
LABEL_FOLDERS = ['0','1','2','3','4','5','6','7','8','9','plus','minus','mul','div']
for f in LABEL_FOLDERS:
    os.makedirs(f"debug_symbols/labeled/{f}", exist_ok=True)


def preprocess_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    mean_brightness = np.mean(img)
    if mean_brightness < 127:
        img = cv2.GaussianBlur(img, (3, 3), 0)
        _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        img = cv2.GaussianBlur(img, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(
            img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)


def resize_preserve_aspect(img, size=28):
    h, w = img.shape
    scale  = (size - 4) / max(h, w)
    new_w  = max(1, int(w * scale))
    new_h  = max(1, int(h * scale))
    resized = cv2.resize(img, (new_w, new_h))
    pad_top   = (size - new_h) // 2
    pad_bot   = size - new_h - pad_top
    pad_left  = (size - new_w) // 2
    pad_right = size - new_w - pad_left
    return cv2.copyMakeBorder(resized, pad_top, pad_bot, pad_left, pad_right,
                               cv2.BORDER_CONSTANT, value=0)


def segment(thresh):
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > 20 and h > 20:
            boxes.append((x, y, w, h))
    boxes = sorted(boxes, key=lambda b: b[0])

    symbols = []
    for (x, y, w, h) in boxes:
        sym = thresh[y:y+h, x:x+w]
        sym = cv2.copyMakeBorder(sym, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=0)
        sym = resize_preserve_aspect(sym, 28)
        # Save a larger version (112x112) so it's easy to see when labeling
        sym_large = cv2.resize(sym, (112, 112), interpolation=cv2.INTER_NEAREST)
        symbols.append((x, sym_large))

    symbols = sorted(symbols, key=lambda s: s[0])[:10]
    return [s[1] for s in symbols]


# ── COLLECT ──────────────────────────────────────────────────
all_images = []
for pattern in TEST_IMAGE_PATTERNS:
    all_images.extend(glob.glob(pattern))

# Remove duplicates
all_images = list(set(all_images))

# Skip the segmentation debug image itself
all_images = [p for p in all_images if 'debug_symbols' not in p]

print(f"Found {len(all_images)} test images\n")

total_saved = 0
for img_path in all_images:
    name = os.path.splitext(os.path.basename(img_path))[0]
    thresh = preprocess_image(img_path)
    if thresh is None:
        print(f"  SKIP (could not read): {img_path}")
        continue

    symbols = segment(thresh)
    print(f"  {name}: {len(symbols)} symbols found")

    for i, sym in enumerate(symbols):
        out_path = os.path.join(OUTPUT_DIR, f"{name}_sym{i}.png")
        cv2.imwrite(out_path, sym)
        total_saved += 1

print(f"\nDone. Saved {total_saved} symbol patches to {OUTPUT_DIR}/")
print("\nNext step:")
print("  Open debug_symbols/unlabeled/ in File Explorer")
print("  Move each image into the correct subfolder in debug_symbols/labeled/")
print("  e.g. if test1_sym0.png is the digit 7, move it to debug_symbols/labeled/7/")
print("\nLabeled folder reference:")
print("  digits  → 0 1 2 3 4 5 6 7 8 9")
print("  plus    → plus/")
print("  minus   → minus/")
print("  multiply→ mul/")
print("  divide  → div/")