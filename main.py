from utils.preprocess import preprocess_image
from utils.segment import segment_symbols
from utils.segment_advanced import segment_symbols_advanced
from utils.predict import predict_symbol
from sympy import sympify
import re
import os
import cv2

# Input image
image_path = r"C:\Users\Mayank\handwritten-equation-solver\test38.png"
# Step 1: Preprocess
thresh = preprocess_image(image_path)

import cv2 as _cv
_contours, _ = _cv.findContours(thresh, _cv.RETR_EXTERNAL, _cv.CHAIN_APPROX_SIMPLE)
print("Raw contours found:")
for _cnt in _contours:
    _x, _y, _w, _h = _cv.boundingRect(_cnt)
    print(f"  x={_x} y={_y} w={_w} h={_h} ratio={_w/_h:.2f}")

# Step 2: Try both segmentations, pick the one with more symbols detected
symbols_basic    = segment_symbols(thresh)
symbols_advanced = segment_symbols_advanced(thresh)

if len(symbols_advanced) > len(symbols_basic):
    print("Using advanced segmentation")
    symbols = symbols_advanced
else:
    print("Using basic segmentation")
    symbols = symbols_basic

# DEBUG: save annotated segmentation image so we can inspect what was detected
# Files are saved to: <project folder>\debug_symbols\
os.makedirs("debug_symbols", exist_ok=True)

debug_img = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
for i, cnt in enumerate(contours):
    x, y, w, h = cv2.boundingRect(cnt)
    if w > 30 and h > 30:
        cv2.rectangle(debug_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(debug_img, str(i), (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

cv2.imwrite("debug_symbols/segmentation.png", debug_img)
print("  [debug] saved debug_symbols/segmentation.png")

# Save each cropped 28x28 symbol patch
for i, sym in enumerate(symbols):
    cv2.imwrite(f"debug_symbols/sym_{i}.png", sym)
print(f"  [debug] saved {len(symbols)} symbol patches to debug_symbols/")

# Step 3: Predict each symbol
tokens = []
for i, sym in enumerate(symbols):
    pred = predict_symbol(sym)
    print(f"Detected [{i}]: {pred!r}")
    tokens.append(pred)

# Step 4: Remove empty tokens (dropped low-confidence predictions)
tokens = [t for t in tokens if t != '']
print("Tokens after filtering:", tokens)

# Step 5: Join tokens into expression
expression = "".join(tokens)
print("Raw Expression:", expression)

# Step 6: Clean up the expression
def smart_fix_expression(expr):
    cleaned = re.sub(r'[^0-9+\-*/]', '', expr)
    if cleaned != expr:
        dropped = [c for c in expr if c not in cleaned]
        print(f"  [fix] dropped characters: {dropped}")

    expr = cleaned

    # Remove consecutive duplicate operators (e.g. '++' -> '+')
    expr = re.sub(r'([+\-*/])\1+', r'\1', expr)

    # Remove leading operators (except minus for negative numbers)
    expr = re.sub(r'^[+*/]+', '', expr)

    # Remove trailing operators
    expr = re.sub(r'[+\-*/]+$', '', expr)

    return expr

expression = smart_fix_expression(expression)
print("Final Expression:", expression)

# Step 7: Evaluate safely
try:
    result = sympify(expression)
    print("Result:", result)
except Exception as e:
    print("Error evaluating expression:", e)