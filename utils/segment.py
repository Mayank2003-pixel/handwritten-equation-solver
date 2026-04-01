import cv2
import numpy as np


def segment_symbols(thresh_img):
    contours, _ = cv2.findContours(
        thresh_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)

        
        is_normal_symbol = w > 20 and h > 20 and (w * h) > 800
        is_minus_candidate = w > 25 and h < 25 and (w / max(h, 1)) > 2.5 and (w * h) > 200

        if is_normal_symbol or is_minus_candidate:
            boxes.append((x, y, w, h))

    boxes = sorted(boxes, key=lambda b: b[0])
    boxes = split_wide_boxes(thresh_img, boxes)
    boxes = sorted(boxes, key=lambda b: b[0])

    # Aspect ratio filter — reject noise but explicitly keep minus-shaped boxes
    filtered = []
    for (x, y, w, h) in boxes:
        aspect = w / max(h, 1)
        area   = w * h

        # Always keep large boxes — definitely real symbols
        if area > 3000:
            filtered.append((x, y, w, h))
            continue

        # Keep minus-shaped boxes: wide, short, high aspect ratio
        if aspect > 2.5 and w > 25 and area > 200:
            filtered.append((x, y, w, h))
            continue

        # Keep normal symbol-shaped boxes
        if 0.15 < aspect < 6.0 and area > 800:
            filtered.append((x, y, w, h))

    boxes = filtered

    symbols = []
    for (x, y, w, h) in boxes:
        symbol = thresh_img[y:y+h, x:x+w]
        symbol = cv2.copyMakeBorder(
            symbol, 10, 10, 10, 10,
            cv2.BORDER_CONSTANT, value=0
        )
        resized = resize_preserve_aspect(symbol, size=28)
        symbols.append((x, resized))

    symbols = symbols[:20]
    symbols = sorted(symbols, key=lambda s: s[0])
    return [s[1] for s in symbols]


def split_wide_boxes(thresh_img, boxes):
    """Split bounding boxes that likely contain two merged symbols."""
    result = []
    for (x, y, w, h) in boxes:
        # Don't try to split minus-shaped boxes — they're supposed to be wide
        aspect = w / max(h, 1)
        if aspect > 2.5 and h < 25:
            result.append((x, y, w, h))
            continue

        if w > h * 1.3 and w > 60:
            roi      = thresh_img[y:y+h, x:x+w]
            col_sums = np.sum(roi, axis=0)
            mid_start = w // 4
            mid_end   = 3 * w // 4
            mid_sums  = col_sums[mid_start:mid_end]
            split_col = int(np.argmin(mid_sums)) + mid_start
            left_avg  = np.mean(col_sums[:split_col]) if split_col > 0 else 0
            gap_val   = col_sums[split_col]
            if left_avg > 0 and gap_val < left_avg * 0.5:
                margin    = 4
                left_box  = (x,                      y, split_col + margin,     h)
                right_box = (x + split_col - margin, y, w - split_col + margin, h)
                result.append(left_box)
                result.append(right_box)
                print(f"  [segment] split wide box x={x} w={w} -> col {split_col}")
                continue

        result.append((x, y, w, h))
    return result


def resize_preserve_aspect(img, size=28):
    """Resize to size×size preserving aspect ratio via padding."""
    h, w = img.shape
    scale     = (size - 4) / max(h, w)
    new_w     = max(1, int(w * scale))
    new_h     = max(1, int(h * scale))
    resized   = cv2.resize(img, (new_w, new_h))
    pad_top   = (size - new_h) // 2
    pad_bot   = size - new_h - pad_top
    pad_left  = (size - new_w) // 2
    pad_right = size - new_w - pad_left
    return cv2.copyMakeBorder(
        resized, pad_top, pad_bot, pad_left, pad_right,
        cv2.BORDER_CONSTANT, value=0
    )