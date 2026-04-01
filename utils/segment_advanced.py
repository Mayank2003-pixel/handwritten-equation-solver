import cv2
import numpy as np


def segment_symbols_advanced(thresh_img):
    # NOTE: No dilation here. The original version dilated before finding contours,
    # which made already-touching symbols (e.g. '7' and '+') merge into one large
    # blob, causing misdetection. Dilation is only useful for broken/faint strokes —
    # for clean high-contrast images it actively hurts segmentation.

    contours, _ = cv2.findContours(
        thresh_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > 20 and h > 20:
            boxes.append((x, y, w, h))

    boxes = sorted(boxes, key=lambda b: b[0])

    # Split wide boxes — catches two symbols merged into one bounding box
    boxes = split_wide_boxes(thresh_img, boxes)
    boxes = sorted(boxes, key=lambda b: b[0])

    symbols = []
    for (x, y, w, h) in boxes:
        symbol = thresh_img[y:y+h, x:x+w]

        symbol = cv2.copyMakeBorder(
            symbol, 10, 10, 10, 10,
            cv2.BORDER_CONSTANT, value=0
        )

        resized = resize_preserve_aspect(symbol, size=28)
        symbols.append((x, resized))

    # Keep at most 10, sorted left to right
    symbols = symbols[:20]
    symbols = sorted(symbols, key=lambda s: s[0])

    return [s[1] for s in symbols]


def split_wide_boxes(thresh_img, boxes):
    """
    Detect merged bounding boxes (two symbols touching) and split them.
    A box wider than 1.3x its height is suspicious of containing two symbols.
    We find the vertical column with fewest white pixels and cut there.
    """
    result = []
    for (x, y, w, h) in boxes:
        if w > h * 1.3 and w > 60:
            roi = thresh_img[y:y+h, x:x+w]
            col_sums = np.sum(roi, axis=0)

            mid_start = w // 4
            mid_end   = 3 * w // 4
            mid_sums  = col_sums[mid_start:mid_end]

            split_col = int(np.argmin(mid_sums)) + mid_start

            left_avg = np.mean(col_sums[:split_col]) if split_col > 0 else 0
            gap_val  = col_sums[split_col]

            if left_avg > 0 and gap_val < left_avg * 0.5:
                margin    = 4
                left_box  = (x,                       y, split_col + margin,         h)
                right_box = (x + split_col - margin,  y, w - split_col + margin,     h)
                result.append(left_box)
                result.append(right_box)
                print(f"  [segment_adv] split wide box at x={x} w={w} h={h} -> col {split_col}")
                continue

        result.append((x, y, w, h))
    return result


def resize_preserve_aspect(img, size=28):
    """Resize image to (size x size) while preserving aspect ratio via padding."""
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