import os
import cv2
import numpy as np

def load_operator_data(data_path="data"):
    images = []
    labels = []

    label_map = {
        "plus": 10,
        "minus": 11,
        "multiply": 12,
        "divide": 13
    }

    for label_name, label in label_map.items():
        folder = os.path.join(data_path, label_name)

        for file in os.listdir(folder):

            # Skip non-image files
            if not file.lower().endswith((".png", ".jpg", ".jpeg")):
                continue

            img_path = os.path.join(folder, file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            
            if img is None:
                print(f"Skipping invalid image: {img_path}")
                continue

            img = cv2.resize(img, (28, 28))
            img = img / 255.0

            images.append(img)
            labels.append(label)

    return np.array(images), np.array(labels)