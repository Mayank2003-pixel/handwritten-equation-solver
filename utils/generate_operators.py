import cv2
import numpy as np
import os
import random

# Create folders
classes = {
    "plus": "+",
    "minus": "-",
    "multiply": "*",
    "divide": "/"
}

os.makedirs("data", exist_ok=True)

for cls in classes:
    os.makedirs(f"data/{cls}", exist_ok=True)

# Generate images
for cls, symbol in classes.items():
    for i in range(200):  # generate 200 images per class

        img = np.ones((28, 28), dtype=np.uint8) * 255

        # Random position
        x = random.randint(5, 10)
        y = random.randint(18, 23)

        # Random thickness
        thickness = random.randint(1, 3)

        # Random font scale
        scale = random.uniform(0.5, 1.2)

        cv2.putText(img, symbol, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (0,), thickness)
        
                # random rotation
        angle = random.randint(-20, 20)
        M = cv2.getRotationMatrix2D((14,14), angle, 1)
        img = cv2.warpAffine(img, M, (28,28))

        # Add random noise
        noise = np.random.randint(0, 50, (28, 28), dtype=np.uint8)
        img = cv2.subtract(img, noise)

        cv2.imwrite(f"data/{cls}/{cls}_{i}.png", img)

print("Operator dataset generated!")