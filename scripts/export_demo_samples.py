import os

from keras.datasets import cifar10
from PIL import Image

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

# Indices matching adversarial_examples.png + diverse classes
SAMPLE_INDICES = [0, 1, 2, 4, 7]  # cat, ship, ship, frog, horse (adjust after preview)

os.makedirs("examples/gallery", exist_ok=True)
_, (x_test, y_test) = cifar10.load_data()

for idx in SAMPLE_INDICES:
    label = CIFAR10_CLASSES[int(y_test[idx, 0])]
    out_path = f"examples/gallery/cifar_{idx}_{label}.png"
    Image.fromarray(x_test[idx]).save(out_path)
    print(f"Saved {out_path}")