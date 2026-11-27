
import tensorflow as tf
import numpy as np
import json
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent

model = tf.keras.models.load_model(
    BASE_DIR / "waste_classifier.keras"
)

with open(BASE_DIR / "class_names.json", "r") as f:
    class_names = json.load(f)

upload_folder = BASE_DIR / "static" / "uploads"

images = [
    p for p in upload_folder.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
]

if not images:
    print("No uploaded images found!")
    raise SystemExit

# Get the latest uploaded image
image_path = max(images, key=lambda p: p.stat().st_mtime)

print("Testing image:", image_path.name)

image = Image.open(image_path).convert("RGB")
image = image.resize((224, 224))

img_array = np.array(image).astype("float32")
img_array = np.expand_dims(img_array, axis=0)

predictions = model.predict(img_array, verbose=0)[0]

print("\nAI Prediction Results:")

for index in np.argsort(predictions)[::-1]:
    print(
        f"{class_names[index]}: "
        f"{predictions[index] * 100:.2f}%"
    )
