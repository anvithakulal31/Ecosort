
import tensorflow as tf
import json
import numpy as np
from pathlib import Path
from tensorflow.keras import layers, models

# Dataset settings
DATASET_PATH = Path("dataset")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
FINE_TUNE_EPOCHS = 5

print("Loading EcoSort dataset...")

# Expected waste categories
expected_classes = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

# Check dataset folders and images
if not DATASET_PATH.exists():
    raise FileNotFoundError("The dataset folder was not found!")

for category in expected_classes:
    folder = DATASET_PATH / category

    if not folder.exists():
        raise FileNotFoundError(
            f"Missing folder: {folder}"
        )

    image_count = sum(
        1 for p in folder.rglob("*")
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
    )

    print(f"{category}: {image_count} images")

    if image_count == 0:
        raise ValueError(
            f"The {category} folder is empty. Add images first."
        )

# Load training data
train_data = tf.keras.utils.image_dataset_from_directory(
    str(DATASET_PATH),
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

# Load validation data
val_data = tf.keras.utils.image_dataset_from_directory(
    str(DATASET_PATH),
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_data.class_names

print("\nDetected categories:", class_names)

if set(class_names) != set(expected_classes):
    raise ValueError(
        "Dataset categories do not match the six expected categories."
    )

# Save the exact class order used during training
with open("class_names.json", "w") as file:
    json.dump(class_names, file)

# Calculate class weights for imbalanced datasets
labels = np.concatenate(
    [y.numpy() for _, y in train_data],
    axis=0
)

counts = np.bincount(labels, minlength=len(class_names))

if np.any(counts == 0):
    raise ValueError("At least one category has no training images.")

total = len(labels)

class_weights = {
    i: total / (len(class_names) * counts[i])
    for i in range(len(class_names))
}

print("\nImages per class:", counts)
print("Class weights:", class_weights)

# Improve data loading
AUTOTUNE = tf.data.AUTOTUNE

train_data = train_data.prefetch(AUTOTUNE)
val_data = val_data.prefetch(AUTOTUNE)

# Data augmentation
augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1)
])

# Load pretrained MobileNetV2
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Initially freeze pretrained layers
base_model.trainable = False

# Build EcoSort model
inputs = layers.Input(shape=(224, 224, 3))

x = augmentation(inputs)

# MobileNetV2 input normalization
x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = models.Model(inputs, outputs)

# Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nTraining EcoSort model...")

# First training stage
model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    class_weight=class_weights
)

# Fine-tune some pretrained layers
print("\nFine-tuning MobileNetV2...")

base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep batch normalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_data,
    validation_data=val_data,
    epochs=FINE_TUNE_EPOCHS,
    class_weight=class_weights
)

# Save model
model.save("waste_classifier.keras")

print("\nEcoSort AI training completed!")
print("Categories:", class_names)
print("Model saved successfully!")
