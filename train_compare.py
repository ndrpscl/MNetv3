"""Train one backbone for the MobileNetV3Small / MobileNetV2 / EfficientNetB0 comparison.

Same recipe as train_7class.py for every backbone; only the base model and its
in-model preprocessing differ.

    python train_compare.py --model mobilenetv2 [--smoke]

--smoke trains 1 epoch per stage and writes to {name}_smoke.* so that a pipeline
check can never be mistaken for, or overwrite, a real result.
"""
import argparse
import json
import os
import time

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0, MobileNetV2, MobileNetV3Small
from tensorflow.keras.preprocessing import image_dataset_from_directory

SEED = 42
IMAGE_SIZE = (320, 320)
INPUT_SHAPE = IMAGE_SIZE + (3,)
BATCH_SIZE = 32
NUM_CLASSES = 7
STAGE1_EPOCHS = 10
TOTAL_EPOCHS = 50
UNFREEZE_LAYERS = 15

# name -> (backbone, factory for preprocessing layers). All models take raw 0-255 input.
BACKBONES = {
    "mobilenetv3small": (MobileNetV3Small, lambda: []),  # rescaling built in
    "mobilenetv2": (MobileNetV2, lambda: [layers.Rescaling(1 / 127.5, offset=-1.0)]),
    "efficientnetb0": (EfficientNetB0, lambda: []),      # rescaling built in
}


def load_datasets():
    train_ds = image_dataset_from_directory(
        "pr/train", labels="inferred", label_mode="int",
        image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, shuffle=True,
    )
    val_ds = image_dataset_from_directory(
        "pr/val", labels="inferred", label_mode="int",
        image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, shuffle=False,
    )
    if train_ds.class_names != val_ds.class_names or len(train_ds.class_names) != NUM_CLASSES:
        raise SystemExit(f"Unexpected classes: {train_ds.class_names} vs {val_ds.class_names}")
    print(f"Classes: {train_ds.class_names}")
    return train_ds.prefetch(tf.data.AUTOTUNE), val_ds.prefetch(tf.data.AUTOTUNE)


def build_model(name):
    backbone, preprocessing = BACKBONES[name]
    base_model = backbone(input_shape=INPUT_SHAPE, include_top=False, weights="imagenet")
    base_model.trainable = False
    model = models.Sequential([
        layers.Input(shape=INPUT_SHAPE),
        *preprocessing(),
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])
    return model, base_model


def unfreeze_top(base_model):
    """Unfreeze the last UNFREEZE_LAYERS layers, except BatchNormalization."""
    base_model.trainable = True
    fine_tune_at = len(base_model.layers) - UNFREEZE_LAYERS
    for i, layer in enumerate(base_model.layers):
        if i < fine_tune_at or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def compile_model(model, learning_rate):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    trainable = sum(int(tf.size(w)) for w in model.trainable_weights)
    print(f"Trainable params: {trainable:,} of {model.count_params():,}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=BACKBONES)
    parser.add_argument("--smoke", action="store_true", help="1 epoch per stage")
    args = parser.parse_args()

    name = f"{args.model}_smoke" if args.smoke else args.model
    stage1_epochs = 1 if args.smoke else STAGE1_EPOCHS
    total_epochs = 2 if args.smoke else TOTAL_EPOCHS
    keras_path = f"models/{name}.keras"
    tflite_path = f"models/{name}.tflite"
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Datasets are created before the model so that the shuffle order is the same
    # for all backbones, however many random numbers their initializers consume.
    tf.keras.utils.set_random_seed(SEED)
    train_ds, val_ds = load_datasets()
    model, base_model = build_model(args.model)

    # Stage 1: train the head on a frozen base
    print("\n=== Stage 1: frozen base ===")
    compile_model(model, 5e-4)
    start = time.perf_counter()
    stage1 = model.fit(train_ds, validation_data=val_ds, epochs=stage1_epochs)
    train_seconds = time.perf_counter() - start

    # Stage 2: fine-tune the top of the base
    print(f"\n=== Stage 2: last {UNFREEZE_LAYERS} of {len(base_model.layers)} base layers ===")
    unfreeze_top(base_model)
    compile_model(model, 1e-5)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7),
        tf.keras.callbacks.ModelCheckpoint(
            keras_path, monitor="val_accuracy", save_best_only=True),
    ]
    start = time.perf_counter()
    stage2 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=total_epochs, initial_epoch=stage1_epochs, callbacks=callbacks,
    )
    train_seconds += time.perf_counter() - start

    # Export from the saved checkpoint, so .keras and .tflite hold the same weights
    best_model = tf.keras.models.load_model(keras_path)
    tflite_model = tf.lite.TFLiteConverter.from_keras_model(best_model).convert()
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)

    # As in train_7class.py, only stage 2 is checkpointed, so the reported best
    # val_accuracy is the stage 2 best: the accuracy of the model that was saved.
    results = {
        "model": name,
        "total_params": best_model.count_params(),
        "tflite_size_mb": round(len(tflite_model) / 1e6, 3),
        "best_val_accuracy": max(stage2.history["val_accuracy"]),
        "epochs_run": len(stage1.epoch) + len(stage2.epoch),
        "training_time_seconds": round(train_seconds, 1),
    }
    results_path = f"results/{name}_train.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nBest stage 1 val_accuracy: {max(stage1.history['val_accuracy']):.4f}")
    print(json.dumps(results, indent=2))
    print(f"Saved {keras_path}, {tflite_path}, {results_path}")


if __name__ == "__main__":
    main()
