"""Evaluate the comparison models (.keras and .tflite) on pr/test.

    python evaluate_compare.py

Writes to results/, per model:
    {name}_report.txt / {name}_test.json   accuracy, per-class metrics, TFLite agreement
    {name}_confusion.csv / .png            rows = true class, columns = predicted
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing import image_dataset_from_directory

MODELS = ["mobilenetv3small", "mobilenetv2", "efficientnetb0"]
TRAIN_DIR = "pr/train"
TEST_DIR = "pr/test"


def class_folders(path):
    return sorted(d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)))


def load_test_set():
    if not os.path.isdir(TEST_DIR):
        raise SystemExit(f"{TEST_DIR} not found: it needs one subfolder per class in {TRAIN_DIR}.")
    classes = class_folders(TRAIN_DIR)
    if class_folders(TEST_DIR) != classes:
        raise SystemExit(f"{TEST_DIR} classes {class_folders(TEST_DIR)} != {TRAIN_DIR} classes {classes}")
    # class_names pins the label order to the training order
    ds = image_dataset_from_directory(
        TEST_DIR, labels="inferred", label_mode="int", class_names=classes,
        image_size=(320, 320), batch_size=32, shuffle=False,
    )
    return ds.prefetch(tf.data.AUTOTUNE), classes


def predict_tflite(path, test_ds):
    interpreter = tf.lite.Interpreter(model_path=path)
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]
    probs = []
    for images, _ in test_ds:
        for image in images.numpy():
            interpreter.set_tensor(input_index, image[np.newaxis])
            interpreter.invoke()
            probs.append(interpreter.get_tensor(output_index)[0])
    return np.array(probs)


def save_confusion(matrix, classes, name, accuracy):
    with open(f"results/{name}_confusion.csv", "w") as f:
        f.write(",".join(["true\\predicted", *classes]) + "\n")
        for label, row in zip(classes, matrix):
            f.write(",".join([label, *map(str, row)]) + "\n")

    # Color by share of the true class, so unequal class sizes stay comparable
    share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#84b9f3", "#2370cd", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    image = ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
    for i, j in np.ndindex(*matrix.shape):
        ax.text(j, i, matrix[i, j], ha="center", va="center",
                color="white" if share[i, j] > 0.5 else "#222222")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xticks(np.arange(-0.5, len(classes)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(classes)), minor=True)
    ax.grid(which="minor", color="#e3e3e3", linewidth=1)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set(xlabel="Predicted class", ylabel="True class",
           title=f"{name}: test accuracy {accuracy:.1%} (n={matrix.sum()})")
    fig.colorbar(image, ax=ax, label="Share of true class", fraction=0.046, pad=0.04)
    fig.savefig(f"results/{name}_confusion.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def evaluate(name, test_ds, classes):
    y_true = np.concatenate([labels.numpy() for _, labels in test_ds])
    model = tf.keras.models.load_model(f"models/{name}.keras")
    keras_probs = model.predict(test_ds, verbose=0)
    tflite_probs = predict_tflite(f"models/{name}.tflite", test_ds)
    y_pred = keras_probs.argmax(axis=1)
    y_tflite = tflite_probs.argmax(axis=1)

    label_args = dict(labels=range(len(classes)), target_names=classes, zero_division=0)
    report = classification_report(y_true, y_pred, digits=4, **label_args)
    accuracy = float((y_true == y_pred).mean())
    mismatches = int((y_pred != y_tflite).sum())
    results = {
        "model": name,
        "num_images": len(y_true),
        "accuracy": accuracy,
        "tflite_accuracy": float((y_true == y_tflite).mean()),
        "tflite_matches_keras": mismatches == 0,
        "tflite_mismatched_predictions": mismatches,
        "tflite_max_probability_difference": float(np.abs(keras_probs - tflite_probs).max()),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, **label_args),
    }
    with open(f"results/{name}_test.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(f"results/{name}_report.txt", "w") as f:
        f.write(f"{name}\naccuracy: {accuracy:.4f}\n\n{report}")
    save_confusion(confusion_matrix(y_true, y_pred, labels=range(len(classes))),
                   classes, name, accuracy)

    print(f"\n=== {name} ===\nAccuracy: {accuracy:.4f}\n{report}")
    print(f"TFLite: {'all predictions match' if not mismatches else f'{mismatches} MISMATCHED'} "
          f"({len(y_true) - mismatches}/{len(y_true)}), accuracy {results['tflite_accuracy']:.4f}, "
          f"max probability difference {results['tflite_max_probability_difference']:.2e}")


def main():
    missing = [p for n in MODELS for p in (f"models/{n}.keras", f"models/{n}.tflite")
               if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)}: run train_compare.py for these first.")
    test_ds, classes = load_test_set()
    os.makedirs("results", exist_ok=True)
    for name in MODELS:
        evaluate(name, test_ds, classes)


if __name__ == "__main__":
    main()
