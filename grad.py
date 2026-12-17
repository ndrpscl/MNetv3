import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input

CLASS_NAMES = ["Butterhead", "Crisphead", "Looseleaf", "Oak", "Others", "RedLeaf", "Romaine"]

model = tf.keras.models.load_model(
    "best_model.keras",
    custom_objects={"preprocess_input": preprocess_input}
)

# Rebuild a functional graph explicitly, calling each existing (trained) layer
# on a fresh symbolic input. This works around a Keras 3 limitation where
# Sequential models don't expose .output for gradient tracing directly.
inputs = tf.keras.Input(shape=(320, 320, 3))
x = model.get_layer("lambda")(inputs)
conv_output = model.get_layer("MobileNetV3Small")(x)
x = model.get_layer("global_average_pooling2d")(conv_output)
x = model.get_layer("dropout")(x, training=False)
outputs = model.get_layer("dense")(x)

grad_model = tf.keras.Model(inputs=inputs, outputs=[conv_output, outputs])


def get_gradcam_heatmap(img_array, grad_model):
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy(), int(pred_index), predictions[0][pred_index].numpy()


def show_gradcam(image_path, grad_model, output_path="gradcam_output.jpg"):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (320, 320))
    img_array = np.expand_dims(img_resized, axis=0).astype(np.float32)

    heatmap, pred_idx, confidence = get_gradcam_heatmap(img_array, grad_model)

    heatmap_resized = cv2.resize(heatmap, (320, 320))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    superimposed = cv2.addWeighted(img_resized, 0.6, heatmap_color, 0.4, 0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img_resized)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(heatmap_color)
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis("off")

    axes[2].imshow(superimposed)
    axes[2].set_title(f"Overlay: {CLASS_NAMES[pred_idx]} ({confidence*100:.1f}%)")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved {output_path}")


show_gradcam("pr/train/Butterhead/1.jpg", grad_model, "gradcam_butterhead.jpg")