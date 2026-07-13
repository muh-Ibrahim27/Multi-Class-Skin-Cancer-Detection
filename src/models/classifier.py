"""
Functional Requirement #4 — classification backbones.

Transfer learning, two-stage schedule:
  Stage 1: freeze backbone, train the head only (fast, stabilises the head).
  Stage 2: unfreeze the top N blocks, fine-tune with a tiny LR.

`preprocess_input` is baked INTO the model as a layer. This matters: it means
the deployed Streamlit app just feeds raw 0-255 RGB and cannot get the
normalisation wrong. A huge fraction of "works in Colab, fails in the GUI"
bugs are exactly this mismatch.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models

BACKBONES = {
    "efficientnet": (
        tf.keras.applications.EfficientNetB0,
        tf.keras.applications.efficientnet.preprocess_input,
        "top_conv",
    ),
    "resnet": (
        tf.keras.applications.ResNet50,
        tf.keras.applications.resnet.preprocess_input,
        "conv5_block1_out",
    ),
    "mobilenet": (
        tf.keras.applications.MobileNetV2,
        tf.keras.applications.mobilenet_v2.preprocess_input,
        "block_13_expand",
    ),
}


def augmentation_block() -> tf.keras.Sequential:
    """Dermatoscopic images have no canonical orientation -> flip/rotate freely."""
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.2),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.15),
            layers.RandomTranslation(0.1, 0.1),
        ],
        name="augmentation",
    )


def build_model(
    backbone: str = "efficientnet",
    num_classes: int = 4,
    img_size: int = 224,
    dropout: float = 0.3,
) -> tf.keras.Model:
    if backbone not in BACKBONES:
        raise ValueError(f"backbone must be one of {list(BACKBONES)}")

    net_fn, preprocess_fn, _ = BACKBONES[backbone]

    base = net_fn(include_top=False, weights="imagenet",
                  input_shape=(img_size, img_size, 3))
    base.trainable = False

    inputs = layers.Input(shape=(img_size, img_size, 3), name="image")
    x = augmentation_block()(inputs)
    x = layers.Lambda(preprocess_fn, name="preprocess")(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs, outputs, name=f"{backbone}_skin_classifier")
    model.base_model = base            # handy handle for unfreezing later
    return model


def unfreeze_top(model: tf.keras.Model, backbone: str, from_layer: str | None = None) -> None:
    """Stage 2: make the deep blocks trainable, keep BatchNorm frozen.

    Leaving BatchNorm in inference mode during fine-tuning is important —
    unfreezing it with a small batch size destroys the pretrained statistics.
    """
    _, _, default_layer = BACKBONES[backbone]
    from_layer = from_layer or default_layer

    base = model.base_model
    base.trainable = True

    names = [l.name for l in base.layers]
    if from_layer not in names:
        raise ValueError(f"{from_layer!r} not in backbone; got e.g. {names[-5:]}")
    cut = names.index(from_layer)

    for i, layer in enumerate(base.layers):
        if i < cut or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    trainable = sum(1 for l in base.layers if l.trainable)
    print(f"Unfroze {trainable}/{len(base.layers)} backbone layers from '{from_layer}'")


def last_conv_layer_name(backbone: str) -> str:
    """Target layer for Grad-CAM."""
    return {
        "efficientnet": "top_conv",
        "resnet": "conv5_block3_out",
        "mobilenet": "out_relu",
    }[backbone]
