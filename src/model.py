from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json


def _require_tensorflow():
    try:
        import tensorflow as tf  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "TensorFlow is not installed. Install dependencies with "
            "`pip install -r requirements.txt` inside your virtual environment."
        ) from exc
    return tf


@dataclass
class LoadedModel:
    model: object
    source: str


def _resnet_layer(
    inputs,
    num_filters=16,
    kernel_size=3,
    strides=1,
    activation="relu",
    batch_normalization=True,
    conv_first=True,
):
    tf = _require_tensorflow()

    conv = tf.keras.layers.Conv2D(
        num_filters,
        kernel_size=kernel_size,
        strides=strides,
        padding="same",
        kernel_initializer="he_normal",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
    )

    x = inputs
    if conv_first:
        x = conv(x)
        if batch_normalization:
            x = tf.keras.layers.BatchNormalization()(x)
        if activation is not None:
            x = tf.keras.layers.Activation(activation)(x)
    else:
        if batch_normalization:
            x = tf.keras.layers.BatchNormalization()(x)
        if activation is not None:
            x = tf.keras.layers.Activation(activation)(x)
        x = conv(x)
    return x


def build_cifar_resnet_v1(input_shape: tuple[int, int, int], depth: int, num_classes: int):
    tf = _require_tensorflow()

    if (depth - 2) % 6 != 0:
        raise ValueError("For ResNet v1 on CIFAR, depth should satisfy (depth - 2) % 6 == 0.")

    num_filters = 16
    num_res_blocks = (depth - 2) // 6

    inputs = tf.keras.layers.Input(shape=input_shape)
    x = _resnet_layer(inputs=inputs)

    for stack in range(3):
        for res_block in range(num_res_blocks):
            strides = 1
            if stack > 0 and res_block == 0:
                strides = 2

            y = _resnet_layer(inputs=x, num_filters=num_filters, strides=strides)
            y = _resnet_layer(inputs=y, num_filters=num_filters, activation=None)

            if stack > 0 and res_block == 0:
                x = _resnet_layer(
                    inputs=x,
                    num_filters=num_filters,
                    kernel_size=1,
                    strides=strides,
                    activation=None,
                    batch_normalization=False,
                )

            x = tf.keras.layers.Add()([x, y])
            x = tf.keras.layers.Activation("relu")(x)
        num_filters *= 2

    x = tf.keras.layers.AveragePooling2D(pool_size=8)(x)
    x = tf.keras.layers.Flatten()(x)
    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        kernel_initializer="he_normal",
    )(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name=f"cifar_resnet_v1_{depth}")


def _build_saved_residual_cnn(input_shape: tuple[int, int, int], num_classes: int):
    tf = _require_tensorflow()

    inputs = tf.keras.layers.Input(shape=input_shape, name="input_layer")

    x = tf.keras.layers.Conv2D(
        64,
        kernel_size=3,
        strides=1,
        padding="same",
        use_bias=False,
        name="conv2d",
    )(inputs)
    x = tf.keras.layers.BatchNormalization(name="batch_normalization")(x)
    x = tf.keras.layers.Activation("relu", name="activation")(x)

    x1 = tf.keras.layers.Conv2D(
        64, 3, padding="same", use_bias=False, name="conv2d_1"
    )(x)
    x1 = tf.keras.layers.BatchNormalization(name="batch_normalization_1")(x1)
    x1 = tf.keras.layers.Activation("relu", name="activation_1")(x1)
    x1 = tf.keras.layers.Conv2D(
        64, 3, padding="same", use_bias=False, name="conv2d_2"
    )(x1)
    x1 = tf.keras.layers.BatchNormalization(name="batch_normalization_2")(x1)
    x = tf.keras.layers.Add(name="add")([x, x1])
    x = tf.keras.layers.Activation("relu", name="activation_2")(x)
    x = tf.keras.layers.Dropout(0.1, name="dropout")(x)

    x1 = tf.keras.layers.Conv2D(
        64, 3, padding="same", use_bias=False, name="conv2d_3"
    )(x)
    x1 = tf.keras.layers.BatchNormalization(name="batch_normalization_3")(x1)
    x1 = tf.keras.layers.Activation("relu", name="activation_3")(x1)
    x1 = tf.keras.layers.Conv2D(
        64, 3, padding="same", use_bias=False, name="conv2d_4"
    )(x1)
    x1 = tf.keras.layers.BatchNormalization(name="batch_normalization_4")(x1)
    x = tf.keras.layers.Add(name="add_1")([x, x1])
    x = tf.keras.layers.Activation("relu", name="activation_4")(x)
    x = tf.keras.layers.Dropout(0.1, name="dropout_1")(x)

    x1 = tf.keras.layers.Conv2D(
        128, 3, strides=2, padding="same", use_bias=False, name="conv2d_5"
    )(x)
    x1 = tf.keras.layers.BatchNormalization(name="batch_normalization_5")(x1)
    x1 = tf.keras.layers.Activation("relu", name="activation_5")(x1)
    x1 = tf.keras.layers.Conv2D(
        128, 3, padding="same", use_bias=False, name="conv2d_6"
    )(x1)
    x1 = tf.keras.layers.BatchNormalization(name="batch_normalization_6")(x1)
    shortcut = tf.keras.layers.Conv2D(
        128, 1, strides=2, padding="same", use_bias=False, name="conv2d_7"
    )(x)
    shortcut = tf.keras.layers.BatchNormalization(name="batch_normalization_7")(shortcut)
    x = tf.keras.layers.Add(name="add_2")([shortcut, x1])
    x = tf.keras.layers.Activation("relu", name="activation_6")(x)
    x = tf.keras.layers.Dropout(0.15, name="dropout_2")(x)

    x1 = tf.keras.layers.Conv2D(
        128, 3, padding="same", use_bias=False, name="conv2d_8"
    )(x)
    x1 = tf.keras.layers.BatchNormalization(name="batch_normalization_8")(x1)
    x1 = tf.keras.layers.Activation("relu", name="activation_7")(x1)
    x1 = tf.keras.layers.Conv2D(
        128, 3, padding="same", use_bias=False, name="conv2d_9"
    )(x1)
    x1 = tf.keras.layers.BatchNormalization(name="batch_normalization_9")(x1)
    x = tf.keras.layers.Add(name="add_3")([x, x1])
    x = tf.keras.layers.Activation("relu", name="activation_8")(x)
    x = tf.keras.layers.Dropout(0.15, name="dropout_3")(x)

    x1 = tf.keras.layers.Conv2D(
        256, 3, strides=2, padding="same", use_bias=False, name="conv2d_10"
    )(x)
    x1 = tf.keras.layers.BatchNormalization(name="batch_normalization_10")(x1)
    x1 = tf.keras.layers.Activation("relu", name="activation_9")(x1)
    x1 = tf.keras.layers.Conv2D(
        256, 3, padding="same", use_bias=False, name="conv2d_11"
    )(x1)
    x1 = tf.keras.layers.BatchNormalization(name="batch_normalization_11")(x1)
    shortcut = tf.keras.layers.Conv2D(
        256, 1, strides=2, padding="same", use_bias=False, name="conv2d_12"
    )(x)
    shortcut = tf.keras.layers.BatchNormalization(name="batch_normalization_12")(shortcut)
    x = tf.keras.layers.Add(name="add_4")([shortcut, x1])
    x = tf.keras.layers.Activation("relu", name="activation_10")(x)
    x = tf.keras.layers.Dropout(0.2, name="dropout_4")(x)

    x1 = tf.keras.layers.Conv2D(
        256, 3, padding="same", use_bias=False, name="conv2d_13"
    )(x)
    x1 = tf.keras.layers.BatchNormalization(name="batch_normalization_13")(x1)
    x1 = tf.keras.layers.Activation("relu", name="activation_11")(x1)
    x1 = tf.keras.layers.Conv2D(
        256, 3, padding="same", use_bias=False, name="conv2d_14"
    )(x1)
    x1 = tf.keras.layers.BatchNormalization(name="batch_normalization_14")(x1)
    x = tf.keras.layers.Add(name="add_5")([x, x1])
    x = tf.keras.layers.Activation("relu", name="activation_12")(x)
    x = tf.keras.layers.Dropout(0.2, name="dropout_5")(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling2d")(x)
    x = tf.keras.layers.Dense(256, use_bias=False, name="dense")(x)
    x = tf.keras.layers.BatchNormalization(name="batch_normalization_15")(x)
    x = tf.keras.layers.Activation("relu", name="activation_13")(x)
    x = tf.keras.layers.Dropout(0.3, name="dropout_6")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="dense_1")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="saved_residual_cnn_inference")


def _read_h5_model_config(weights_path: Path) -> dict | None:
    try:
        import h5py  # type: ignore
    except ModuleNotFoundError:
        return None

    try:
        with h5py.File(weights_path, "r") as handle:
            config = handle.attrs.get("model_config")
            if config is None:
                return None
            if isinstance(config, bytes):
                config = config.decode("utf-8")
            return json.loads(config)
    except Exception:
        return None


def _looks_like_saved_residual_cnn(model_config: dict | None) -> bool:
    if not model_config:
        return False

    try:
        layers = model_config["config"]["layers"]
    except Exception:
        return False

    layer_names = {layer.get("config", {}).get("name") for layer in layers}
    required = {
        "data_augmentation",
        "conv2d",
        "conv2d_14",
        "global_average_pooling2d",
        "dense",
        "dense_1",
        "dropout_6",
    }
    return required.issubset(layer_names)


def load_cifar10_model(
    weights_path: str | Path,
    image_size: int,
    num_classes: int,
    architecture_type: str,
    depth: int,
) -> LoadedModel:
    tf = _require_tensorflow()
    weights_path = Path(weights_path)

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Model file not found at '{weights_path}'. "
            "Place modelo_cifar10_resnet_best.h5 in the project root or update config.yaml."
        )

    model_config = _read_h5_model_config(weights_path)

    try:
        model = tf.keras.models.load_model(weights_path, compile=False)
        return LoadedModel(model=model, source="full_model")
    except Exception as full_model_error:
        if _looks_like_saved_residual_cnn(model_config):
            model = _build_saved_residual_cnn(
                input_shape=(image_size, image_size, 3),
                num_classes=num_classes,
            )
            model.load_weights(weights_path, by_name=True)
            return LoadedModel(model=model, source="saved_residual_cnn_by_name")

        if architecture_type != "cifar_resnet_v1":
            raise RuntimeError(
                "The .h5 file was not a full saved model, and the configured architecture "
                f"'{architecture_type}' is not supported for weight-only loading."
            ) from full_model_error

        model = build_cifar_resnet_v1(
            input_shape=(image_size, image_size, 3),
            depth=depth,
            num_classes=num_classes,
        )
        try:
            model.load_weights(weights_path)
        except Exception as weights_error:
            raise RuntimeError(
                "Failed to load the .h5 as a full Keras model and also failed to load it "
                f"as weights for ResNet depth {depth}. If your trained model uses a different "
                "architecture or preprocessing, update config.yaml to match training."
            ) from weights_error

        return LoadedModel(model=model, source="weights_only")
