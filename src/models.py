import yaml
import numpy as np 
import pandas as pd
import tensorflow as tf
from src.data import load_splits
from src.data import get_datasets
from tensorflow import keras
from tensorflow.keras.applications import ResNet50


def find_majority_class(labels):
    labels = list(labels)

    if len(labels) == 0:
        raise ValueError("labels cannot be empty")

    counts = {}

    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return max(counts, key=counts.get)


def build_class_to_index(class_names):
    if len(class_names) == 0:
        raise ValueError("class_names cannot be empty")

    if len(set(class_names)) != len(class_names):
        raise ValueError("class_names contains duplicates")

    return {
        class_name: index
        for index, class_name in enumerate(class_names)
    }


def get_class_idx(class_name, class_names):
    mapping = build_class_to_index(class_names)

    if class_name not in mapping:
        raise ValueError(f"Unknown class: {class_name}")

    return mapping[class_name]


def predict_constant(class_index, n_samples):
    if n_samples < 0:
        raise ValueError("n_samples cannot be negative")

    return np.full(n_samples, class_index, dtype=np.int64)


def build_logistic_regression(input_shape,num_classes,l2_reg=1e-4):
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")

    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=input_shape),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(
                num_classes,
                activation="softmax",
                kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
            ),
        ],
        name="logistic_regression"
    )

    return model


def build_mlp_classifier(
    input_shape, num_classes, hidden_units=128, dropout_rate=0.3,
    downscale_size=64,
):
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    if hidden_units < 1:
        raise ValueError("hidden_units must be positive")
    if downscale_size < 1:
        raise ValueError("downscale_size must be positive")
    if not 0 <= dropout_rate < 1:
        raise ValueError("dropout_rate must be between 0 and 1")

    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Resizing(downscale_size, downscale_size)(inputs)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(hidden_units, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="mlp")


def build_simple_cnn(
    input_shape, num_classes, dropout_rate=0.3, filters=(32, 64, 128)
):
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")

    if not 0 <= dropout_rate < 1:
        raise ValueError("dropout_rate must be between 0 and 1")

    if (
        not isinstance(filters, (list, tuple))
        or len(filters) != 3
        or any(not isinstance(value, int) or value < 1 for value in filters)
    ):
        raise ValueError("filters must contain three positive integers")

    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=input_shape),
            tf.keras.layers.Conv2D(
                filters[0],
                kernel_size=3,
                padding="same",
                activation="relu"
            ),
            tf.keras.layers.MaxPooling2D(pool_size=2),
            tf.keras.layers.Conv2D(
                filters[1],
                kernel_size=3,
                padding="same",
                activation="relu"
            ),
            tf.keras.layers.MaxPooling2D(pool_size=2),
            tf.keras.layers.Conv2D(
                filters[2],
                kernel_size=3,
                padding="same",
                activation="relu"
            ),
            tf.keras.layers.MaxPooling2D(pool_size=2),
            tf.keras.layers.GlobalAveragePooling2D(),

            tf.keras.layers.Dense(
                128,
                activation="relu"
            ),

            tf.keras.layers.Dropout(dropout_rate),
            tf.keras.layers.Dense(
                num_classes,
                activation="softmax"
            ),
        ],
        name="simple_cnn"
    )

    return model

def build_classifier_head(base_model , input_shape , num_classes,dropout_rate=0.3):
    inputs = keras.Input(shape = input_shape) 
    x = base_model(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(256, activation="relu")(x)
    x = keras.layers.Dropout(dropout_rate)(x)
    
    outputs = keras.layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float32"
    )(x)
    return keras.Model(inputs, outputs)


def build_resnet50_classifier(input_shape,num_classes,dropout_rate=0.3):
    
    base_model = keras.applications.ResNet50(
        weights='imagenet',
        input_shape=input_shape,
        include_top=False
    )
    base_model.trainable = False
    
    model = build_classifier_head(
    base_model,
    input_shape = input_shape,
    num_classes = num_classes,
    dropout_rate = dropout_rate
    )
    
    return model

def build_ResNet50_finetune(base_model,input_shape,num_classes,num_unfreez_layer = 1,dropout_rate=0.3):
    base_model.trainable = True
    for layer in base_model.layers[:-num_unfreez_layer]:
        layer.trainable = False
        
    model = build_classifier_head(
        base_model,
        input_shape=input_shape,
        num_classes=num_classes,
        dropout_rate=dropout_rate
    )

    return model
