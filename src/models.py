import yaml
import numpy as np 
import pandas as pd
import tensorflow as tf
from src.data import load_splits
from src.data import get_datasets


import numpy as np
import tensorflow as tf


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

def build_simple_cnn(input_shape,num_classes,dropout_rate=0.3):
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")

    if not 0 <= dropout_rate < 1:
        raise ValueError("dropout_rate must be between 0 and 1")

    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=input_shape),

            # Block 1
            tf.keras.layers.Conv2D(
                32,
                kernel_size=3,
                padding="same",
                activation="relu"
            ),
            tf.keras.layers.MaxPooling2D(pool_size=2),

            # Block 2
            tf.keras.layers.Conv2D(
                64,
                kernel_size=3,
                padding="same",
                activation="relu"
            ),
            tf.keras.layers.MaxPooling2D(pool_size=2),

            # Block 3
            tf.keras.layers.Conv2D(
                128,
                kernel_size=3,
                padding="same",
                activation="relu"
            ),
            tf.keras.layers.MaxPooling2D(pool_size=2),

            # Classification Head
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
