import yaml
import numpy as np 
import pandas as pd
import tensorflow as tf
from src.data import load_splits
from src.data import get_datasets

#           filepath              label   patient_id  split
# 0  test/CNV/CNV-1016042-1.jpeg   CNV    1016042   val
# 1  test/CNV/CNV-1016042-2.jpeg   CNV    1016042   val
# 2  test/CNV/CNV-1016042-3.jpeg   CNV    1016042   val
# 3  test/CNV/CNV-1016042-4.jpeg   CNV    1016042   val
# 4   test/CNV/CNV-103044-1.jpeg   CNV     103044   val

def find_majority_class(labels):
    if len(labels) == 0:
        raise ValueError("labels cannot be empty")
    count = {}
    for label in labels:
        count[label] = count.get(label, 0) + 1
    return max(count, key=count.get)


def build_class_to_index(class_names):
    if len(class_names) == 0:
        raise ValueError("class_names cannot be empty")
    if len(set(class_names)) != len(class_names):
        raise ValueError("class_names contains duplicates")
    mapping = {clss: i for i, clss in enumerate(class_names)}
    return mapping

def get_class_idx(class_name, class_names):
    mapping = build_class_to_index(class_names)
    if class_name not in mapping:
        raise ValueError(f"Unknown class: {class_name}")
    return mapping[class_name]


def build_logistic_regression(input_shape, num_classes, l2_reg=1e-4):
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")

    model = tf.keras.Sequential([
        tf.keras.Input(shape=input_shape),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(
            num_classes,
            activation="softmax",
            kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
        ),
    ], name="logistic_regression")

    return model

def predict_constant(class_index, n_samples):
    if n_samples < 0:
        raise ValueError("n_samples cannot be negative")
    return np.full(n_samples, class_index, dtype=np.int64)



if __name__ == "__main__":
    with open("configs/data.yaml", "r") as f:
        config = yaml.safe_load(f)
    df = load_splits(config["split"]["splits_csv"])
    print(df.head())
    train_labels = df[df["split"] == "train"]["label"]
    n = find_majority_class(train_labels)
    class_ = config["class_names"]
    cls = build_class_to_index(class_)
    idx = get_class_idx(n ,class_ )
    print(idx)
    

