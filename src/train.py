from src.models import (
    find_majority_class ,build_class_to_index,
    get_class_idx , build_logistic_regression, predict_constant
)
from src.data import load_splits , get_datasets
import tensorflow as tf 
import numpy as np 
from src.evaluate import evaluate_predictions, evaluate_tf_model
import yaml

def run_majority_baseline(config):
    df = load_splits(config["split"]["splits_csv"])
    train_labels = df[df["split"] == "train"]["label"]
    val_labels = df[df["split"] == "val"]["label"]
    majority_class = find_majority_class(train_labels)
    majority_idx = get_class_idx(majority_class, config["class_names"])
    class_to_idx = build_class_to_index(config["class_names"])
    y_val = np.array([class_to_idx[label] for label in val_labels],
                     dtype=np.int64)
    y_pred = predict_constant(majority_idx, len(y_val))
    metrics = evaluate_predictions(val_labels, y_pred, config["class_names"])
    print(
        f"Majority Baseline ({majority_class}) -> "
        f"Acc: {metrics['accuracy']:.4f} | "
        f"Balanced Acc: {metrics['balanced_accuracy']:.4f} | "
        f"Macro F1: {metrics['macro_f1']:.4f}"
    )
    return metrics

def run_logistic_regression(config, epochs=5, lr=1e-3):
    train_ds, val_ds, _, class_names, class_weights = get_datasets(config)
    size = config["preprocessing"]["image_size"]

    model = build_logistic_regression(
        input_shape=(size, size, 3),
        num_classes=len(class_names),
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
    )

    metrics = evaluate_tf_model(model, val_ds, class_names)
    print(
        f"Logistic Regression -> "
        f"Acc: {metrics['accuracy']:.4f} | "
        f"Balanced Acc: {metrics['balanced_accuracy']:.4f} | "
        f"Macro F1: {metrics['macro_f1']:.4f}"
    )
    return metrics

if __name__ == "__main__":
    with open("configs/data.yaml", "r") as f:
        config = yaml.safe_load(f)
    with open("configs/baseline_logistic.yaml", "r") as f:
            l_config = yaml.safe_load(f)
    run_majority_baseline(config)
    run_logistic_regression(l_config)