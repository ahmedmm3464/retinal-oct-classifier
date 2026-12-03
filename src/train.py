import tensorflow as tf
import yaml

from src.models import (
    find_majority_class,
    get_class_idx,
    build_logistic_regression,
    build_simple_cnn,
    predict_constant,
)
from src.data import load_splits, get_datasets
from src.evaluate import (
    evaluate_predictions,
    evaluate_tf_model,
)
from src.utils.device import configure_device

def load_config(data_path, model_path):
    with open(data_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    with open(model_path, "r", encoding="utf-8") as f:
        model_config = yaml.safe_load(f)

    # Merge model configuration without replacing
    # entire shared configuration sections.
    for key, value in model_config.items():
        if isinstance(value, dict) and isinstance(config.get(key), dict):
            config[key].update(value)
        else:
            config[key] = value

    # Resolve environment-specific paths.
    environment = config["dataset"]["environment"].lower()

    if environment == "local":
        image_dir = config["dataset"]["image_dir"]
        if isinstance(image_dir, dict):
            image_dir = {k.lower(): v for k, v in image_dir.items()}["local"]
        image_dir = image_dir.strip()

        splits_csv = config["split"]["splits_csv"]
        if isinstance(splits_csv, dict):
            splits_csv = {k.lower(): v for k, v in splits_csv.items()}["local"]
        splits_csv = splits_csv.strip()

    elif environment == "colab":
        image_dir = config["dataset"]["image_dir_colab"]
        splits_csv = config["split"]["splits_csv"]
        if isinstance(splits_csv, dict):
            splits_csv = {k.lower(): v for k, v in splits_csv.items()}["colab"]
        else:
            splits_csv = "/content/data/splits.csv"

    else:
        raise ValueError(f"Unknown environment: {environment}")

    config["dataset"]["image_dir"] = image_dir
    config["split"]["splits_csv"] = splits_csv

    return config



def run_majority_baseline(config):
    df = load_splits(config["split"]["splits_csv"])

    train_labels = df.loc[df["split"] == "train", "label"]
    val_labels = df.loc[df["split"] == "val", "label"]

    majority_class = find_majority_class(train_labels)
    majority_idx = get_class_idx(majority_class, config["class_names"])
    y_pred = predict_constant(majority_idx, len(val_labels))

    metrics = evaluate_predictions(
        val_labels,
        y_pred,
        config["class_names"]
    )

    print(
        f"Majority Baseline ({majority_class}) -> "
        f"Acc: {metrics['accuracy']:.4f} | "
        f"Balanced Acc: {metrics['balanced_accuracy']:.4f} | "
        f"Macro F1: {metrics['macro_f1']:.4f}"
    )

    return metrics

def run_logistic_regression(config):
    train_ds, val_ds, _, class_names, class_weights = get_datasets(config)

    model_config = config["models"]["logistic_regression"]
    size = config["preprocessing"]["image_size"]

    model = build_logistic_regression(
        input_shape=(size, size, 3),
        num_classes=len(class_names)
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=model_config["training"]["learning_rate"]
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    fit_kwargs = {
        "validation_data": val_ds,
        "epochs": model_config["training"]["epochs"],
    }

    if config["imbalance"]["method"] == "class_weights":
        fit_kwargs["class_weight"] = class_weights

    model.fit(
        train_ds,
        **fit_kwargs
    )

    metrics = evaluate_tf_model(
        model,
        val_ds,
        class_names
    )

    print(
        f"Logistic Regression -> "
        f"Acc: {metrics['accuracy']:.4f} | "
        f"Balanced Acc: {metrics['balanced_accuracy']:.4f} | "
        f"Macro F1: {metrics['macro_f1']:.4f}"
    )

    return model, metrics


def run_simple_cnn(config):
    train_ds, val_ds, _, class_names, class_weights = get_datasets(config)

    model_config = config["model"]
    training_config = config["training"]
    size = config["preprocessing"]["image_size"]

    model = build_simple_cnn(
        input_shape=(size, size, 3),
        num_classes=len(class_names),
        dropout_rate=model_config["dropout_rate"]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=training_config["learning_rate"]
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = []
    early_stopping = training_config["early_stopping"]

    if early_stopping["enabled"]:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor=early_stopping["monitor"],
                patience=early_stopping["patience"],
                restore_best_weights=early_stopping["restore_best_weights"]
            )
        )

    model.summary()

    fit_kwargs = {
        "validation_data": val_ds,
        "epochs": training_config["epochs"],
        "callbacks": callbacks
    }

    if config["imbalance"]["method"] == "class_weights":
        fit_kwargs["class_weight"] = class_weights

    model.fit(
        train_ds,
        **fit_kwargs
    )

    metrics = evaluate_tf_model(
        model,
        val_ds,
        class_names
    )

    print(
        f"Simple CNN -> "
        f"Acc: {metrics['accuracy']:.4f} | "
        f"Balanced Acc: {metrics['balanced_accuracy']:.4f} | "
        f"Macro F1: {metrics['macro_f1']:.4f}"
    )

    return model, metrics


if __name__ == "__main__":
    config = load_config(
        data_path="configs/data.yaml",
        model_path="configs/Baseline.yaml"
    )

    configure_device(config)

    baseline_config = config["models"]
    if baseline_config["majority"]["enabled"]:
        majority_metrics = run_majority_baseline(config)
    if baseline_config["logistic_regression"]["enabled"]:
        logistic_model, logistic_metrics = run_logistic_regression(config)