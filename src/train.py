import tensorflow as tf
import yaml

from src.models import (
    find_majority_class,
    get_class_idx,
    build_logistic_regression,
    build_simple_cnn,
    predict_constant,
    build_ResNet50_finetune,
    build_resnet50_classifier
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

    for key, value in model_config.items():
        if isinstance(value, dict) and isinstance(config.get(key), dict):
            config[key].update(value)
        else:
            config[key] = value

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
    image_size = config["preprocessing"]["image_size"]
    input_shape = tuple(image_size)
    model = build_logistic_regression(
        input_shape=input_shape,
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
    input_shape = config["preprocessing"]["image_size"]

    model = build_simple_cnn(
        input_shape=input_shape,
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

def run_resnet50_classifier(config):
    train_ds, val_ds, _, class_names, class_weights = get_datasets(config)
    model_config = config["model"]
    training_config = config["training"]
    input_shape = tuple(config["preprocessing"]["image_size"])
    model = build_resnet50_classifier(input_shape=input_shape ,
                                      num_classes=model_config["num_classes"],
                                      dropout_rate=model_config["dropout_rate"])
    
    model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=training_config["learning_rate"]),
                                       loss="categorical_crossentropy",metrics=["accuracy"])
    
    callbacks = []
    early_stopping = config["early_stopping"]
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
    
    history = model.fit(train_ds,**fit_kwargs)
    metrics = evaluate_tf_model(model,val_ds,class_names)
    print(
            f"Resnet50 -> "
            f"Acc: {metrics['accuracy']:.4f} | "
            f"Balanced Acc: {metrics['balanced_accuracy']:.4f} | "
            f"Macro F1: {metrics['macro_f1']:.4f}"
        )
    
    return model, history, metrics
        
def run_resnet50_finetune(config):
    train_ds, val_ds, _, class_names, class_weights = get_datasets(config)
    model_config = config["model"]
    training_config = config["training"]
    input_shape = tuple(config["preprocessing"]["image_size"])
    base_model = tf.keras.applications.ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape
    )

    model = build_ResNet50_finetune(
        base_model=base_model,
        input_shape=input_shape,
        num_classes=model_config["num_classes"],
        num_unfreez_layer=model_config["unfreeze_layers"],
        dropout_rate=model_config["dropout_rate"]
    )

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=training_config["learning_rate"]),
                                                     loss="categorical_crossentropy",
                                                     metrics=["accuracy"]
                                                     )

    callbacks = []
    early_stopping = config["early_stopping"]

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

    history = model.fit(train_ds, **fit_kwargs)
    metrics = evaluate_tf_model( model,val_ds,class_names)

    print(
        f"ResNet50 Fine-tuning -> "
        f"Acc: {metrics['accuracy']:.4f} | "
        f"Balanced Acc: {metrics['balanced_accuracy']:.4f} | "
        f"Macro F1: {metrics['macro_f1']:.4f}"
    )

    return model, history, metrics

if __name__ == "__main__":

    # Load Baseline Config
    baseline_config = load_config(
        data_path="configs/data.yaml",
        model_path="configs/Baseline.yaml"
    )

    # 1. Majority Baseline
    majority_metrics = run_majority_baseline(baseline_config)

    # 2. Logistic Regression
    logistic_config = load_config(
        data_path="configs/data.yaml",
        model_path="configs/Baseline.yaml"
    )
    logistic_model, logistic_metrics = run_logistic_regression(logistic_config)

    # 3. Simple CNN
    simple_cnn_config = load_config(
        data_path="configs/data.yaml",
        model_path="configs/SimpleCNN.yaml"
    )
    simple_cnn_model, simple_cnn_metrics = run_simple_cnn(simple_cnn_config)

    # 4. ResNet50 Classifier
    classifier_config = load_config(
        data_path="configs/data.yaml",
        model_path="configs/_Resnet50.yaml"
    )
    classifier_model, classifier_history, classifier_metrics = (
        run_resnet50_classifier(classifier_config)
    )

    # 5. ResNet50 Fine-tuning
    finetune_config = load_config(
        data_path="configs/data.yaml",
        model_path="configs/resnet50_finetune.yaml"
    )
    finetune_model, finetune_history, finetune_metrics = (
        run_resnet50_finetune(finetune_config)
    )