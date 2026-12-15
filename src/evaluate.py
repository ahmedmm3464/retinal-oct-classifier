import numpy as np
import json
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    recall_score,
)


def _to_class_indices(y, class_names=None) : 
    "Handel Three Cases : (Labels : (0,1,2)  , One Hot Encoded , class name )"
    arr = np.asarray(y)
    if arr.ndim == 2 : 
        return np.argmax(arr , axis=1)
    if arr.ndim != 1 : 
        raise ValueError(f"Expected 1D or 2D labels, got shape {arr.shape}")
    if arr.dtype.kind in {"U" , "O" , "S"} :
        if class_names is None : 
            raise ValueError("class_names is required when passing string labels")
        name_to_idx = {name : idx  for idx , name in enumerate(class_names) }
        try:
            return np.array([name_to_idx[val] for val in arr], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"Unknown label {exc.args[0]!r} not in {class_names}") from exc
    return arr.astype(np.int64)


def evaluate_predictions(y_true, y_pred, class_names):
    y_true_idx  = _to_class_indices(y_true ,class_names )
    y_pred_idx = _to_class_indices(y_pred , class_names)
    
    if len(y_true_idx) == 0:
        raise ValueError("Cannot evaluate on empty labels")
    if len(y_true_idx) != len(y_pred_idx):
        raise ValueError(f"Length mismatch: y_true ({len(y_true_idx)}) != y_pred ({len(y_pred_idx)})")
    
    labels = list(range(len(class_names)))
    report = classification_report(
    y_true_idx,
    y_pred_idx,
    labels=labels,
    target_names=class_names,
    output_dict=True,
    zero_division=0,
    )
    confusion_matrix_ = confusion_matrix(y_true_idx , y_pred_idx,labels=labels).tolist()
    per_class = {name : report[name] for name in class_names} 
    
    return {
        "accuracy": float(report["accuracy"]),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_idx, y_pred_idx)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix_
        }

def evaluate_tf_model(model, dataset, class_names):
    y_true_batches = []
    y_pred_batches = []
    
    for images , labels in dataset : 
        preds = model(images , training = False)
        y_true_batches.append(labels.numpy())
        y_pred_batches.append(preds.numpy())
    if not y_true_batches:
        raise ValueError("Cannot evaluate on an empty dataset")

    y_true = np.concatenate(y_true_batches, axis=0)
    y_pred = np.concatenate(y_pred_batches, axis=0)

    return evaluate_predictions(y_true, y_pred, class_names)

def save_metrics(metrics, output_path):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)