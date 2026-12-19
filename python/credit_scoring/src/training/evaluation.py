import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import roc_auc_score


def compute_classification_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float =0.5) -> dict[str, float| int]:
    """Calculo de metricas binarias apartie de predicciones del modelo"""
    if not (0.0 <=threshold  <= 1.0):
        raise ValueError(f"threshold debe estar entre [0,1], recibido {threshold}")
    y_true_arr = np.asarray(y_true, dtype = np.int64 ).reshape(-1)  
    probs_arr = np.asarray(probs, np.float64).reshape(-1)

    if y_true_arr.size ==0:
        raise ValueError("y_true no puede estar vacio.")
    if y_true_arr.shape != probs_arr.shape:
        raise ValueError(f"Dimensiones incompatibles: y_true = {y_true_arr.shape} probs = {probs.shape}")
    if not np.all(np.isfinite(probs_arr)):
        raise ValueError('Las probabilidades contienen NaN o infinitos.')
    if np.any((probs_arr <0.0) | (probs_arr > 1.0)):
        raise ValueError("Todas las probabilidades deben estar entre [0,1].")

    y_pred = (probs_arr>=threshold).astype(np.int64)
    tn, fp, fn,tp = confusion_matrix(y_true_arr, y_pred, labels =[0,1]).ravel()

    roc_auc = (float(roc_auc_score(y_true_arr, probs_arr))
                    if len(np.unique(y_true_arr)) == 2
                    else float("nan")
                    )

    return {'threshold': threshold,
            'accuracy': float((y_pred == y_true_arr).mean()),
            'roc_auc': roc_auc,
            'prob_min':float(probs_arr.min()),
            'prob_mean': float(probs_arr.mean()),
            'prob_max': float(probs_arr.max()),
            'tn': int(tn),
            'fp':int(fp),
            'fn':int(fn),
            'tp': int(tp),
            'precision_good':float(precision_score(y_true_arr, y_pred, pos_label = 1, zero_division=0)),
            'recall_good': float(recall_score(y_true_arr, y_pred, pos_label =1, zero_division=0)),
            'f1_good':float(f1_score(y_true_arr,y_pred, pos_label=1,zero_division=0)),
            'precision_bad':float(precision_score(y_true_arr, y_pred, pos_label=0, zero_division=0)),
            'recall_bad': float(recall_score(y_true_arr, y_pred, pos_label=0, zero_division=0)),
            'f1_bad': float(f1_score(y_true_arr, y_pred, pos_label=0, zero_division=0)),
            }


def evaluate_model(model: torch.nn.Module, 
    X: torch.Tensor, 
    y: torch.Tensor, 
    criterion: torch.nn.Module, 
    threshold: float =0.5)   -> dict[str, float | int]:

    """Evalua el modelo sin gradientes y devuelve la perdida + metricas """
    model.eval()
    with torch.no_grad():
        logits = model(X)
        loss = criterion(logits,y)
        probs = torch.sigmoid(logits).detach().cpu().numpy()
    
    y_true = y.detach().cpu().numpy()
    metrics = compute_classification_metrics(y_true, probs, threshold = threshold)
    metrics["loss"] = float(loss.item())
    return metrics

def format_classification_report(metrics: dict[str, float | int], split_name: str = "validacion") -> str:
    """Formatea el diccionario de metricas para inspeccion en consola."""
    lines = [
        f"\n--- Evaluacion final en {split_name} (umbral={metrics['threshold']:.2f}) ---",
        f"Loss: {metrics['loss']:.4f} | Accuracy: {metrics['accuracy']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}",
        (
            f"Probs -> min={metrics['prob_min']:.4f} | "
            f"mean={metrics['prob_mean']:.4f} | max={metrics['prob_max']:.4f}"
        ),
        "Matriz de confusion (filas=real [bad, good], cols=pred [bad, good]):",
        f"  TN (bad->bad):  {metrics['tn']:3d} | FP (bad->good):  {metrics['fp']:3d}",
        f"  FN (good->bad): {metrics['fn']:3d} | TP (good->good): {metrics['tp']:3d}",
        (
            f"Clase good (1) -> precision={metrics['precision_good']:.3f} | "
            f"recall={metrics['recall_good']:.3f} | f1={metrics['f1_good']:.3f}"
        ),
        (
            f"Clase bad  (0) -> precision_bad={metrics['precision_bad']:.3f} | "
            f"recall_bad={metrics['recall_bad']:.3f} | f1={metrics['f1_bad']:.3f}"
        ),
    ]
    return "\n".join(lines)

def evaluate_thresholds(model: torch.nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    thresholds: list[float]) -> list[dict[str, float | int]]:

    """Evalua multiples umbrales de decision en un solo pase del modelo."""
    model.eval()

    with torch.no_grad():
        probs = torch.sigmoid(model(X)).detach().cpu().numpy()

    y_true = y.detach().cpu().numpy()
    return [
        compute_classification_metrics(y_true, probs, threshold=t)
        for t in thresholds
    ]


def format_threshold_table(results: list[dict[str, float | int]]) -> str:
    """Formatea una tabla comparativa de metricas por umbral."""
    header = (
        "\n--- Comparacion de umbrales en validacion ---\n"
        "Umbral |  Acc  | TN  | FP  | FN  | TP  | Rec(bad) | Rec(good) | F1(bad)"
    )
    rows = [
        (
            f" {r['threshold']:4.2f}  | {r['accuracy']:.3f} | "
            f"{r['tn']:3d} | {r['fp']:3d} | {r['fn']:3d} | {r['tp']:3d} | "
            f"  {r['recall_bad']:.3f}  |   {r['recall_good']:.3f}   |  {r['f1_bad']:.3f}"
        )
        for r in results
    ]
    return "\n".join([header, *rows])