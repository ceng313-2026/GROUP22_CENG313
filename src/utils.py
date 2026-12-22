import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize


def compute_macro_auc(y_true, y_pred_proba, classes):
    """
    Computes Macro-averaged ROC-AUC score for multi-class predictions.
    BirdCLEF official evaluation metric.
    """
    y_true_bin = label_binarize(y_true, classes=classes)
    return float(
        roc_auc_score(y_true_bin, y_pred_proba, multi_class="ovr", average="macro")
    )


def print_metrics_summary(score, metric_name="Macro ROC-AUC"):
    """
    Utility printer for evaluation metrics.
    """
    print(f"Validation {metric_name} Score: {score:.4f}")


def evaluate_predictions(y_true, y_proba, class_names):
    """
    Computes Macro ROC-AUC, Macro F1, Accuracy, Log-Loss, and per-class ROC-AUC.
    y_true should be integer class indices in [0, len(class_names) - 1].
    """
    y_true = np.asarray(y_true)
    y_pred = np.argmax(y_proba, axis=1)
    n_classes = len(class_names)
    classes = list(range(n_classes))

    y_bin = label_binarize(y_true, classes=classes)
    macro_auc = float(roc_auc_score(y_bin, y_proba, multi_class="ovr", average="macro"))
    per_class_auc = {}
    for idx, name in enumerate(class_names):
        per_class_auc[name] = float(roc_auc_score(y_bin[:, idx], y_proba[:, idx]))

    metrics = {
        "macro_auc": macro_auc,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "log_loss": float(log_loss(y_true, np.clip(y_proba, 1e-7, 1 - 1e-7), labels=classes)),
        "per_class_auc": per_class_auc,
        "report": classification_report(y_true, y_pred, target_names=class_names, digits=4),
    }
    return metrics


def plot_model_comparison(results_df, metric_col="Macro ROC-AUC", save_path=None):
    plt.figure(figsize=(10, 5))
    order = results_df.sort_values(metric_col, ascending=True)
    colors = sns.color_palette("viridis", len(order))
    bars = plt.barh(order["Model"], order[metric_col], color=colors)

    for bar, val in zip(bars, order[metric_col]):
        plt.text(
            val + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontweight="bold",
        )

    plt.xlim(0.5, min(1.05, order[metric_col].max() + 0.08))
    plt.xlabel(metric_col)
    plt.title(f"Model Progression on Held-Out Validation Split ({metric_col})")
    plt.grid(axis="x", linestyle="--", alpha=0.6)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names, title="Confusion Matrix", save_path=None):
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0.0,
        vmax=1.0,
    )
    plt.title(title)
    plt.xlabel("Predicted Species")
    plt.ylabel("True Species")
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_multiclass_roc(y_true, y_proba, class_names, title="One-vs-Rest ROC Curves", save_path=None):
    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    plt.figure(figsize=(8, 6))
    for i, name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        auc_i = roc_auc_score(y_bin[:, i], y_proba[:, i])
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_i:.4f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.02])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.4)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_training_history(history, title="CNN Training & Validation History", save_path=None):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title("Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.4)

    axes[1].plot(epochs, history["val_auc"], marker="o", color="tab:green", label="Val Macro ROC-AUC")
    axes[1].set_title("Validation Macro ROC-AUC")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro ROC-AUC")
    axes[1].legend()
    axes[1].grid(alpha=0.4)

    fig.suptitle(title)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_error_spectrograms(val_df, specs, y_true, y_proba, idx_to_label, n_samples=4, save_path=None):
    """
    Visualizes the highest-confidence misclassified spectrograms for qualitative error analysis.
    """
    y_pred = np.argmax(y_proba, axis=1)
    wrong_idx = np.where(y_pred != y_true)[0]
    if len(wrong_idx) == 0:
        print("No misclassified samples found.")
        return

    confidences = y_proba[wrong_idx, y_pred[wrong_idx]]
    top_wrong = wrong_idx[np.argsort(-confidences)[:n_samples]]

    fig, axes = plt.subplots(1, len(top_wrong), figsize=(4.5 * len(top_wrong), 4))
    if len(top_wrong) == 1:
        axes = [axes]

    for ax, idx in zip(axes, top_wrong):
        true_lbl = idx_to_label[int(y_true[idx])]
        pred_lbl = idx_to_label[int(y_pred[idx])]
        conf = float(y_proba[idx, y_pred[idx]])
        rating = val_df.iloc[idx].get("rating", np.nan)

        ax.imshow(specs[idx].astype(np.float32), origin="lower", aspect="auto", cmap="magma")
        ax.set_title(f"True: {true_lbl} | Pred: {pred_lbl}\nConf: {conf:.2f} | Rating: {rating}")
        ax.set_xlabel("Time Frames")
        ax.set_ylabel("Mel Bins")

    plt.suptitle("Highest-Confidence Misclassified Validation Recordings")
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def save_evaluation_summary(results_df, output_path="submissions/assignment2_results.csv"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    results_df.to_csv(output_path, index=False)
    print(f"Saved evaluation summary to {output_path}")
