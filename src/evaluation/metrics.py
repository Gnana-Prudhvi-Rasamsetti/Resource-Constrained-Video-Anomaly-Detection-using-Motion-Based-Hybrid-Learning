
import numpy as np
import joblib
import sys
from pathlib import Path
from typing import List, Dict, Tuple
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# Ensure the project root is in the Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.data_handling.video_loader import VideoLoader

def masks_to_frame_labels(masks: List[np.ndarray]) -> np.ndarray:
    """
    Converts a list of ground truth masks to frame-level binary labels.

    Args:
        masks (List[np.ndarray]): List of ground truth masks for a sequence.

    Returns:
        np.ndarray: A binary array where 1 indicates an anomalous frame.
    """
    # A frame is anomalous if any pixel in its GT mask is non-zero.
    return np.array([1 if np.any(mask > 0) else 0 for mask in masks], dtype=int)

def evaluate_predictions(
    test_results: Dict[str, Dict],
    gt_labels: Dict[str, np.ndarray],
    plot_roc: bool = True,
    save_path: str = "results/plots/roc_curve.png"
) -> Dict[str, float]:
    """
    Computes frame-level evaluation metrics by aligning predictions with ground truth.

    Args:
        test_results (Dict[str, Dict]): The output from the testing pipeline.
        gt_labels (Dict[str, np.ndarray]): Dictionary of ground truth frame labels.
        plot_roc (bool): Whether to plot and save the ROC curve.
        save_path (str): Path to save the ROC curve plot.

    Returns:
        Dict[str, float]: A dictionary containing accuracy, precision, recall, f1, and roc_auc.
    """
    all_preds = []
    all_scores = []
    all_gt = []

    for seq_name, results in test_results.items():
        if seq_name in gt_labels:
            preds = results["predictions"]
            scores = results["scores"]
            gt = gt_labels[seq_name]

            # Ensure lengths match by truncating the longer array
            min_len = min(len(preds), len(gt))
            if len(preds) != len(gt):
                print(f"Warning: Mismatch in length for sequence {seq_name}. Truncating to {min_len} frames.")
            
            all_preds.extend(preds[:min_len])
            all_scores.extend(scores[:min_len])
            all_gt.extend(gt[:min_len])
        else:
            print(f"Warning: Ground truth for sequence {seq_name} not found. Skipping.")

    # Convert to numpy arrays
    all_preds = np.array(all_preds)
    all_scores = np.array(all_scores)
    all_gt = np.array(all_gt)

    # OC-SVM returns 1 for normal, -1 for anomaly. We need 0/1 for metrics.
    # Convert predictions: -1 (anomaly) -> 1, 1 (normal) -> 0
    binary_preds = np.where(all_preds == -1, 1, 0)

    # OC-SVM scores are higher for normal samples. For ROC AUC, we need scores
    # where higher values indicate a higher likelihood of being an anomaly.
    # Therefore, we use the negative of the scores.
    anomaly_scores = -all_scores

    # Compute metrics
    metrics = {
        "accuracy": accuracy_score(all_gt, binary_preds),
        "precision": precision_score(all_gt, binary_preds, zero_division=0),
        "recall": recall_score(all_gt, binary_preds, zero_division=0),
        "f1": f1_score(all_gt, binary_preds, zero_division=0),
        "roc_auc": roc_auc_score(all_gt, anomaly_scores)
    }

    # Plot ROC curve
    if plot_roc:
        fpr, tpr, _ = roc_curve(all_gt, anomaly_scores)
        plt.figure()
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {metrics["roc_auc"]:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        
        # Ensure directory exists
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path)
        print(f"ROC curve saved to {save_path}")

    return metrics

# --- Example Usage ---
if __name__ == "__main__":
    # This is an example of how to use the evaluation functions.
    # It requires the output from test.py and the raw dataset.

    # 1. Load test results
    RESULTS_PATH = "results/test_results.joblib"
    DATASET_PATH = "data/raw/UCSDped2"

    if not Path(RESULTS_PATH).exists():
        print(f"Test results not found at {RESULTS_PATH}. Please run scripts/test.py first.")
        sys.exit(1)

    test_results = joblib.load(RESULTS_PATH)

    # 2. Load ground truth masks and convert to frame-level labels
    try:
        loader = VideoLoader(DATASET_PATH, grayscale=True)
        gt_sequences = loader.load_test_gt()
        gt_labels = {name: masks_to_frame_labels(masks) for name, masks in gt_sequences}
        print(f"Loaded and processed ground truth for {len(gt_labels)} sequences.")
    except FileNotFoundError:
        print(f"Dataset not found at {DATASET_PATH}. Cannot load ground truth.")
        sys.exit(1)

    # 3. Evaluate
    final_metrics = evaluate_predictions(test_results, gt_labels)

    # 4. Print results
    print("\n--- Frame-Level Evaluation Metrics ---")
    for key, value in final_metrics.items():
        print(f"  {key.capitalize()}: {value:.4f}")
    print("-------------------------------------")
