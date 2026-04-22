
import os
import sys
import cv2
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple

# Ensure the project root is in the Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.data_handling.video_loader import VideoLoader
from src.motion_analysis.optical_flow import MotionAnalyzer
from src.feature_extraction.spatio_temporal_features import FeatureExtractor
from src.models.oc_svm import OneClassSVMModel
from src.models.autoencoder import AutoencoderModel
from src.evaluation.metrics import evaluate_predictions, masks_to_frame_labels
from src.utils.smoothing import smooth_scores
from src.visualization.anomaly_visualizer import AnomalyVisualizer

# --- Configuration ---
DATASET_PATH = "data/raw/UCSDped2"
SVM_MODEL_PATH = "results/models/ocsvm_nu_0.05.joblib"
AE_MODEL_PATH = "results/models/autoencoder_model.joblib"
SAVE_VIDEO_PATH = "results/anomaly_output.avi"
WARMUP_FRAMES = 10
RESIZE_DIM = (224, 224)

def normalize_scores(scores: np.ndarray) -> np.ndarray:
    """
    Normalizes scores to the [0, 1] range using min-max scaling.
    """
    min_val = np.min(scores)
    max_val = np.max(scores)
    if max_val - min_val == 0:
        return scores
    return (scores - min_val) / (max_val - min_val)

def generate_research_plots(
    seq_name: str,
    features: np.ndarray,
    s_score_raw: np.ndarray,
    s_score_smooth: np.ndarray,
    ae_error_raw: np.ndarray,
    ae_error_smooth: np.ndarray,
    final_scores: np.ndarray,
    h_pred: np.ndarray,
    gt_labels: np.ndarray,
    threshold: float = 0.25
):
    """
    Generates paper-quality plots for a single video sequence.
    """
    plot_dir = Path("results/plots")
    plot_dir.mkdir(parents=True, exist_ok=True)
    frames = np.arange(len(features))

    # 1. Motion Feature Trends
    plt.figure()
    feature_names = ["Mean Magnitude", "Max Magnitude", "Direction Variance", "Foreground Area", "Area Change"]
    for i in range(features.shape[1]):
        plt.plot(frames, features[:, i], label=feature_names[i])
    plt.xlabel("Frame Index")
    plt.ylabel("Normalized Value")
    plt.title(f"Motion Feature Trends - {seq_name}")
    plt.legend()
    plt.savefig(plot_dir / "motion_feature_trends.png")
    plt.close()

    # 2. Model Score Comparison
    # Note: SVM and AE scores are normalized for hybrid, but here we plot smoothed versions
    plt.figure()
    plt.plot(frames, s_score_smooth, label="SVM Anomaly Score (Smoothed)")
    plt.plot(frames, ae_error_smooth, label="AE Reconstruction Error (Smoothed)")
    plt.xlabel("Frame Index")
    plt.ylabel("Anomaly Score")
    plt.title(f"Model Score Comparison - {seq_name}")
    plt.legend()
    plt.savefig(plot_dir / "model_score_comparison.png")
    plt.close()

    # 3. Hybrid Score with Threshold
    plt.figure()
    plt.plot(frames, final_scores, label="Hybrid Anomaly Score")
    plt.axhline(y=threshold, color='r', linestyle='--', label=f"Threshold ({threshold})")
    plt.xlabel("Frame Index")
    plt.ylabel("Fused Score (0-1)")
    plt.title(f"Hybrid Score with Decision Boundary - {seq_name}")
    plt.legend()
    plt.savefig(plot_dir / "hybrid_score_threshold.png")
    plt.close()

    # 4. Smoothing Effect Visualization (using SVM as example)
    plt.figure()
    plt.plot(frames, s_score_raw, label="Raw SVM Score")
    plt.plot(frames, s_score_smooth, label="Smoothed SVM Score")
    plt.xlabel("Frame Index")
    plt.ylabel("Score")
    plt.title(f"Smoothing Effect Visualization - {seq_name}")
    plt.legend()
    plt.savefig(plot_dir / "smoothing_effect.png")
    plt.close()

    # 5. Ground Truth vs Prediction
    # Map -1 (anomaly) to 1, and 1 (normal) to 0 for easier plotting
    gt_plot = np.where(gt_labels == -1, 1, 0)
    pred_plot = np.where(h_pred == -1, 1, 0)
    
    plt.figure()
    plt.step(frames, gt_plot, label="Ground Truth", where='post')
    plt.step(frames, pred_plot, label="Predicted", where='post', linestyle='--')
    plt.xlabel("Frame Index")
    plt.ylabel("Label (1=Anomaly, 0=Normal)")
    plt.ylim(-0.1, 1.1)
    plt.title(f"Ground Truth vs Prediction - {seq_name}")
    plt.legend()
    plt.savefig(plot_dir / "gt_vs_prediction.png")
    plt.close()

    print(f"\n[Success] Research plots saved to {plot_dir}/")

def main():
    """
    Executes the hybrid testing pipeline, combining SVM and Autoencoder predictions.
    """
    print("\n--- Hybrid Anomaly Detection Testing ---")

    # 1. Load Models
    print("\n[Step 1/4] Loading Trained Models...")
    if not os.path.exists(SVM_MODEL_PATH) or not os.path.exists(AE_MODEL_PATH):
        print("Error: Models not found. Ensure you have trained both SVM and Autoencoder.")
        return

    svm_model = joblib.load(SVM_MODEL_PATH)
    ae_model = AutoencoderModel()
    ae_model.load_model(AE_MODEL_PATH)
    print("  SVM and Autoencoder models loaded successfully.")

    # 2. Initialize Components and Load Data
    print("\n[Step 2/4] Initializing Components and Loading Test Data...")
    try:
        loader = VideoLoader(DATASET_PATH, resize=RESIZE_DIM, grayscale=True)
        test_sequences = loader.load_test_sequences()
        gt_sequences = loader.load_test_gt()
        gt_labels = {name: masks_to_frame_labels(masks) for name, masks in gt_sequences}
        print(f"  Loaded {len(test_sequences)} test sequences and ground truth.")
    except FileNotFoundError:
        print(f"Error: Dataset not found at {DATASET_PATH}.")
        return

    analyzer = MotionAnalyzer(warmup_frames=WARMUP_FRAMES)
    extractor = FeatureExtractor(normalize=True)
    visualizer = AnomalyVisualizer()

    # 3. Process Sequences and Get Predictions
    print("\n[Step 3/4] Processing Sequences and Combining Predictions...")
    svm_results, ae_results, hybrid_results = {}, {}, {}

    # Optional: Initialize VideoWriter (Step 4)
    video_writer = None
    
    # Store data for research plots (for the first sequence)
    plot_data = None

    for seq_name, frames in test_sequences:
        print(f"  Processing {seq_name}...")
        analyzer.frame_count = 0
        motion_data = analyzer.process_sequence(frames)
        seq_features = extractor.extract_sequence_features(motion_data)
        X_test = np.array(seq_features, dtype=np.float32)

        # 1. Get raw model outputs
        s_score = svm_model.score_samples(X_test)
        a_error = ae_model.compute_reconstruction_error(X_test)

        # 2. Apply temporal smoothing
        s_score_smooth = smooth_scores(s_score, window_size=5)
        a_error_smooth = smooth_scores(a_error, window_size=5)

        # 3. Normalize scores
        svm_scores_norm = normalize_scores(-s_score_smooth)
        ae_scores_norm = normalize_scores(a_error_smooth)

        # 4. Weighted fusion (Step 3D: 50% SVM, 50% AE)
        final_scores = 0.5 * svm_scores_norm + 0.5 * ae_scores_norm

        # 5. Thresholding (Step 3E)
        threshold = 0.25
        h_pred = np.where(final_scores > threshold, -1, 1)

        # Store plotting data for the first sequence
        if plot_data is None:
            # We need to find the ground truth for this sequence
            # (Note: gt_labels is a dict of {seq_name: array})
            current_gt = gt_labels.get(seq_name, np.ones(len(h_pred)))
            # Align length (in case of motion analysis skipping frames)
            min_len = min(len(X_test), len(current_gt))
            
            plot_data = {
                "seq_name": seq_name,
                "features": X_test[:min_len],
                "s_score_raw": s_score[:min_len],
                "s_score_smooth": s_score_smooth[:min_len],
                "ae_error_raw": a_error[:min_len],
                "ae_error_smooth": a_error_smooth[:min_len],
                "final_scores": final_scores[:min_len],
                "h_pred": h_pred[:min_len],
                "gt_labels": current_gt[:min_len]
            }

        # --- STEP 3: Visualization ---
        for i, frame in enumerate(frames):
            # The feature extraction/prediction might skip the first few frames 
            # or handle them differently due to motion analysis warmup.
            # In our case, MotionAnalyzer handles sequence length, so we align index.
            if i < len(h_pred):
                is_anomaly = h_pred[i] == -1
                vis_frame = visualizer.overlay_anomaly(frame, is_anomaly)

                # Display Output (Option 1)
                cv2.imshow("Anomaly Detection", vis_frame)
                cv2.waitKey(30)

                # Save Video (Option 2)
                if video_writer is None:
                    h, w = vis_frame.shape[:2]
                    os.makedirs(os.path.dirname(SAVE_VIDEO_PATH), exist_ok=True)
                    video_writer = cv2.VideoWriter(
                        SAVE_VIDEO_PATH,
                        cv2.VideoWriter_fourcc(*'XVID'),
                        10,
                        (w, h)
                    )
                video_writer.write(vis_frame)

        # For comparison, we also store the original model results
        svm_results[seq_name] = {"predictions": svm_model.predict(X_test), "scores": s_score}
        ae_results[seq_name] = {"predictions": ae_model.predict(X_test), "scores": -a_error}
        hybrid_results[seq_name] = {"predictions": h_pred, "scores": -final_scores}

    # Cleanup Visualization
    cv2.destroyAllWindows()
    if video_writer:
        video_writer.release()

    # 4. Evaluation and Comparison
    print("\n[Step 4/4] Evaluating and Generating Comparison Report...")
    
    svm_metrics = evaluate_predictions(svm_results, gt_labels, plot_roc=False)
    ae_metrics = evaluate_predictions(ae_results, gt_labels, plot_roc=False)
    hybrid_metrics = evaluate_predictions(hybrid_results, gt_labels, plot_roc=False)

    print("\n--- Model Comparison Table ---")
    print(f"{'Model':<10} | {'F1-Score':<10} | {'ROC-AUC':<10} | {'Precision':<10} | {'Recall':<10}")
    print("-" * 65)
    
    for name, m in [("SVM", svm_metrics), ("AE", ae_metrics), ("HYBRID", hybrid_metrics)]:
        print(f"{name:<10} | {m['f1']:<10.4f} | {m['roc_auc']:<10.4f} | {m['precision']:<10.4f} | {m['recall']:<10.4f}")
    
    print("-" * 65)
    print("Hybrid Logic: 0.5 * SVM_Norm + 0.5 * AE_Norm (Threshold: 0.25)")

    # 5. Generate Research Plots (for the first sequence)
    if plot_data:
        generate_research_plots(
            seq_name=plot_data["seq_name"],
            features=plot_data["features"],
            s_score_raw=plot_data["s_score_raw"],
            s_score_smooth=plot_data["s_score_smooth"],
            ae_error_raw=plot_data["ae_error_raw"],
            ae_error_smooth=plot_data["ae_error_smooth"],
            final_scores=plot_data["final_scores"],
            h_pred=plot_data["h_pred"],
            gt_labels=plot_data["gt_labels"],
            threshold=0.25
        )

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nAn error occurred: {e}")
