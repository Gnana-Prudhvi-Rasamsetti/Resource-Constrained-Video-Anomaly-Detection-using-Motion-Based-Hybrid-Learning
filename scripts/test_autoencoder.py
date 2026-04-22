
import os
import sys
import numpy as np
import joblib
from pathlib import Path
from typing import Dict

# Ensure the project root is in the Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.data_handling.video_loader import VideoLoader
from src.motion_analysis.optical_flow import MotionAnalyzer
from src.feature_extraction.spatio_temporal_features import FeatureExtractor
from src.models.autoencoder import AutoencoderModel
from src.evaluation.metrics import evaluate_predictions, masks_to_frame_labels
from src.utils.smoothing import smooth_scores

# --- Configuration ---
DATASET_PATH = "data/raw/UCSDped2"
MODEL_PATH = "results/models/autoencoder_model.joblib"
RESULTS_SAVE_PATH = "results/ae_test_results.joblib"
WARMUP_FRAMES = 10
RESIZE_DIM = (224, 224)

def main():
    """
    Full testing and evaluation pipeline for the Autoencoder model.
    """
    print("\n--- Autoencoder Testing Pipeline ---")

    # 1. Load Trained Model
    print("\n[Step 1/5] Loading Trained Autoencoder Model...")
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}. Please run scripts/train_autoencoder.py first.")
        return
    
    ae_model = AutoencoderModel()
    ae_model.load_model(MODEL_PATH)
    print(f"  Model loaded successfully. Threshold: {ae_model.threshold:.6f}")

    # 2. Initialize Components and Load Data
    print("\n[Step 2/5] Initializing Components and Loading Test Data...")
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

    # 3. Process Each Sequence
    print("\n[Step 3/5] Processing Sequences and Predicting Anomalies...")
    all_test_results = {}

    for seq_name, frames in test_sequences:
        print(f"  Processing {seq_name} ({len(frames)} frames)...")
        
        # Reset analyzer for each sequence
        analyzer.frame_count = 0
        
        # Extract motion
        motion_data = analyzer.process_sequence(frames)
        
        # Extract features
        seq_features = extractor.extract_sequence_features(motion_data)
        X_test = np.array(seq_features, dtype=np.float32)
        
        # Compute reconstruction errors (scores)
        errors = ae_model.compute_reconstruction_error(X_test)
        
        # Apply temporal smoothing to errors
        errors = smooth_scores(errors, window_size=5)
        
        # Predict using smoothed errors
        # (We manually threshold since ae_model.predict uses unsmoothed errors internally)
        predictions = np.where(errors > ae_model.threshold, -1, 1)
        
        # Count anomalies
        num_anomalies = np.sum(predictions == -1)
        print(f"    -> Detected {num_anomalies} anomalies.")

        # Store results (OC-SVM metrics expect 'scores' to be higher for normal, 
        # but AE errors are higher for anomalies. evaluate_predictions handles 
        # this by negating the scores if they represent errors.)
        all_test_results[seq_name] = {
            "predictions": predictions,
            "scores": -errors  # Negate so that higher = more normal
        }

    # 4. Save Results
    print(f"\n[Step 4/5] Saving test results to {RESULTS_SAVE_PATH}...")
    os.makedirs(os.path.dirname(RESULTS_SAVE_PATH), exist_ok=True)
    joblib.dump(all_test_results, RESULTS_SAVE_PATH)

    # 5. Evaluation
    print("\n[Step 5/5] --- Final Evaluation Metrics ---")
    metrics = evaluate_predictions(
        all_test_results, 
        gt_labels, 
        plot_roc=True, 
        save_path="results/plots/ae_roc_curve.png"
    )

    for key, value in metrics.items():
        print(f"  {key.capitalize()}: {value:.4f}")
    print("------------------------------------------")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nAn error occurred during testing: {e}")
