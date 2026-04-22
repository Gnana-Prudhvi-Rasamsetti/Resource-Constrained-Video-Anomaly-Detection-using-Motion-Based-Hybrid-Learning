
import os
import sys
import numpy as np
import joblib
from pathlib import Path
import glob

# Ensure the project root is in the Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.data_handling.video_loader import VideoLoader
from src.motion_analysis.optical_flow import MotionAnalyzer
from src.feature_extraction.spatio_temporal_features import FeatureExtractor
from src.models.oc_svm import OneClassSVMModel
from src.evaluation.metrics import evaluate_predictions, masks_to_frame_labels

# --- Configuration ---
DATASET_PATH = "data/raw/UCSDped2"
MODEL_DIR = "results/models"
WARMUP_FRAMES = 10
RESIZE_DIM = (224, 224)

def test_single_model(model_path: str, test_sequences: list, gt_labels: dict) -> dict:
    """
    Tests a single trained model and returns its evaluation metrics.
    """
    print(f"\n--- Testing Model: {os.path.basename(model_path)} ---")
    model = joblib.load(model_path)

    analyzer = MotionAnalyzer(warmup_frames=WARMUP_FRAMES)
    extractor = FeatureExtractor(normalize=True)
    
    all_test_results = {}
    for seq_name, frames in test_sequences:
        analyzer.frame_count = 0
        motion_data = analyzer.process_sequence(frames)
        seq_features = extractor.extract_sequence_features(motion_data)
        X_test = np.array(seq_features, dtype=np.float32)
        
        predictions = model.predict(X_test)
        scores = model.score_samples(X_test)
        
        all_test_results[seq_name] = {"predictions": predictions, "scores": scores}

    # Evaluate the results for this model
    metrics = evaluate_predictions(all_test_results, gt_labels, plot_roc=False)
    return metrics

def run_testing_experiments():
    """
    Finds all trained models, runs testing, and prints a comparative report.
    """
    print("--- Starting Testing & Evaluation Pipeline ---")

    # 1. Find all trained models
    model_paths = glob.glob(f"{MODEL_DIR}/ocsvm_nu_*.joblib")
    if not model_paths:
        print(f"Error: No models found in {MODEL_DIR}. Please run train.py first.")
        return

    # 2. Load test data and ground truth (once)
    print("\n[Step 1/3] Loading Test Data and Ground Truth...")
    try:
        loader = VideoLoader(DATASET_PATH, resize=RESIZE_DIM, grayscale=True)
        test_sequences = loader.load_test_sequences()
        gt_sequences = loader.load_test_gt()
        gt_labels = {name: masks_to_frame_labels(masks) for name, masks in gt_sequences}
        print(f"  Loaded {len(test_sequences)} test sequences and {len(gt_labels)} GT labels.")
    except FileNotFoundError:
        print(f"Error: Dataset not found at {DATASET_PATH}.")
        return

    # 3. Run testing for each model
    print("\n[Step 2/3] Running Inference and Evaluation for Each Model...")
    experiment_results = {}
    for model_path in sorted(model_paths):
        nu_value = float(os.path.basename(model_path).split('_')[-1].replace('.joblib', ''))
        metrics = test_single_model(model_path, test_sequences, gt_labels)
        experiment_results[nu_value] = metrics

    # 4. Print Comparative Report
    print("\n[Step 3/3] --- Experiment Results Summary ---")
    print("Nu Value |  F1-Score |  ROC-AUC  | Precision |  Recall")
    print("---------------------------------------------------------")
    for nu, metrics in sorted(experiment_results.items()):
        print(
            f"  {nu:<6} |   {metrics['f1']:.4f}  |   {metrics['roc_auc']:.4f}  |   {metrics['precision']:.4f}  |  {metrics['recall']:.4f}"
        )
    print("---------------------------------------------------------")

if __name__ == "__main__":
    run_testing_experiments()
