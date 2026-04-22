
import os
import sys
import numpy as np
import joblib
from pathlib import Path
from typing import List

# Ensure the project root is in the Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.data_handling.video_loader import VideoLoader
from src.motion_analysis.optical_flow import MotionAnalyzer
from src.feature_extraction.spatio_temporal_features import FeatureExtractor
from src.models.oc_svm import OneClassSVMModel

# --- Configuration ---
DATASET_PATH = "data/raw/UCSDped2"
MODEL_SAVE_DIR = "results/models"
WARMUP_FRAMES = 10
RESIZE_DIM = (224, 224)
NU_VALUES_TO_TUNE = [0.05, 0.1, 0.15]

def train_single_model(nu: float, all_features: np.ndarray):
    """
    Trains a single One-Class SVM model for a given nu value.

    Args:
        nu (float): The nu parameter for the One-Class SVM.
        all_features (np.ndarray): The complete training dataset.
    """
    print(f"\n--- Training Model for nu = {nu} ---")
    model = OneClassSVMModel(nu=nu)
    model.fit(all_features)

    # Save the trained model
    model_save_path = os.path.join(MODEL_SAVE_DIR, f"ocsvm_nu_{nu}.joblib")
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    joblib.dump(model, model_save_path)
    print(f"  Model saved to: {model_save_path}")

def run_training_experiments():
    """
    Executes the full training pipeline for multiple nu values.
    """
    print("--- Starting Training Pipeline ---")

    # 1. Initialize Components and Load Data (Done once)
    print("\n[Step 1/2] Loading Data and Extracting Features...")
    try:
        loader = VideoLoader(DATASET_PATH, resize=RESIZE_DIM, grayscale=True)
    except FileNotFoundError:
        print(f"Error: Dataset not found at {DATASET_PATH}. Please check the path.")
        return

    analyzer = MotionAnalyzer(warmup_frames=WARMUP_FRAMES)
    extractor = FeatureExtractor(normalize=True)

    train_sequences = loader.load_train_sequences()
    if not train_sequences:
        print("Error: No training sequences found. Aborting.")
        return

    all_features = []
    for seq_name, frames in train_sequences:
        print(f"  Processing sequence: {seq_name}...")
        motion_data = analyzer.process_sequence(frames)
        seq_features = extractor.extract_sequence_features(motion_data)
        all_features.extend(seq_features)
    
    X_train = np.array(all_features, dtype=np.float32)
    print(f"  Feature extraction complete. Total vectors: {X_train.shape[0]}")

    # 2. Run Training for Each Nu Value
    print("\n[Step 2/2] Running Experiments for Different Nu Values...")
    for nu in NU_VALUES_TO_TUNE:
        train_single_model(nu, X_train)

    print("\n--- All Training Experiments Complete ---")

if __name__ == "__main__":
    run_training_experiments()
