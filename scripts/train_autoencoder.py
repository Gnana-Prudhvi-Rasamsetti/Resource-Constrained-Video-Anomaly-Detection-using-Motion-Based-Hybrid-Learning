
import os
import sys
import numpy as np
from pathlib import Path

# Ensure the project root is in the Python path for modular imports
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.data_handling.video_loader import VideoLoader
from src.motion_analysis.optical_flow import MotionAnalyzer
from src.feature_extraction.spatio_temporal_features import FeatureExtractor
from src.models.autoencoder import AutoencoderModel

# --- Configuration ---
DATASET_PATH = "data/raw/UCSDped2"
MODEL_SAVE_PATH = "results/models/autoencoder_model.joblib"
WARMUP_FRAMES = 10
RESIZE_DIM = (224, 224)
EPOCHS = 25
BATCH_SIZE = 32
PERCENTILE = 90

def main():
    """
    Full training pipeline for the lightweight Autoencoder model.
    """
    print("\n--- Autoencoder Training Pipeline ---")

    # 1. Initialize Components
    print("\n[Step 1/6] Initializing Components...")
    try:
        loader = VideoLoader(DATASET_PATH, resize=RESIZE_DIM, grayscale=True)
    except FileNotFoundError:
        print(f"Error: Dataset not found at {DATASET_PATH}. Please ensure the data exists.")
        return

    analyzer = MotionAnalyzer(warmup_frames=WARMUP_FRAMES)
    extractor = FeatureExtractor(normalize=True)
    ae_model = AutoencoderModel()

    # 2. Load Training Data
    print("\n[Step 2/6] Loading Training Sequences (Normal Data Only)...")
    train_sequences = loader.load_train_sequences()
    print(f"  Loaded {len(train_sequences)} sequences.")

    if not train_sequences:
        print("Error: No training sequences found. Aborting.")
        return

    # 3. Feature Extraction
    print("\n[Step 3/6] Extracting Motion and Spatio-Temporal Features...")
    all_features = []

    for seq_name, frames in train_sequences:
        print(f"  Processing sequence: {seq_name} ({len(frames)} frames)...")
        
        # Reset analyzer for each sequence to handle warm-up correctly
        analyzer.frame_count = 0
        
        # Process frames to get motion data
        motion_data = analyzer.process_sequence(frames)
        
        # Extract numerical feature vectors
        seq_features = extractor.extract_sequence_features(motion_data)
        all_features.extend(seq_features)

    # Convert to numpy array for training
    X_train = np.array(all_features, dtype=np.float32)
    print(f"\n  Extraction complete:")
    print(f"  - Total feature vectors: {X_train.shape[0]}")
    print(f"  - Feature dimension: {X_train.shape[1]}")

    # 4. Train Autoencoder
    print(f"\n[Step 4/6] Training Autoencoder (Epochs={EPOCHS}, Batch Size={BATCH_SIZE})...")
    ae_model.train_model(X_train, epochs=EPOCHS, batch_size=BATCH_SIZE)

    # 5. Compute Anomaly Threshold
    print(f"\n[Step 5/6] Computing Anomaly Threshold (Percentile={PERCENTILE})...")
    ae_model.compute_threshold(percentile=PERCENTILE)
    print(f"  Threshold: {ae_model.threshold:.6f}")

    # 6. Save Model
    print(f"\n[Step 6/6] Saving Model...")
    # Ensure directory exists
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    ae_model.save_model(MODEL_SAVE_PATH)

    print(f"\n--- Autoencoder Training Complete ---")
    print(f"Model saved at: {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nAn error occurred during training: {e}")
