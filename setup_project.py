
import os
from pathlib import Path

# --- Project Configuration ---
PROJECT_NAME = "RealTimeResourceAwareVideoAnomalyDetection"
SRC_MODULES = [
    "data_handling",
    "preprocessing",
    "motion_analysis",
    "feature_extraction",
    "models",
    "inference",
    "visualization",
    "evaluation",
    "utils",
]

# --- Placeholder Files Mapping ---
PLACEHOLDER_FILES = {
    "src/data_handling": ["video_loader.py"],
    "src/preprocessing": ["frame_preprocessor.py"],
    "src/motion_analysis": ["optical_flow.py", "motion_features.py"],
    "src/feature_extraction": ["spatio_temporal_features.py"],
    "src/models": ["base_model.py", "hybrid_learner.py", "lightweight_cnn.py"],
    "src/inference": ["predictor.py"],
    "src/visualization": ["anomaly_visualizer.py", "plot_utils.py"],
    "src/evaluation": ["metrics.py"],
    "src/utils": ["logger.py", "file_utils.py"],
    "scripts": ["train.py", "test.py", "realtime.py"],
    "configs": ["config.yaml"],
    "notebooks": [".gitkeep"],
    "data/raw": [".gitkeep"],
    "data/processed": [".gitkeep"],
    "data/features": [".gitkeep"],
    "results/models": [".gitkeep"],
    "results/logs": [".gitkeep"],
    "results/plots": [".gitkeep"],
}

# --- Main Script ---
def setup_project_structure():
    """
    Creates a clean, modular, and production-ready project structure
    for a research-based Python project.
    """
    project_root = Path.cwd()
    print(f"Initializing project in: {project_root}")

    # --- Create Top-Level Directories ---
    top_level_dirs = [
        "src",
        "configs",
        "data/raw",
        "data/processed",
        "data/features",
        "scripts",
        "notebooks",
        "results/models",
        "results/logs",
        "results/plots",
    ]
    for dir_path in top_level_dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"  Created directory: {dir_path}/")

    # --- Create 'src' Subdirectories and __init__.py Files ---
    src_root = project_root / "src"
    (src_root / "__init__.py").touch(exist_ok=True)

    for module_name in SRC_MODULES:
        module_path = src_root / module_name
        module_path.mkdir(exist_ok=True)
        (module_path / "__init__.py").touch(exist_ok=True)
        print(f"  Created module: src/{module_name}/")

    # --- Create Placeholder Files ---
    for dir_path, files in PLACEHOLDER_FILES.items():
        for file_name in files:
            file_path = project_root / dir_path / file_name
            file_path.touch(exist_ok=True)
            print(f"    Created placeholder file: {file_path}")

    print("\nProject structure setup complete!")
    print("Ready for research and development.")

if __name__ == "__main__":
    setup_project_structure()
