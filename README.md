
# Resource-Constrained Video Anomaly Detection using Motion-Based Hybrid Learning

This project focuses on developing a lightweight, real-time video anomaly detection system using spatio-temporal modeling and hybrid learning approaches.

- **System Nature**: Frame-level processing using a hybrid of classical and deep learning models. This is NOT a true spatio-temporal deep modeling system (e.g., no LSTM or 3D CNN).

## Project Structure

- `src/`: Contains all source code for the project, organized into modular components.
- `data/`: Stores raw, processed, and feature-extracted data.
- `configs/`: Holds configuration files (e.g., `config.yaml`).
- `scripts/`: Includes scripts for training, testing, and real-time inference.
- `notebooks/`: For experimental code and analysis.
- `results/`: Stores output files, including trained models, logs, and plots.

## Setup

1. **Create the project structure**:
   ```bash
   python setup_project.py
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Dataset

We use the **UCSD Ped2 dataset**, a widely used benchmark for video anomaly detection.

- **Type**: Pedestrian surveillance videos
- **Training Data**: Contains only normal activities
- **Testing Data**: Contains both normal and anomalous events
- **Anomalies Include**:
  - Bicycles
  - Vehicles
  - Skateboards
  - Unusual motion patterns

The model is trained in a **semi-supervised manner**, learning only normal patterns and detecting deviations during testing.

## Motion Analysis

The `src/motion_analysis` module is responsible for extracting dynamic information from video sequences, which is critical for identifying temporal anomalies.

### Key Components

- **Background Subtraction (MOG2)**: 
  - **Why MOG2?** It uses a Gaussian Mixture-based Background/Foreground Segmentation algorithm that is robust to varying backgrounds, illumination changes, and camera noise.
  - **Background Warm-up**: The model requires an initial "warm-up" period (10 frames) where it learns the background structure using an automatic learning rate. After this period, the learning rate is set to zero to freeze the model, ensuring that anomalies (which are often persistent moving objects) don't get absorbed into the background model.
  - **Mask Cleaning**: Raw MOG2 masks often contain shadows (marked as grey/127) and noise. We apply binary thresholding to remove these artifacts, resulting in a clean 0/255 mask that clearly identifies moving foreground objects.
- **Optical Flow (Farneback)**:
  - **Why Optical Flow?** It computes the dense displacement field between consecutive frames, providing pixel-level motion vectors (dx, dy).
  - **Motion Magnitude**: Beyond raw vectors, we compute the magnitude of motion using `cv2.cartToPolar`. Magnitude is a crucial feature as it quantifies the "intensity" of movement, making it easier to distinguish between normal walking and anomalous high-speed actions (like running or sudden movements).

### Pipeline Integration

This module fits early in the processing pipeline, typically after data loading and before feature extraction. The extracted motion maps (foreground masks and optical flow) serve as the primary inputs for spatio-temporal modeling.

### Inputs and Outputs

- **Input**: A sequence of video frames (numpy arrays).
- **Output**: 
  - **Foreground Masks**: Binary masks highlighting regions of interest.
  - **Optical Flow Maps**: 2D vector fields representing pixel displacements.

### Design Decisions

- **Modular Design**: The `MotionAnalyzer` class encapsulates all motion-related logic, making it easy to swap or update algorithms (e.g., switching to a different optical flow method).
- **Efficiency**: Uses optimized OpenCV implementations (`MOG2` and `Farneback`) to ensure real-time performance on resource-constrained devices.
- **Temporal Consistency**: Handles the first frame correctly by skipping optical flow computation for the initial entry, ensuring the sequence remains aligned.

## Feature Extraction

The `src/feature_extraction` module converts the raw motion maps into compact numerical feature vectors suitable for machine learning models.

### Spatio-Temporal Features

We extract five key features for each frame to capture its spatio-temporal characteristics:

1.  **Mean Motion Magnitude**: The average speed of all moving pixels in the foreground.
    - **Importance**: Provides a baseline for "normal" movement speed in the scene.
2.  **Max Motion Magnitude**: The maximum speed detected in the foreground.
    - **Importance**: Highly sensitive to sudden, high-speed anomalous actions like running or throwing.
3.  **Direction Variance**: The statistical variance of the motion angles (direction) in the foreground.
    - **Importance**: High variance indicates chaotic or multi-directional movement, which can be an indicator of a struggle or crowd panic.
4.  **Foreground Area**: The total number of moving pixels (normalized by image size).
    - **Importance**: Represents the "size" of the moving object(s). Helps distinguish between small animals/noise and humans/vehicles.
5.  **Area Change**: The difference in foreground area between the current and previous frame.
    - **Importance**: Captures sudden appearances, disappearances, or rapid expansions of moving regions.

### Relation to Anomaly Detection

These features collectively describe the "what" (Area), "how fast" (Magnitude), and "where to" (Direction) of motion. Anomalies are typically characterized by:
- **Speed Anomalies**: Unusually high `Mean/Max Magnitude` (e.g., a person running in a pedestrian zone).
- **Behavioral Anomalies**: High `Direction Variance` or sudden `Area Change`.
- **Structural Anomalies**: Unusually large `Foreground Area` (e.g., a vehicle entering a sidewalk).

### Input and Output Format

- **Input**: A dictionary containing `foreground_masks`, `optical_flow`, and `flow_magnitude` (output from `MotionAnalyzer`).
- **Output**: A list of 5-dimensional feature vectors (one per frame).

## Anomaly Detection Models

The `src/models` module contains the machine learning models used to classify the extracted feature vectors as normal or anomalous.

### One-Class SVM (OC-SVM)

The One-Class SVM is a semi-supervised learning algorithm used for novelty and anomaly detection.

1.  **What is One-Class SVM?**
    Unlike standard SVMs that find a hyperplane separating two classes, OC-SVM learns a decision boundary that encompasses the "normal" data in a high-dimensional feature space. Any data point falling outside this boundary is considered an anomaly.
2.  **Why use it for Anomaly Detection?**
    - **Semi-supervised**: It only requires "normal" data for training, which is ideal for research where anomalous events are rare or undefined.
    - **Robustness**: It is effective in high-dimensional spaces and can handle non-linear boundaries using the RBF (Radial Basis Function) kernel.
3.  **Role of Feature Scaling**:
    SVMs are sensitive to the scale of input features. We use `StandardScaler` to ensure all features (e.g., area and motion magnitude) have a mean of 0 and a variance of 1. This prevents features with larger numerical ranges from dominating the distance calculations.
4.  **Interpretation of Results**:
    - **Prediction = 1**: The sample is within the learned boundary (**Normal**).
    - **Prediction = -1**: The sample is outside the boundary (**Anomaly**).
    - **Anomaly Score**: A continuous value indicating the distance from the decision boundary. Lower (more negative) scores represent higher "anomaly intensity".

### Input and Output Format

- **Input**: A list or numpy array of 5-dimensional feature vectors.
- **Output**: 
  - Discrete labels (1 or -1).
  - Continuous anomaly scores.

### Autoencoder

As an alternative to OC-SVM, we also implement a lightweight Autoencoder using PyTorch.

1.  **What is an Autoencoder?**
    An autoencoder is a neural network trained to reconstruct its input. It consists of an **encoder** that compresses the input into a low-dimensional latent space (a bottleneck) and a **decoder** that reconstructs the original input from this compressed representation.
2.  **Why use it for Anomaly Detection?**
    - **Learns Normal Patterns**: By training exclusively on normal data, the autoencoder learns to be very good at reconstructing "normal" feature vectors.
    - **High Reconstruction Error for Anomalies**: When presented with an anomalous feature vector that differs significantly from the training data, the model will struggle to reconstruct it accurately. This results in a high **reconstruction error** (e.g., Mean Squared Error).
    - **Thresholding**: We can set a threshold on this reconstruction error to classify frames as normal or anomalous. A high error indicates an anomaly.
    - **Percentile-based Thresholding**: A robust way to set this threshold is to use a high percentile (e.g., the 95th) of the reconstruction errors from the *training* data. This assumes that most of the training data is normal and any error higher than this value is a potential anomaly.

### Comparison with One-Class SVM

- **OC-SVM**: The anomaly score is the *signed distance* to the decision boundary. A negative score means the point is outside the boundary (an anomaly).
- **Autoencoder**: The anomaly score is the *reconstruction error*. It is always non-negative, and a higher score means the point is more likely to be an anomaly.

### Input and Output Format

- **Input**: A list or numpy array of 5-dimensional feature vectors.
- **Output**: Per-sample reconstruction error (anomaly score).

## Performance Improvements

To improve detection stability and decision quality, the anomaly detection pipeline includes several optimization techniques.

### Temporal Smoothing

Raw anomaly scores (from both SVM and Autoencoder) can be noisy due to frame-to-frame variations in motion maps or illumination. 

- **Mechanism**: We apply a 1D convolution with a uniform kernel (moving average, window size = 5) to the sequence of anomaly scores.
- **Benefit**: This "temporal smoothing" suppresses isolated false positives (spikes in the error) and ensures that anomalies are only triggered by persistent, temporally consistent events.
- **Implementation**: `src/utils/smoothing.py` provides the `smooth_scores` utility used in the testing pipelines.

### Weighted Hybrid Scoring

While individual models (SVM and AE) are effective, combining their strengths leads to more robust detection. We use a **weighted fusion** approach instead of simple logic gates.

1.  **Normalization**: Since SVM distances and Autoencoder reconstruction errors have different scales and orientations, we first normalize both scores to a standard `[0, 1]` range (where 1 represents a high anomaly likelihood) using Min-Max scaling.
2.  **Weighted Fusion**: The final hybrid score is computed as:
    `Final Score = 0.5 * SVM_Normalized + 0.5 * AE_Normalized`
3.  **Thresholding**: A fixed threshold of `0.25` is applied to the fused score to generate the final prediction.

This approach allows the system to balance the "classical" boundary-based detection of the SVM with the "deep" reconstruction-based detection of the Autoencoder, reducing false alarms while maintaining high recall.

## Visualization Module

To help visually interpret the detection results, we have included an `AnomalyVisualizer` module.

### Features
- **Red Overlay**: Highlights anomalous frames with a semi-transparent red tint.
- **Labeling**: Adds a clear "ANOMALY" text label on detected frames.
- **Real-Time Display**: Shows the processed video stream during testing.
- **Video Output**: Optionally saves the detection results to `results/anomaly_output.avi`.
- **Research Plots**: Generates paper-quality time-series plots for qualitative analysis, including:
    - **Motion Feature Trends**: Evolution of the 5D feature vectors over time.
    - **Model Score Comparison**: Comparing smoothed scores from SVM and Autoencoder.
    - **Hybrid Score with Threshold**: Visualizing the decision boundary on the fused score.
    - **Smoothing Effect**: Justifying the use of temporal smoothing by comparing raw vs. smoothed signals.
    - **Ground Truth vs. Prediction**: Direct temporal comparison of detected anomalies against labels.

This module is primarily used in `scripts/test_hybrid.py` to provide a qualitative assessment of the model's performance beyond numerical metrics. All plots are saved in `results/plots/`.

## Evaluation Metrics

The system performance is evaluated using standard anomaly detection metrics:

- **Accuracy**
- **Precision**
- **Recall**
- **F1-Score**
- **ROC-AUC**

These metrics provide a balanced understanding of detection performance, particularly in imbalanced scenarios where anomalies are rare.

## Experimental Workflow

The `train.py` and `test.py` scripts have been refactored to support hyperparameter tuning and automated evaluation.

### 1. Training Phase

The `scripts/train.py` script will now train a separate One-Class SVM model for each `nu` value defined in `NU_VALUES_TO_TUNE`.

```bash
# This will generate multiple models in results/models/
python scripts/train.py
```

To train the Autoencoder model specifically:

```bash
# This will train the lightweight autoencoder and compute the anomaly threshold
python scripts/train_autoencoder.py
```

To test the Autoencoder model specifically:

```bash
# This will test the autoencoder and print final metrics
python scripts/test_autoencoder.py
```

To run the hybrid testing and comparison:

```bash
# This will combine SVM and Autoencoder predictions and print a comparison table
python scripts/test_hybrid.py
```

### 2. Testing and Evaluation Phase

The `scripts/test.py` script automatically discovers all trained models, runs inference on the test set for each one, and prints a comparative report of the key performance metrics.

```bash
# This will test all models and print a summary
python scripts/test.py
```

### Example Output Report

After running the test script, you will get a clear, concise summary of how the `nu` parameter affects performance:

```text
--- Experiment Results Summary ---
Nu Value |  F1-Score |  ROC-AUC  | Precision |  Recall
---------------------------------------------------------
  0.05   |   0.8160  |   0.9521  |   0.7834  |  0.8512
  0.1    |   0.8250  |   0.9480  |   0.8100  |  0.8405
  0.15   |   0.8190  |   0.9355  |   0.8250  |  0.8130
---------------------------------------------------------
```
