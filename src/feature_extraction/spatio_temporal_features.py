
import numpy as np
from typing import List, Dict, Optional, Union

class FeatureExtractor:
    """
    Converts motion analysis data into numerical spatio-temporal feature vectors.
    """

    def __init__(self, normalize: bool = True):
        """
        Initializes the FeatureExtractor.

        Args:
            normalize (bool): Whether to normalize features like area by total image pixels.
        """
        self.normalize = normalize

    def extract_features(
        self, 
        mask: np.ndarray, 
        flow: Optional[np.ndarray], 
        magnitude: Optional[np.ndarray], 
        prev_area: Optional[float] = None
    ) -> np.ndarray:
        """
        Extracts numerical features from a single frame's motion data.

        Args:
            mask (np.ndarray): Binary foreground mask (0 or 255).
            flow (Optional[np.ndarray]): Optical flow (dx, dy) of shape (H, W, 2).
            magnitude (Optional[np.ndarray]): Flow magnitude of shape (H, W).
            prev_area (Optional[float]): Foreground area from the previous frame.

        Returns:
            np.ndarray: A feature vector containing:
                [mean_magnitude, max_magnitude, dir_variance, foreground_area, area_change]
        """
        h, w = mask.shape
        total_pixels = h * w

        # 1. Foreground Area
        # Count non-zero pixels (white pixels)
        current_area = float(np.count_nonzero(mask))
        
        # 2. Area Change
        if prev_area is None:
            area_change = 0.0
        else:
            area_change = current_area - prev_area

        # 3. Motion Magnitude Features
        if magnitude is not None:
            # We only care about motion in the foreground areas
            # Applying mask to magnitude
            fg_magnitude = magnitude[mask > 0]
            
            if fg_magnitude.size > 0:
                mean_mag = np.mean(fg_magnitude)
                max_mag = np.max(fg_magnitude)
            else:
                mean_mag = 0.0
                max_mag = 0.0
        else:
            mean_mag = 0.0
            max_mag = 0.0

        # 4. Direction Variance
        if flow is not None:
            # Extract dx, dy in foreground areas
            fg_dx = flow[..., 0][mask > 0]
            fg_dy = flow[..., 1][mask > 0]
            
            if fg_dx.size > 0:
                # Compute angles in radians [-pi, pi]
                angles = np.arctan2(fg_dy, fg_dx)
                # Variance of directions
                dir_variance = np.var(angles)
            else:
                dir_variance = 0.0
        else:
            dir_variance = 0.0

        # Optional Normalization
        if self.normalize:
            current_area /= total_pixels
            area_change /= total_pixels
            # Magnitudes can be normalized by image diagonal or a fixed scale if known,
            # but for now we keep them as pixel displacements.

        return np.array([
            mean_mag, 
            max_mag, 
            dir_variance, 
            current_area, 
            area_change
        ], dtype=np.float32)

    def extract_sequence_features(self, motion_data: Dict[str, List[np.ndarray]]) -> List[np.ndarray]:
        """
        Extracts features for an entire sequence of motion data.

        Args:
            motion_data (Dict[str, List[np.ndarray]]): Output from MotionAnalyzer containing:
                - 'foreground_masks'
                - 'optical_flow'
                - 'flow_magnitude'

        Returns:
            List[np.ndarray]: A list of feature vectors, one per frame.
        """
        masks = motion_data.get("foreground_masks", [])
        flows = motion_data.get("optical_flow", [])
        magnitudes = motion_data.get("flow_magnitude", [])

        sequence_features = []
        prev_area = None

        # Note: optical_flow and flow_magnitude usually have N-1 elements for N masks.
        # We align them such that feature[i] uses mask[i], flow[i-1], and magnitude[i-1].
        # For the first frame, flow and magnitude are None.

        for i in range(len(masks)):
            mask = masks[i]
            
            # Flow/Magnitude are computed between frame i-1 and i.
            # So for mask[i], we use the flow computed from i-1 to i.
            # (First frame i=0 has no flow)
            flow = flows[i-1] if i > 0 and i-1 < len(flows) else None
            magnitude = magnitudes[i-1] if i > 0 and i-1 < len(magnitudes) else None

            # Extract features
            feat_vec = self.extract_features(mask, flow, magnitude, prev_area=prev_area)
            sequence_features.append(feat_vec)

            # Update prev_area for next iteration
            # (Use raw count before normalization if we want to be consistent in the helper)
            prev_area = float(np.count_nonzero(mask))

        return sequence_features

# --- Example Usage ---
if __name__ == "__main__":
    # Simulate MotionAnalyzer output
    h, w = 224, 224
    num_frames = 10
    
    mock_motion_data = {
        "foreground_masks": [np.zeros((h, w), dtype=np.uint8) for _ in range(num_frames)],
        "optical_flow": [np.random.randn(h, w, 2).astype(np.float32) for _ in range(num_frames - 1)],
        "flow_magnitude": [np.random.rand(h, w).astype(np.float32) for _ in range(num_frames - 1)]
    }

    # Add some "motion" to the mock data
    mock_motion_data["foreground_masks"][5][50:100, 50:100] = 255
    mock_motion_data["flow_magnitude"][4][50:100, 50:100] = 5.5

    extractor = FeatureExtractor(normalize=True)
    features = extractor.extract_sequence_features(mock_motion_data)

    print(f"Extracted features for {len(features)} frames.")
    print(f"Feature vector shape: {features[0].shape}")
    print(f"Sample feature vector (Frame 5): {features[5]}")
    print("\nFeature indices: 0: Mean Mag, 1: Max Mag, 2: Dir Var, 3: Area, 4: Area Change")
