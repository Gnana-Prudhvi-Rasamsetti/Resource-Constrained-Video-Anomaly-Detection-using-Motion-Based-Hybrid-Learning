
import cv2
import numpy as np
from typing import List, Dict, Optional

class MotionAnalyzer:
    """
    Extracts motion information from video frame sequences using Background Subtraction (MOG2)
    and Optical Flow (Farneback).
    """

    def __init__(self, history: int = 500, var_threshold: int = 16, detect_shadows: bool = True, warmup_frames: int = 10):
        """
        Initializes the MotionAnalyzer with the MOG2 background subtractor.

        Args:
            history (int): Length of the history.
            var_threshold (int): Threshold on the squared Mahalanobis distance.
            detect_shadows (bool): If True, the algorithm will detect and mark shadows.
            warmup_frames (int): Number of initial frames for background model warm-up.
        """
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history, 
            varThreshold=var_threshold, 
            detectShadows=detect_shadows
        )
        self.warmup_frames = warmup_frames
        self.frame_count = 0

    def get_foreground_mask(self, frame: np.ndarray, learning_rate: float = -1.0) -> np.ndarray:
        """
        Computes and cleans the foreground mask using MOG2 background subtraction.

        Args:
            frame (np.ndarray): Input image frame (Grayscale).
            learning_rate (float): Learning rate for MOG2 (-1 for auto, 0 for no learning).

        Returns:
            np.ndarray: Cleaned binary foreground mask (0 or 255).
        """
        # Compute raw mask
        mask = self.bg_subtractor.apply(frame, learningRate=learning_rate)

        # Clean mask: MOG2 marks shadows as 127. 
        # We perform thresholding to remove shadows and ensure binary output (0 or 255).
        _, cleaned_mask = cv2.threshold(mask, 250, 255, cv2.THRESH_BINARY)
        
        return cleaned_mask

    def compute_optical_flow(self, prev_frame: np.ndarray, curr_frame: np.ndarray) -> np.ndarray:
        """
        Computes dense optical flow using the Farneback method.

        Args:
            prev_frame (np.ndarray): Previous frame (Grayscale).
            curr_frame (np.ndarray): Current frame (Grayscale).

        Returns:
            np.ndarray: Optical flow array of shape (H, W, 2) containing (dx, dy).
        """
        # Parameters for Farneback Optical Flow
        flow = cv2.calcOpticalFlowFarneback(
            prev_frame, 
            curr_frame, 
            None, 
            pyr_scale=0.5, 
            levels=3, 
            winsize=15, 
            iterations=3, 
            poly_n=5, 
            poly_sigma=1.2, 
            flags=0
        )
        return flow

    def process_sequence(self, frames: List[np.ndarray]) -> Dict[str, List[np.ndarray]]:
        """
        Processes a sequence of frames to extract foreground masks, optical flow, and magnitude.

        Args:
            frames (List[np.ndarray]): List of image frames (numpy arrays).

        Returns:
            Dict[str, List[np.ndarray]]: Dictionary containing:
                                         - 'foreground_masks': binary masks
                                         - 'optical_flow': raw flow vectors (dx, dy)
                                         - 'flow_magnitude': magnitude of the flow
        """
        self.frame_count = 0   # ✅ Reset for each sequence
        results = {
            "foreground_masks": [],
            "optical_flow": [],
            "flow_magnitude": []
        }

        if not frames:
            return results

        prev_gray = None

        for frame in frames:
            # 0. Avoid redundant grayscale conversions
            curr_gray = frame if len(frame.shape) == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # 1. Background Subtraction with Warm-up Handling
            # Use automatic learning during warm-up, then freeze the background model.
            lr = -1.0 if self.frame_count < self.warmup_frames else 0.0
            mask = self.get_foreground_mask(curr_gray, learning_rate=lr)
            results["foreground_masks"].append(mask)
            self.frame_count += 1

            # 2. Optical Flow and Magnitude
            if prev_gray is not None:
                # Raw flow (dx, dy)
                flow = self.compute_optical_flow(prev_gray, curr_gray)
                results["optical_flow"].append(flow)

                # Compute magnitude using cartToPolar
                magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                results["flow_magnitude"].append(magnitude)

            prev_gray = curr_gray

        return results

# --- Example Usage ---
if __name__ == "__main__":
    # Create a dummy sequence of 15 frames (grayscale) to see warm-up effect
    dummy_frames = [np.random.randint(0, 255, (224, 224), dtype=np.uint8) for _ in range(15)]

    analyzer = MotionAnalyzer(warmup_frames=5)
    motion_data = analyzer.process_sequence(dummy_frames)

    print(f"Processed {len(dummy_frames)} frames.")
    print(f"Foreground masks: {len(motion_data['foreground_masks'])}")
    print(f"Optical flow maps: {len(motion_data['optical_flow'])}")
    print(f"Flow magnitude maps: {len(motion_data['flow_magnitude'])}")

    if motion_data['flow_magnitude']:
        print(f"Magnitude map shape: {motion_data['flow_magnitude'][0].shape}")
        print(f"Max magnitude in first map: {np.max(motion_data['flow_magnitude'][0])}")
