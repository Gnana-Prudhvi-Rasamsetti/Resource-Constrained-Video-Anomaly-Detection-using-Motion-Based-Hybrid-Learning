import cv2
import numpy as np

class AnomalyVisualizer:
    """
    A simple visualization module to highlight anomaly detection results on video frames.
    """
    def __init__(self, overlay_alpha: float = 0.3, color: tuple = (0, 0, 255)):
        """
        Args:
            overlay_alpha (float): Transparency level for the anomaly overlay.
            color (tuple): BGR color for the overlay and text (default is Red).
        """
        self.overlay_alpha = overlay_alpha
        self.color = color

    def overlay_anomaly(self, frame: np.ndarray, is_anomaly: bool) -> np.ndarray:
        """
        Overlays a red tint and label on the frame if an anomaly is detected.

        Args:
            frame (np.ndarray): The original video frame.
            is_anomaly (bool): True if the frame is classified as an anomaly.

        Returns:
            np.ndarray: The processed frame with visualization (if anomaly).
        """
        if not is_anomaly:
            return frame.copy()

        # Ensure frame is in BGR for color overlay if it's grayscale
        vis_frame = frame.copy()
        if len(vis_frame.shape) == 2:
            vis_frame = cv2.cvtColor(vis_frame, cv2.COLOR_GRAY2BGR)

        # 1. Create a red overlay
        overlay = vis_frame.copy()
        cv2.rectangle(overlay, (0, 0), (vis_frame.shape[1], vis_frame.shape[0]), self.color, -1)

        # 2. Apply transparency
        cv2.addWeighted(overlay, self.overlay_alpha, vis_frame, 1 - self.overlay_alpha, 0, vis_frame)

        # 3. Add text label
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(vis_frame, "ANOMALY", (20, 40), font, 1, self.color, 2, cv2.LINE_AA)

        return vis_frame
