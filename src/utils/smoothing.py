
import numpy as np

def smooth_scores(scores: np.ndarray, window_size: int = 5) -> np.ndarray:
    """
    Applies temporal smoothing to a 1D array of scores using a moving average.

    Args:
        scores (np.ndarray): The 1D array of scores to smooth.
        window_size (int): The size of the moving average window.

    Returns:
        np.ndarray: The temporally smoothed scores.
    """
    if len(scores) < window_size:
        return scores
        
    kernel = np.ones(window_size) / window_size
    # mode='same' ensures the output has the same length as the input
    return np.convolve(scores, kernel, mode='same')
