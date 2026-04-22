
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Callable, Optional

class VideoLoader:
    """
    A robust loader for the UCSD Ped2 dataset, designed to handle
    video frame sequences for training, testing, and ground truth.
    """

    def __init__(self, dataset_path: str, resize: Tuple[int, int] = (224, 224), grayscale: bool = True):
        """
        Initializes the VideoLoader.

        Args:
            dataset_path (str): Path to the UCSD Ped2 dataset root.
            resize (Tuple[int, int]): Target size for frame resizing.
            grayscale (bool): Whether to convert frames to grayscale.
        """
        self.dataset_path = Path(dataset_path)
        self.resize = resize
        self.grayscale = grayscale

        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset path not found: {self.dataset_path}")

    def _load_sequences_from_dir(
        self, 
        dir_path: Path, 
        file_extension: str, 
        gt_name_map: Optional[Callable[[str], str]] = None
    ) -> List[Tuple[str, List[np.ndarray]]]:
        """
        Private helper to load all frame sequences from a directory.

        Args:
            dir_path (Path): Directory containing sequence folders (e.g., Train, Test).
            file_extension (str): The file extension of the frames (e.g., '.tif', '.bmp').
            gt_name_map (Optional[Callable[[str], str]]): A function to map ground truth
                directory names to their corresponding test sequence names.

        Returns:
            List[Tuple[str, List[np.ndarray]]]: A list of tuples, where each tuple contains
                the sequence name and a list of its frames.
        """
        all_sequences = []
        if not dir_path.exists():
            print(f"Warning: Directory not found, skipping: {dir_path}")
            return all_sequences

        sequence_folders = sorted([d for d in dir_path.iterdir() if d.is_dir()])

        for seq_folder in sequence_folders:
            sequence_name = seq_folder.name
            if gt_name_map:
                sequence_name = gt_name_map(sequence_name)

            frames = []
            frame_files = sorted(seq_folder.glob(f"*{file_extension}"))

            for frame_path in frame_files:
                try:
                    img = cv2.imread(str(frame_path))
                    if img is None:
                        print(f"Warning: Failed to read image {frame_path}")
                        continue

                    if self.grayscale:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    
                    if self.resize:
                        img = cv2.resize(img, self.resize)

                    frames.append(img)
                except Exception as e:
                    print(f"Error processing file {frame_path}: {e}")
            
            if frames:
                all_sequences.append((sequence_name, frames))
            else:
                print(f"Warning: No valid frames found in {seq_folder}")

        return all_sequences

    def load_train_sequences(self) -> List[Tuple[str, List[np.ndarray]]]:
        """
        Loads all training video sequences.

        Returns:
            List[Tuple[str, List[np.ndarray]]]: A list of (sequence_name, frames) tuples.
        """
        train_path = self.dataset_path / "Train"
        return self._load_sequences_from_dir(train_path, '.tif')

    def load_test_sequences(self) -> List[Tuple[str, List[np.ndarray]]]:
        """
        Loads all testing video sequences.

        Returns:
            List[Tuple[str, List[np.ndarray]]]: A list of (sequence_name, frames) tuples.
        """
        test_path = self.dataset_path / "Test"
        return self._load_sequences_from_dir(test_path, '.tif')

    def load_test_gt(self) -> List[Tuple[str, List[np.ndarray]]]:
        """
        Loads the ground truth masks for the testing sequences.

        Returns:
            List[Tuple[str, List[np.ndarray]]]: A list of (sequence_name, frames) tuples,
                with names mapped to match test sequences.
        """
        gt_path = self.dataset_path / "Test_gt"
        # Map 'Test001_gt' to 'Test001' for alignment
        name_map = lambda name: name.replace('_gt', '')
        return self._load_sequences_from_dir(gt_path, '.bmp', gt_name_map=name_map)

# --- Example Usage ---
if __name__ == '__main__':
    # This block demonstrates how to use the updated VideoLoader class.
    # It assumes the dataset is located at 'data/raw/UCSDped2'.
    # To run this, ensure your dataset is structured correctly.

    try:
        loader = VideoLoader("data/raw/UCSDped2")

        print("\nLoading training data...")
        train_data = loader.load_train_sequences()

        print("\nLoading testing data...")
        test_data = loader.load_test_sequences()

        print("\nLoading ground truth data...")
        gt_data = loader.load_test_gt()

        # Convert gt_data to a dictionary for easy lookup
        gt_dict = dict(gt_data)

        print("\n--- Summary ---")
        print(f"Number of training sequences: {len(train_data)}")
        print(f"Number of testing sequences: {len(test_data)}")
        print(f"Number of ground truth sequences: {len(gt_data)}")

        # --- Verification ---
        if test_data and gt_data:
            # Check alignment of the first test sequence
            first_test_name, first_test_frames = test_data[0]
            print(f"\nFirst test sequence: '{first_test_name}' ({len(first_test_frames)} frames)")

            if first_test_name in gt_dict:
                gt_frames = gt_dict[first_test_name]
                print(f"  Matching GT found: '{first_test_name}' ({len(gt_frames)} frames)")
                # Further check: frame counts should ideally match
                if len(first_test_frames) == len(gt_frames):
                    print("  Frame counts match. Alignment is correct.")
                else:
                    print("  Warning: Frame counts do not match!")
            else:
                print(f"  Error: No matching GT found for '{first_test_name}'!")

    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("Please ensure the dataset path is correct and the directory exists.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
