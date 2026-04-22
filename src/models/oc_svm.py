
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from typing import List, Union, Optional

class OneClassSVMModel:
    """
    A One-Class SVM model for anomaly detection.
    
    This model is designed to be trained on normal data only. During testing,
    it identifies samples that deviate significantly from the learned distribution
    as anomalies.
    """

    def __init__(self, kernel: str = 'rbf', nu: float = 0.05, gamma: Union[str, float] = 'scale'):
        """
        Initializes the OneClassSVMModel.

        Args:
            kernel (str): Specifies the kernel type to be used in the algorithm.
            nu (float): An upper bound on the fraction of training errors and a lower 
                        bound of the fraction of support vectors. Should be in (0, 1].
            gamma (Union[str, float]): Kernel coefficient for 'rbf', 'poly' and 'sigmoid'.
        """
        self.model = OneClassSVM(kernel=kernel, nu=nu, gamma=gamma)
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit(self, features: Union[List[np.ndarray], np.ndarray]):
        """
        Trains the model on normal data.

        Args:
            features (Union[List[np.ndarray], np.ndarray]): Training feature vectors.
        """
        X = np.array(features)
        
        # 1. Fit and apply scaler on training data
        X_scaled = self.scaler.fit_transform(X)
        
        # 2. Fit the One-Class SVM model
        self.model.fit(X_scaled)
        self.is_fitted = True
        
        print(f"Model fitted successfully on {X.shape[0]} samples.")

    def predict(self, features: Union[List[np.ndarray], np.ndarray]) -> np.ndarray:
        """
        Predicts whether samples are normal or anomalies.

        Args:
            features (Union[List[np.ndarray], np.ndarray]): Test feature vectors.

        Returns:
            np.ndarray: Array of predictions (1 for normal, -1 for anomaly).
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling predict.")

        X = np.array(features)
        
        # Apply the same scaling as during training
        X_scaled = self.scaler.transform(X)
        
        # Return predictions: 1 for normal, -1 for anomaly
        return self.model.predict(X_scaled)

    def score_samples(self, features: Union[List[np.ndarray], np.ndarray]) -> np.ndarray:
        """
        Computes anomaly scores for the given samples.

        Args:
            features (Union[List[np.ndarray], np.ndarray]): Test feature vectors.

        Returns:
            np.ndarray: Array of anomaly scores (higher values are "more normal").
                        Use negative values to represent "anomaly intensity".
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling score_samples.")

        X = np.array(features)
        
        # Apply scaling
        X_scaled = self.scaler.transform(X)
        
        # score_samples returns the raw decision function values.
        # Higher values mean the sample is "inside" the learned boundary (normal).
        return self.model.score_samples(X_scaled)

# --- Example Usage ---
if __name__ == "__main__":
    # 1. Generate dummy "normal" training data (100 samples, 5 features)
    # Features: [mean_mag, max_mag, dir_var, area, area_change]
    np.random.seed(42)
    normal_data = np.random.normal(loc=0.5, scale=0.1, size=(100, 5))

    # 2. Initialize and train the model
    ocsvm = OneClassSVMModel(nu=0.1)
    ocsvm.fit(normal_data)

    # 3. Generate test data: some normal, some anomalies
    test_normal = np.random.normal(loc=0.5, scale=0.1, size=(5, 5))
    test_anomaly = np.random.normal(loc=2.0, scale=0.5, size=(5, 5)) # Clearly different
    test_data = np.vstack([test_normal, test_anomaly])

    # 4. Predict
    predictions = ocsvm.predict(test_data)
    scores = ocsvm.score_samples(test_data)

    print("\nTest Results:")
    for i, (pred, score) in enumerate(zip(predictions, scores)):
        label = "NORMAL" if pred == 1 else "ANOMALY"
        data_type = "Normal Sample" if i < 5 else "Anomaly Sample"
        print(f"[{data_type}] Prediction: {label} (Score: {score:.4f})")
