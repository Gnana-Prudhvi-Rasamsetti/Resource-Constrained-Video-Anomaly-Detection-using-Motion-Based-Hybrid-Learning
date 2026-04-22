
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from typing import List, Union
import joblib

# --- Model Architecture ---
class _Autoencoder(nn.Module):
    def __init__(self):
        super(_Autoencoder, self).__init__()
        self.encoder = nn.Sequential(nn.Linear(5, 4), nn.ReLU(), nn.Linear(4, 3))
        self.decoder = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 5))

    def forward(self, x):
        return self.decoder(self.encoder(x))

# --- Model Wrapper ---
class AutoencoderModel:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = _Autoencoder().to(self.device)
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.threshold = None
        self.train_errors = None

    def train_model(self, features: Union[List, np.ndarray], epochs: int = 20, batch_size: int = 32, learning_rate: float = 1e-3):
        X = np.array(features, dtype=np.float32)
        X_scaled = self.scaler.fit_transform(X)
        dataset = TensorDataset(torch.from_numpy(X_scaled).to(self.device))
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        self.model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            for data in dataloader:
                inputs = data[0]
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, inputs)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.6f}")

        self.is_fitted = True
        self.train_errors = self.compute_reconstruction_error(X)
        print("Training complete.")

    def compute_threshold(self, percentile: int = 95):
        if self.train_errors is None:
            raise RuntimeError("Training errors not computed. Must train model first.")
        self.threshold = np.percentile(self.train_errors, percentile)
        print(f"Anomaly threshold set to {self.threshold:.6f} ({percentile}th percentile of training error).")

    def predict(self, features: Union[List, np.ndarray]) -> np.ndarray:
        if self.threshold is None:
            raise RuntimeError("Threshold not computed. Call compute_threshold() first.")
        errors = self.compute_reconstruction_error(features)
        return np.where(errors > self.threshold, -1, 1)

    def reconstruct(self, features: Union[List, np.ndarray]) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model must be trained before calling reconstruct.")
        X_scaled = self.scaler.transform(np.array(features, dtype=np.float32))
        X_tensor = torch.from_numpy(X_scaled).to(self.device)
        self.model.eval()
        with torch.no_grad():
            reconstructed = self.model(X_tensor)
        return reconstructed.cpu().numpy()

    def compute_reconstruction_error(self, features: Union[List, np.ndarray]) -> np.ndarray:
        X = np.array(features, dtype=np.float32)
        X_scaled = self.scaler.transform(X)
        reconstructed = self.reconstruct(features)
        return np.mean((X_scaled - reconstructed)**2, axis=1)

    def save_model(self, path: str):
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted model.")
        state = {
            'model_state_dict': self.model.state_dict(),
            'scaler': self.scaler,
            'threshold': self.threshold
        }
        joblib.dump(state, path)
        print(f"Model saved to {path}")

    def load_model(self, path: str):
        state = joblib.load(path)
        self.model.load_state_dict(state['model_state_dict'])
        self.scaler = state['scaler']
        self.threshold = state['threshold']
        self.is_fitted = True
        self.model.to(self.device)
        print(f"Model loaded from {path}")

# --- Example Usage ---
if __name__ == "__main__":
    np.random.seed(42)
    normal_data = np.random.normal(loc=0.5, scale=0.1, size=(1000, 5))
    ae_model = AutoencoderModel()
    ae_model.train_model(normal_data, epochs=25)
    ae_model.compute_threshold(percentile=95)
    
    model_path = "results/models/autoencoder_model.joblib"
    ae_model.save_model(model_path)
    
    loaded_model = AutoencoderModel()
    loaded_model.load_model(model_path)
    
    test_normal = np.random.normal(loc=0.5, scale=0.1, size=(5, 5))
    test_anomaly = np.random.normal(loc=2.0, scale=0.5, size=(5, 5))
    test_data = np.vstack([test_normal, test_anomaly])
    
    predictions = loaded_model.predict(test_data)
    errors = loaded_model.compute_reconstruction_error(test_data)

    print("\n--- Predictions and Errors ---")
    for i, (pred, error) in enumerate(zip(predictions, errors)):
        data_type = "Normal Sample" if i < 5 else "Anomaly Sample"
        label = "NORMAL" if pred == 1 else "ANOMALY"
        print(f"[{data_type}] Prediction: {label}, Error: {error:.6f}")
