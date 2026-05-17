import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class GatedResidualNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, dropout=0.1):
        super().__init__()
        self.lin1 = nn.Linear(input_size, hidden_size)
        self.lin2 = nn.Linear(hidden_size, hidden_size)
        self.proj = nn.Linear(hidden_size, output_size)
        self.gate = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()
        self.res = nn.Linear(input_size, output_size) if input_size != output_size else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(output_size)

    def forward(self, x):
        hidden = torch.relu(self.lin1(x))
        hidden = torch.relu(self.lin2(hidden))
        candidate = self.dropout(self.proj(hidden))
        gate = self.sigmoid(self.gate(hidden))
        return self.norm(self.res(x) + candidate * gate)


class DLForecaster:
    """
    SOTA Deep Learning Score Engine using a Gated Residual Network.
    This acts as a multivariate forecaster. The anomaly score is the prediction error.
    """
    def __init__(self, input_dim, window_size=32, hidden_dim=64, epochs=10, lr=0.001, batch_size=128):
        self.input_dim = input_dim
        self.window_size = window_size
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.mean = np.zeros(input_dim, dtype=np.float32)
        self.std = np.ones(input_dim, dtype=np.float32)
        
        # Simple but powerful GRN-based forecaster
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim * window_size, hidden_dim),
            GatedResidualNetwork(hidden_dim, hidden_dim, input_dim)
        ).to(self.device)
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.criterion = nn.MSELoss()

    def _normalize(self, data):
        return (data.astype(np.float32) - self.mean) / self.std

    def _prepare_data(self, data):
        if len(data) <= self.window_size:
            empty_x = torch.empty((0, self.window_size, self.input_dim), dtype=torch.float32)
            empty_y = torch.empty((0, self.input_dim), dtype=torch.float32)
            return empty_x, empty_y
        X, y = [], []
        for i in range(len(data) - self.window_size):
            X.append(data[i:i+self.window_size])
            y.append(data[i+self.window_size])
        return torch.tensor(np.array(X), dtype=torch.float32), torch.tensor(np.array(y), dtype=torch.float32)

    def fit(self, train_data):
        self.mean = train_data.astype(np.float32).mean(axis=0)
        self.std = train_data.astype(np.float32).std(axis=0)
        self.std = np.where(self.std < 1e-6, 1.0, self.std).astype(np.float32)
        train_data = self._normalize(train_data)
        self.model.train()
        X, y = self._prepare_data(train_data)
        if len(X) == 0:
            return
        dataset = TensorDataset(X, y)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        for epoch in range(self.epochs):
            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                self.optimizer.zero_grad()
                output = self.model(batch_x)
                loss = self.criterion(output, batch_y)
                loss.backward()
                self.optimizer.step()

    def get_scores(self, test_data):
        self.model.eval()
        test_data = self._normalize(test_data)
        X, _ = self._prepare_data(test_data)
        if len(X) == 0:
            return np.zeros(len(test_data), dtype=float)
        loader = DataLoader(TensorDataset(X), batch_size=self.batch_size, shuffle=False)
        batches = []

        with torch.no_grad():
            for (batch_x,) in loader:
                batches.append(self.model(batch_x.to(self.device)).cpu().numpy())

        predictions = np.vstack(batches)
        
        actual = test_data[self.window_size:]
        # Calculate multivariate squared error per timestep
        errors = np.mean((predictions - actual)**2, axis=1)
        
        # Pad with zeros for the initial window
        full_scores = np.zeros(len(test_data))
        full_scores[self.window_size:] = errors
        return full_scores
