import torch
import torch.nn as nn
import mlflow
import numpy as np
from loguru import logger


class PlayerSequenceModel(nn.Module):
    """LSTM sequence model for predicting player movement patterns"""
    def __init__(self, input_size: int = 2, hidden_size: int = 64,
                 num_layers: int = 2, output_size: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc   = nn.Linear(hidden_size, output_size)
        logger.info(f"PlayerSequenceModel initialized — hidden: {hidden_size}, layers: {num_layers}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out[:, -1, :])


class SequenceTrainer:
    """Trains and tracks sequence models with MLflow"""
    def __init__(self, model: PlayerSequenceModel, lr: float = 0.001):
        self.model     = model
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        logger.info("SequenceTrainer initialized")

    def train_step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        self.model.train()
        self.optimizer.zero_grad()
        output = self.model(x)
        loss   = self.criterion(output, y)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def predict(self, sequence: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            x   = torch.FloatTensor(sequence).unsqueeze(0)
            out = self.model(x)
        return out.numpy()[0]

    def save(self, path: str):
        torch.save(self.model.state_dict(), path)
        logger.info(f"Model saved to {path}")

    def load(self, path: str):
        self.model.load_state_dict(torch.load(path))
        logger.info(f"Model loaded from {path}")


class PlayerStatsModel(nn.Module):
    """LSTM model for predicting next-game player stats with dropout for confidence estimation"""
    def __init__(self, input_size: int = 3, hidden_size: int = 128,
                 num_layers: int = 2, output_size: int = 3, dropout: float = 0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.lstm    = nn.LSTM(input_size, hidden_size, num_layers,
                               batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        out, _ = self.lstm(x, (h0, c0))
        out = self.dropout(out[:, -1, :])
        return self.fc(out)


class PlayerStatsPredictor:
    """
    Predicts next-game stats (points, assists, rebounds) from historical sequences.
    Uses MC Dropout to estimate confidence intervals.
    Logs experiments with MLflow.
    """
    STAT_LABELS = ["points", "assists", "rebounds"]

    def __init__(self, hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.2):
        self.model = PlayerStatsModel(
            input_size=3, hidden_size=hidden_size,
            num_layers=num_layers, output_size=3, dropout=dropout
        )
        self.dropout     = dropout
        self.optimizer   = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion   = nn.MSELoss()
        logger.info("PlayerStatsPredictor initialized")

    def _to_tensor(self, history: list[dict]) -> torch.Tensor:
        arr = np.array(
            [[g["points"], g["assists"], g["rebounds"]] for g in history],
            dtype=np.float32,
        )
        return torch.FloatTensor(arr).unsqueeze(0)

    def predict_with_confidence(self, history: list[dict], n_samples: int = 50) -> dict:
        """
        Run MC Dropout inference to get mean prediction + confidence intervals.
        Keeps dropout active during inference for uncertainty estimation.
        """
        self.model.train()  # keep dropout active
        x = self._to_tensor(history)

        samples = []
        with torch.no_grad():
            for _ in range(n_samples):
                out = self.model(x)
                samples.append(out.numpy()[0])

        samples = np.array(samples)
        mean    = samples.mean(axis=0)
        std     = samples.std(axis=0)

        result = {}
        for i, label in enumerate(self.STAT_LABELS):
            result[label] = {
                "predicted": round(float(mean[i]), 1),
                "lower":     round(float(mean[i] - 1.96 * std[i]), 1),
                "upper":     round(float(mean[i] + 1.96 * std[i]), 1),
                "confidence": round(float(1 - std[i] / (abs(mean[i]) + 1e-6)), 3),
            }

        return result

    def train(self, sequences: list[list[dict]], epochs: int = 20):
        """Train on a list of game sequences and log to MLflow."""
        with mlflow.start_run(run_name="player_stats_training"):
            mlflow.log_params({
                "hidden_size": self.model.hidden_size,
                "num_layers":  self.model.num_layers,
                "dropout":     self.dropout,
                "epochs":      epochs,
            })

            self.model.train()
            for epoch in range(epochs):
                total_loss = 0.0
                for seq in sequences:
                    if len(seq) < 2:
                        continue
                    x = self._to_tensor(seq[:-1])
                    y = torch.FloatTensor(
                        [[seq[-1]["points"], seq[-1]["assists"], seq[-1]["rebounds"]]]
                    )
                    self.optimizer.zero_grad()
                    loss = self.criterion(self.model(x), y)
                    loss.backward()
                    self.optimizer.step()
                    total_loss += loss.item()

                avg_loss = total_loss / max(len(sequences), 1)
                mlflow.log_metric("loss", avg_loss, step=epoch)
                logger.info(f"Epoch {epoch+1}/{epochs} — loss: {avg_loss:.4f}")

            mlflow.pytorch.log_model(self.model, "player_stats_model")
            logger.info("Training complete, model logged to MLflow")