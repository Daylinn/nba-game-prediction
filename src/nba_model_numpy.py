"""
NBA Game Prediction - Neural Network from Scratch
==================================================

Implements a feedforward neural network for NBA game prediction using only
NumPy. Features Adam optimizer, dropout regularization, and L2 weight decay.

Author: Daylin Hart
Date: January 2026
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from typing import Tuple, List

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class NeuralNetwork:
    """
    Feedforward neural network implemented from scratch.

    Architecture:
        Input -> Dense(64) -> ReLU -> Dropout -> Dense(32) -> ReLU -> Dropout -> Dense(1) -> Sigmoid

    Supports Adam optimizer and L2 regularization.
    """

    def __init__(self, input_dim: int, learning_rate: float = 0.001,
                 dropout_rate: float = 0.3, l2_lambda: float = 1e-4):
        """
        Initialize network with random weights.

        Args:
            input_dim: Number of input features
            learning_rate: Learning rate for Adam optimizer
            dropout_rate: Dropout probability during training (0 = no dropout)
            l2_lambda: L2 regularization strength (0 = no regularization)
        """
        self.lr = learning_rate
        self.dropout_rate = dropout_rate
        self.l2_lambda = l2_lambda
        self.training = True

        # Initialize weights (He initialization)
        self.W1 = np.random.randn(input_dim, 64) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros((1, 64))

        self.W2 = np.random.randn(64, 32) * np.sqrt(2.0 / 64)
        self.b2 = np.zeros((1, 32))

        self.W3 = np.random.randn(32, 1) * np.sqrt(2.0 / 32)
        self.b3 = np.zeros((1, 1))

        # Adam optimizer state
        self._init_adam()

    def _init_adam(self):
        """Initialize Adam optimizer moment estimates."""
        self.t = 0  # timestep
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8

        # First moment (mean) and second moment (variance) for each parameter
        self.m = {}
        self.v = {}
        for name in ['W1', 'b1', 'W2', 'b2', 'W3', 'b3']:
            param = getattr(self, name)
            self.m[name] = np.zeros_like(param)
            self.v[name] = np.zeros_like(param)

    def _adam_update(self, name: str, grad: np.ndarray):
        """Apply Adam optimizer update to a parameter."""
        param = getattr(self, name)

        # Add L2 gradient contribution for weight matrices (not biases)
        if name.startswith('W'):
            grad = grad + self.l2_lambda * param

        self.m[name] = self.beta1 * self.m[name] + (1 - self.beta1) * grad
        self.v[name] = self.beta2 * self.v[name] + (1 - self.beta2) * (grad ** 2)

        # Bias-corrected estimates
        m_hat = self.m[name] / (1 - self.beta1 ** self.t)
        v_hat = self.v[name] / (1 - self.beta2 ** self.t)

        setattr(self, name, param - self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon))

    @staticmethod
    def relu(x):
        """ReLU activation."""
        return np.maximum(0, x)

    @staticmethod
    def relu_derivative(x):
        """Derivative of ReLU."""
        return (x > 0).astype(float)

    @staticmethod
    def sigmoid(x):
        """Sigmoid activation."""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def _apply_dropout(self, a):
        """Apply inverted dropout during training."""
        if self.training and self.dropout_rate > 0:
            mask = (np.random.rand(*a.shape) > self.dropout_rate).astype(float)
            return a * mask / (1 - self.dropout_rate), mask
        return a, np.ones_like(a)

    def forward(self, X):
        """
        Forward pass.

        Args:
            X: Input features (n_samples, n_features)

        Returns:
            predictions: Output probabilities (n_samples, 1)
        """
        # Layer 1
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self.relu(self.z1)
        self.a1_drop, self.mask1 = self._apply_dropout(self.a1)

        # Layer 2
        self.z2 = self.a1_drop @ self.W2 + self.b2
        self.a2 = self.relu(self.z2)
        self.a2_drop, self.mask2 = self._apply_dropout(self.a2)

        # Output layer
        self.z3 = self.a2_drop @ self.W3 + self.b3
        self.a3 = self.sigmoid(self.z3)

        return self.a3

    def backward(self, X, y, y_pred):
        """
        Backward pass (backpropagation) with Adam updates.

        Args:
            X: Input features
            y: True labels
            y_pred: Predicted probabilities
        """
        m = X.shape[0]
        self.t += 1

        # Output layer gradients
        dz3 = y_pred - y
        dW3 = (self.a2_drop.T @ dz3) / m
        db3 = np.sum(dz3, axis=0, keepdims=True) / m

        # Layer 2 gradients (apply dropout mask)
        da2 = dz3 @ self.W3.T
        da2 = da2 * self.mask2 / (1 - self.dropout_rate) if self.dropout_rate > 0 else da2
        dz2 = da2 * self.relu_derivative(self.z2)
        dW2 = (self.a1_drop.T @ dz2) / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m

        # Layer 1 gradients (apply dropout mask)
        da1 = dz2 @ self.W2.T
        da1 = da1 * self.mask1 / (1 - self.dropout_rate) if self.dropout_rate > 0 else da1
        dz1 = da1 * self.relu_derivative(self.z1)
        dW1 = (X.T @ dz1) / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m

        # Adam updates
        for name, grad in [('W3', dW3), ('b3', db3),
                           ('W2', dW2), ('b2', db2),
                           ('W1', dW1), ('b1', db1)]:
            self._adam_update(name, grad)

    def train_step(self, X, y):
        """Single training step."""
        self.training = True
        y_pred = self.forward(X)
        self.backward(X, y, y_pred)

        # Calculate loss (binary cross-entropy + L2 penalty)
        bce = -np.mean(y * np.log(y_pred + 1e-8) + (1 - y) * np.log(1 - y_pred + 1e-8))
        l2_penalty = (self.l2_lambda / 2) * (
            np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2) + np.sum(self.W3 ** 2)
        )
        loss = bce + l2_penalty

        predictions = (y_pred > 0.5).astype(int)
        accuracy = np.mean(predictions == y)

        return loss, accuracy

    def predict(self, X):
        """Make predictions (inference mode, no dropout)."""
        self.training = False
        return self.forward(X)


def binary_cross_entropy(y_true, y_pred):
    """Compute binary cross-entropy loss."""
    return -np.mean(
        y_true * np.log(y_pred + 1e-8) +
        (1 - y_true) * np.log(1 - y_pred + 1e-8)
    )


class NBAModelTrainer:
    """Training pipeline for NBA game prediction."""

    def __init__(self, data_path: str, learning_rate: float = 0.001,
                 dropout_rate: float = 0.3, l2_lambda: float = 1e-4,
                 seed: int = 42):
        """
        Initialize trainer.

        Args:
            data_path: Path to features CSV
            learning_rate: Learning rate for Adam optimizer
            dropout_rate: Dropout probability
            l2_lambda: L2 regularization strength
            seed: Random seed for reproducibility
        """
        self.seed = seed
        self.learning_rate = learning_rate
        self.dropout_rate = dropout_rate
        self.l2_lambda = l2_lambda
        np.random.seed(seed)

        logger.info("="*60)
        logger.info("NBA GAME PREDICTION MODEL - TRAINING PIPELINE")
        logger.info("="*60)

        # Load data
        logger.info("\n[1/5] Loading data...")
        try:
            self.df = pd.read_csv(data_path)
        except FileNotFoundError:
            logger.error(f"Features file not found: {data_path}")
            logger.error("Run nba_prediction_features.py first to generate features.")
            raise
        logger.info(f"   ✓ Loaded {len(self.df)} games")

        # Prepare features
        logger.info("\n[2/5] Preparing features...")
        self.prepare_features()

        # Split data
        logger.info("\n[3/5] Splitting data (chronological)...")
        self.split_data()

        # Initialize model
        logger.info("\n[4/5] Initializing model...")
        self.model = NeuralNetwork(
            input_dim=self.X_train_scaled.shape[1],
            learning_rate=learning_rate,
            dropout_rate=dropout_rate,
            l2_lambda=l2_lambda,
        )
        logger.info(f"   ✓ Model initialized with {self.X_train_scaled.shape[1]} input features")
        logger.info(f"   ✓ Adam optimizer, dropout={dropout_rate}, L2={l2_lambda}")

        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }

    def prepare_features(self):
        """Select and prepare features."""
        feature_cols = [
            'rest_days', 'is_back_to_back', 'is_4in6', 'travel_miles',
            'home', 'days_since_season_start', 'rolling_win_pct_5',
            'rolling_off_rating_5', 'opp_rolling_win_pct_5',
            'opp_rolling_off_rating_5', 'opp_rest_days',
            'opp_is_back_to_back', 'rest_advantage', 'month',
            'day_of_week', 'season'
        ]

        available_features = [col for col in feature_cols if col in self.df.columns]

        self.feature_cols = available_features
        self.X = self.df[available_features].values
        self.y = self.df['win'].values.reshape(-1, 1)

        logger.info(f"   ✓ Using {len(available_features)} features")

    def standardize(self, X, fit=False):
        """Standardize features (zero mean, unit variance)."""
        if fit:
            self.mean = np.mean(X, axis=0)
            self.std = np.std(X, axis=0) + 1e-8
        return (X - self.mean) / self.std

    def split_data(self, train_ratio=0.7, val_ratio=0.15):
        """Split data chronologically into train/val/test sets.

        Uses temporal ordering to prevent future data from leaking into training.
        """
        # Sort by date if available, otherwise use row order (already chronological
        # from feature engineering pipeline which sorts by team+gamedate)
        if 'gamedate' in self.df.columns:
            sort_idx = self.df['gamedate'].argsort().values
            self.X = self.X[sort_idx]
            self.y = self.y[sort_idx]

        n = len(self.X)
        train_size = int(n * train_ratio)
        val_size = int(n * val_ratio)

        self.X_train = self.X[:train_size]
        self.y_train = self.y[:train_size]
        self.X_val = self.X[train_size:train_size + val_size]
        self.y_val = self.y[train_size:train_size + val_size]
        self.X_test = self.X[train_size + val_size:]
        self.y_test = self.y[train_size + val_size:]

        # Standardize (fit only on training data)
        self.X_train_scaled = self.standardize(self.X_train, fit=True)
        self.X_val_scaled = self.standardize(self.X_val)
        self.X_test_scaled = self.standardize(self.X_test)

        logger.info(f"   ✓ Train: {len(self.X_train)} | Val: {len(self.X_val)} | Test: {len(self.X_test)}")

    def train(self, epochs=100, batch_size=64, patience=15):
        """
        Train model with mini-batch Adam and early stopping.

        Args:
            epochs: Maximum number of epochs
            batch_size: Mini-batch size
            patience: Early stopping patience
        """
        logger.info("\n[5/5] Training model...")
        logger.info(f"   Parameters: {epochs} epochs, batch_size={batch_size}, patience={patience}\n")

        best_val_loss = float('inf')
        patience_counter = 0
        n_batches = len(self.X_train_scaled) // batch_size
        self.epochs_trained = 0

        for epoch in range(epochs):
            # Shuffle training data
            indices = np.random.permutation(len(self.X_train_scaled))
            X_shuffled = self.X_train_scaled[indices]
            y_shuffled = self.y_train[indices]

            # Mini-batch training
            epoch_losses = []
            epoch_accs = []

            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = start_idx + batch_size

                X_batch = X_shuffled[start_idx:end_idx]
                y_batch = y_shuffled[start_idx:end_idx]

                loss, acc = self.model.train_step(X_batch, y_batch)
                epoch_losses.append(loss)
                epoch_accs.append(acc)

            train_loss = np.mean(epoch_losses)
            train_acc = np.mean(epoch_accs)

            # Validation (inference mode — no dropout)
            val_pred = self.model.predict(self.X_val_scaled)
            val_loss = binary_cross_entropy(self.y_val, val_pred)
            val_acc = np.mean((val_pred > 0.5) == self.y_val)

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)

            # Print progress
            if (epoch + 1) % 10 == 0:
                logger.info(f"   Epoch {epoch+1:3d}/{epochs}: "
                      f"Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f} | "
                      f"Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.best_weights = self._save_weights()
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"\n   ✓ Early stopping at epoch {epoch+1}")
                    self._load_weights(self.best_weights)
                    break

            self.epochs_trained = epoch + 1

        logger.info(f"   ✓ Training complete. Best val loss: {best_val_loss:.4f}")
        self.best_val_loss = best_val_loss

    def _save_weights(self):
        """Save model weights (internal copy)."""
        return {
            'W1': self.model.W1.copy(),
            'b1': self.model.b1.copy(),
            'W2': self.model.W2.copy(),
            'b2': self.model.b2.copy(),
            'W3': self.model.W3.copy(),
            'b3': self.model.b3.copy()
        }

    def _load_weights(self, weights):
        """Load model weights (internal restore)."""
        self.model.W1 = weights['W1']
        self.model.b1 = weights['b1']
        self.model.W2 = weights['W2']
        self.model.b2 = weights['b2']
        self.model.W3 = weights['W3']
        self.model.b3 = weights['b3']

    def evaluate(self):
        """Evaluate on test set."""
        logger.info("\n" + "="*60)
        logger.info("TEST SET EVALUATION")
        logger.info("="*60)

        test_pred = self.model.predict(self.X_test_scaled)
        test_predictions = (test_pred > 0.5).astype(int)

        accuracy = np.mean(test_predictions == self.y_test)

        # Calculate confusion matrix
        tp = np.sum((test_predictions == 1) & (self.y_test == 1))
        tn = np.sum((test_predictions == 0) & (self.y_test == 0))
        fp = np.sum((test_predictions == 1) & (self.y_test == 0))
        fn = np.sum((test_predictions == 0) & (self.y_test == 1))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        logger.info(f"\nAccuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        logger.info(f"Precision: {precision:.4f}")
        logger.info(f"Recall:    {recall:.4f}")
        logger.info(f"F1 Score:  {f1:.4f}")
        logger.info(f"\nConfusion Matrix:")
        logger.info(f"   True Negatives:  {tn}")
        logger.info(f"   False Positives: {fp}")
        logger.info(f"   False Negatives: {fn}")
        logger.info(f"   True Positives:  {tp}")

        self.test_accuracy = accuracy
        return accuracy

    def save_model(self, path='models/nba_model.pkl'):
        """Save model, preprocessing params, and training metadata."""
        model_data = {
            'weights': self._save_weights(),
            'mean': self.mean,
            'std': self.std,
            'feature_cols': self.feature_cols,
            'metadata': {
                'trained_at': datetime.now().isoformat(),
                'seed': self.seed,
                'learning_rate': self.learning_rate,
                'dropout_rate': self.dropout_rate,
                'l2_lambda': self.l2_lambda,
                'architecture': [len(self.feature_cols), 64, 32, 1],
                'optimizer': 'adam',
                'epochs_trained': self.epochs_trained,
                'best_val_loss': float(self.best_val_loss),
                'test_accuracy': float(getattr(self, 'test_accuracy', 0)),
                'train_samples': len(self.X_train),
                'val_samples': len(self.X_val),
                'test_samples': len(self.X_test),
            }
        }

        import pickle
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)

        logger.info(f"\n✓ Model saved to: {path}")


# Main execution
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(description="Train NBA game prediction model")
    parser.add_argument("--data", default="data/nba_features_dataset.csv", help="Path to features CSV")
    parser.add_argument("--model-out", default="models/nba_model.pkl", help="Output path for trained model")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate")
    parser.add_argument("--l2", type=float, default=1e-4, help="L2 regularization strength")
    parser.add_argument("--epochs", type=int, default=100, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    trainer = NBAModelTrainer(
        data_path=args.data,
        learning_rate=args.lr,
        dropout_rate=args.dropout,
        l2_lambda=args.l2,
        seed=args.seed,
    )
    trainer.train(epochs=args.epochs, batch_size=args.batch_size, patience=args.patience)
    trainer.evaluate()
    trainer.save_model(args.model_out)
