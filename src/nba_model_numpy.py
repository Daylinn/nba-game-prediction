"""
NBA Game Prediction - Neural Network from Scratch
==================================================

Implements a feedforward neural network for NBA game prediction using only
NumPy. This demonstrates understanding of ML fundamentals without relying
on high-level frameworks.

Author: Daylin Hart
Date: January 2026
"""

import pandas as pd
import numpy as np
import pickle
from typing import Tuple, List


class NeuralNetwork:
    """
    Feedforward neural network implemented from scratch.
    
    Architecture:
        Input → Dense(64) → ReLU → Dense(32) → ReLU → Dense(1) → Sigmoid
    """
    
    def __init__(self, input_dim: int, learning_rate: float = 0.001):
        """
        Initialize network with random weights.
        
        Args:
            input_dim: Number of input features
            learning_rate: Learning rate for gradient descent
        """
        self.lr = learning_rate
        
        # Initialize weights (He initialization)
        self.W1 = np.random.randn(input_dim, 64) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros((1, 64))
        
        self.W2 = np.random.randn(64, 32) * np.sqrt(2.0 / 64)
        self.b2 = np.zeros((1, 32))
        
        self.W3 = np.random.randn(32, 1) * np.sqrt(2.0 / 32)
        self.b3 = np.zeros((1, 1))
    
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
        
        # Layer 2
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = self.relu(self.z2)
        
        # Output layer
        self.z3 = self.a2 @ self.W3 + self.b3
        self.a3 = self.sigmoid(self.z3)
        
        return self.a3
    
    def backward(self, X, y, y_pred):
        """
        Backward pass (backpropagation).
        
        Args:
            X: Input features
            y: True labels
            y_pred: Predicted probabilities
        """
        m = X.shape[0]
        
        # Output layer gradients
        dz3 = y_pred - y
        dW3 = (self.a2.T @ dz3) / m
        db3 = np.sum(dz3, axis=0, keepdims=True) / m
        
        # Layer 2 gradients
        da2 = dz3 @ self.W3.T
        dz2 = da2 * self.relu_derivative(self.z2)
        dW2 = (self.a1.T @ dz2) / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m
        
        # Layer 1 gradients
        da1 = dz2 @ self.W2.T
        dz1 = da1 * self.relu_derivative(self.z1)
        dW1 = (X.T @ dz1) / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m
        
        # Update weights
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
    
    def train_step(self, X, y):
        """Single training step."""
        y_pred = self.forward(X)
        self.backward(X, y, y_pred)
        
        # Calculate loss (binary cross-entropy)
        loss = -np.mean(y * np.log(y_pred + 1e-8) + (1 - y) * np.log(1 - y_pred + 1e-8))
        
        # Calculate accuracy
        predictions = (y_pred > 0.5).astype(int)
        accuracy = np.mean(predictions == y)
        
        return loss, accuracy
    
    def predict(self, X):
        """Make predictions."""
        return self.forward(X)


class NBAModelTrainer:
    """Training pipeline for NBA game prediction."""
    
    def __init__(self, data_path: str):
        """
        Initialize trainer.
        
        Args:
            data_path: Path to features CSV
        """
        print("="*60)
        print("NBA GAME PREDICTION MODEL - TRAINING PIPELINE")
        print("="*60)
        
        # Load data
        print("\n[1/5] Loading data...")
        self.df = pd.read_csv(data_path)
        print(f"   ✓ Loaded {len(self.df)} games")
        
        # Prepare features
        print("\n[2/5] Preparing features...")
        self.prepare_features()
        
        # Split data
        print("\n[3/5] Splitting data...")
        self.split_data()
        
        # Initialize model
        print("\n[4/5] Initializing model...")
        self.model = NeuralNetwork(input_dim=self.X_train_scaled.shape[1])
        print(f"   ✓ Model initialized with {self.X_train_scaled.shape[1]} input features")
        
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
        
        print(f"   ✓ Using {len(available_features)} features")
    
    def standardize(self, X, fit=False):
        """Standardize features (zero mean, unit variance)."""
        if fit:
            self.mean = np.mean(X, axis=0)
            self.std = np.std(X, axis=0) + 1e-8
        return (X - self.mean) / self.std
    
    def split_data(self, train_ratio=0.7, val_ratio=0.15):
        """Split data into train/val/test sets."""
        n = len(self.X)
        indices = np.random.permutation(n)
        
        train_size = int(n * train_ratio)
        val_size = int(n * val_ratio)
        
        train_idx = indices[:train_size]
        val_idx = indices[train_size:train_size + val_size]
        test_idx = indices[train_size + val_size:]
        
        self.X_train = self.X[train_idx]
        self.y_train = self.y[train_idx]
        self.X_val = self.X[val_idx]
        self.y_val = self.y[val_idx]
        self.X_test = self.X[test_idx]
        self.y_test = self.y[test_idx]
        
        # Standardize
        self.X_train_scaled = self.standardize(self.X_train, fit=True)
        self.X_val_scaled = self.standardize(self.X_val)
        self.X_test_scaled = self.standardize(self.X_test)
        
        print(f"   ✓ Train: {len(self.X_train)} | Val: {len(self.X_val)} | Test: {len(self.X_test)}")
    
    def train(self, epochs=100, batch_size=64, patience=15):
        """
        Train model with mini-batch gradient descent and early stopping.
        
        Args:
            epochs: Maximum number of epochs
            batch_size: Mini-batch size
            patience: Early stopping patience
        """
        print("\n[5/5] Training model...")
        print(f"   Parameters: {epochs} epochs, batch_size={batch_size}, patience={patience}\n")
        
        best_val_loss = float('inf')
        patience_counter = 0
        n_batches = len(self.X_train_scaled) // batch_size
        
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
            
            # Validation
            val_pred = self.model.predict(self.X_val_scaled)
            val_loss = -np.mean(
                self.y_val * np.log(val_pred + 1e-8) +
                (1 - self.y_val) * np.log(1 - val_pred + 1e-8)
            )
            val_acc = np.mean((val_pred > 0.5) == self.y_val)
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            
            # Print progress
            if (epoch + 1) % 10 == 0:
                print(f"   Epoch {epoch+1:3d}/{epochs}: "
                      f"Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f} | "
                      f"Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.best_weights = self.save_weights()
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\n   ✓ Early stopping at epoch {epoch+1}")
                    self.load_weights(self.best_weights)
                    break
        
        print(f"   ✓ Training complete. Best val loss: {best_val_loss:.4f}")
    
    def save_weights(self):
        """Save model weights."""
        return {
            'W1': self.model.W1.copy(),
            'b1': self.model.b1.copy(),
            'W2': self.model.W2.copy(),
            'b2': self.model.b2.copy(),
            'W3': self.model.W3.copy(),
            'b3': self.model.b3.copy()
        }
    
    def load_weights(self, weights):
        """Load model weights."""
        self.model.W1 = weights['W1']
        self.model.b1 = weights['b1']
        self.model.W2 = weights['W2']
        self.model.b2 = weights['b2']
        self.model.W3 = weights['W3']
        self.model.b3 = weights['b3']
    
    def evaluate(self):
        """Evaluate on test set."""
        print("\n" + "="*60)
        print("TEST SET EVALUATION")
        print("="*60)
        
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
        
        print(f"\nAccuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(f"\nConfusion Matrix:")
        print(f"   True Negatives:  {tn}")
        print(f"   False Positives: {fp}")
        print(f"   False Negatives: {fn}")
        print(f"   True Positives:  {tp}")
        
        return accuracy
    
    def save_model(self, path='/home/claude/nba_model.pkl'):
        """Save model and preprocessing params."""
        model_data = {
            'weights': self.save_weights(),
            'mean': self.mean,
            'std': self.std,
            'feature_cols': self.feature_cols
        }
        
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"\n✓ Model saved to: {path}")


# Main execution
if __name__ == "__main__":
    np.random.seed(42)
    
    trainer = NBAModelTrainer(data_path='/home/claude/nba_features_dataset.csv')
    trainer.train(epochs=100, batch_size=64, patience=15)
    trainer.evaluate()
    trainer.save_model()