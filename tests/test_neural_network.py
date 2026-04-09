"""Tests for the NeuralNetwork and NBAModelTrainer classes."""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from nba_model_numpy import NeuralNetwork, binary_cross_entropy


class TestNeuralNetwork:
    """Tests for the NeuralNetwork class."""

    def setup_method(self):
        np.random.seed(42)
        self.nn = NeuralNetwork(input_dim=4, learning_rate=0.01,
                                dropout_rate=0.0, l2_lambda=0.0)

    def test_weight_shapes(self):
        """Verify weight matrices have correct dimensions."""
        assert self.nn.W1.shape == (4, 64)
        assert self.nn.b1.shape == (1, 64)
        assert self.nn.W2.shape == (64, 32)
        assert self.nn.b2.shape == (1, 32)
        assert self.nn.W3.shape == (32, 1)
        assert self.nn.b3.shape == (1, 1)

    def test_forward_output_shape(self):
        """Forward pass should produce (n_samples, 1) output."""
        X = np.random.randn(10, 4)
        out = self.nn.predict(X)
        assert out.shape == (10, 1)

    def test_forward_output_range(self):
        """Sigmoid output should be in (0, 1)."""
        X = np.random.randn(100, 4)
        out = self.nn.predict(X)
        assert np.all(out > 0) and np.all(out < 1)

    def test_relu(self):
        x = np.array([-2, -1, 0, 1, 2])
        assert np.array_equal(NeuralNetwork.relu(x), np.array([0, 0, 0, 1, 2]))

    def test_relu_derivative(self):
        x = np.array([-2, -1, 0, 1, 2])
        assert np.array_equal(NeuralNetwork.relu_derivative(x),
                              np.array([0, 0, 0, 1, 1]))

    def test_sigmoid_bounds(self):
        """Sigmoid should handle extreme values without overflow."""
        assert NeuralNetwork.sigmoid(np.array([0.0])) == pytest.approx(0.5)
        assert NeuralNetwork.sigmoid(np.array([1000.0])) == pytest.approx(1.0)
        assert NeuralNetwork.sigmoid(np.array([-1000.0])) == pytest.approx(0.0)

    def test_training_reduces_loss(self):
        """Loss should decrease over multiple training steps on a learnable pattern."""
        np.random.seed(42)
        nn = NeuralNetwork(input_dim=2, learning_rate=0.01,
                           dropout_rate=0.0, l2_lambda=0.0)

        # Simple learnable pattern: XOR-ish
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
        y = np.array([[0], [1], [1], [0]], dtype=float)

        losses = []
        for _ in range(200):
            loss, _ = nn.train_step(X, y)
            losses.append(loss)

        assert losses[-1] < losses[0], "Loss should decrease during training"

    def test_predict_no_dropout(self):
        """predict() should disable dropout (deterministic output)."""
        nn = NeuralNetwork(input_dim=4, dropout_rate=0.5)
        X = np.random.randn(5, 4)

        # Multiple predict calls should give identical results
        out1 = nn.predict(X)
        out2 = nn.predict(X)
        np.testing.assert_array_equal(out1, out2)

    def test_dropout_during_training(self):
        """Training with dropout should produce different activations each call."""
        np.random.seed(None)  # Use non-deterministic seed
        nn = NeuralNetwork(input_dim=4, dropout_rate=0.5)
        X = np.random.randn(20, 4)
        y = np.random.randint(0, 2, (20, 1)).astype(float)

        nn.train_step(X, y)
        a1_first = nn.model.a1_drop.copy() if hasattr(nn, 'model') else nn.a1_drop.copy()

        nn.train_step(X, y)
        a1_second = nn.a1_drop.copy()

        # With 50% dropout on 20 samples, activations should differ
        assert not np.array_equal(a1_first, a1_second)

    def test_l2_regularization_increases_loss(self):
        """L2 penalty should make the reported loss higher than pure BCE."""
        X = np.random.randn(10, 4)
        y = np.random.randint(0, 2, (10, 1)).astype(float)

        nn_no_l2 = NeuralNetwork(input_dim=4, dropout_rate=0.0, l2_lambda=0.0)
        nn_with_l2 = NeuralNetwork(input_dim=4, dropout_rate=0.0, l2_lambda=0.1)

        # Copy identical weights
        for attr in ['W1', 'b1', 'W2', 'b2', 'W3', 'b3']:
            setattr(nn_with_l2, attr, getattr(nn_no_l2, attr).copy())

        loss_no_l2, _ = nn_no_l2.train_step(X, y)
        loss_with_l2, _ = nn_with_l2.train_step(X, y)

        assert loss_with_l2 > loss_no_l2


class TestBinaryCrossEntropy:
    def test_perfect_predictions(self):
        y = np.array([1, 0, 1])
        y_pred = np.array([1 - 1e-8, 1e-8, 1 - 1e-8])
        loss = binary_cross_entropy(y.reshape(-1, 1), y_pred.reshape(-1, 1))
        assert loss < 0.01

    def test_worst_predictions(self):
        y = np.array([1, 0, 1])
        y_pred = np.array([1e-8, 1 - 1e-8, 1e-8])
        loss = binary_cross_entropy(y.reshape(-1, 1), y_pred.reshape(-1, 1))
        assert loss > 10

    def test_coin_flip(self):
        y = np.array([1, 0])
        y_pred = np.array([0.5, 0.5])
        loss = binary_cross_entropy(y.reshape(-1, 1), y_pred.reshape(-1, 1))
        assert loss == pytest.approx(np.log(2), abs=0.01)
