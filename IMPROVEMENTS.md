# Recommended Improvements

A prioritized list of improvements for the NBA Game Prediction project, organized by impact and effort.

---

## 1. Critical Performance Bug: `_calculate_4in6_indicator` (High Impact, Low Effort)

**File:** `src/nba_prediction_features.py:177-196`

The `_calculate_4in6_indicator` method iterates row-by-row over the entire DataFrame, performing a filtered lookup on every iteration. With ~24,000 games, this is an O(n²) operation that will be extremely slow.

**Fix:** Replace with a vectorized rolling window:

```python
def _calculate_4in6_indicator(self, df):
    df = df.sort_values(['team', 'gamedate']).reset_index(drop=True)
    games_in_window = df.groupby('team')['gamedate'].transform(
        lambda x: x.rolling('6D', min_periods=1).count()
    )
    df['is_4in6'] = (games_in_window >= 4).astype(int)
    return df
```

---

## 2. Model Architecture Improvements (High Impact, Medium Effort)

### 2a. Add Regularization

The neural network has no regularization, making it prone to overfitting. The current ~61% accuracy likely suffers from this.

- **Dropout:** Add dropout layers (p=0.3-0.5) between hidden layers during training
- **L2 Regularization:** Add weight decay term to the loss function
- **Batch Normalization:** Normalize layer outputs for more stable training

### 2b. Use a Better Optimizer

Plain mini-batch gradient descent with a fixed learning rate converges slowly and can get stuck in local minima.

- **Adam optimizer:** Adaptive learning rates with momentum — standard for neural networks
- **Learning rate scheduling:** Reduce LR on plateau or use cosine annealing

### 2c. Experiment with Architecture

- Try deeper/wider networks (e.g., 128→64→32)
- Try skip/residual connections
- Benchmark against scikit-learn baselines (logistic regression, gradient boosted trees) to understand if the custom NN is underperforming

---

## 3. Data Leakage Risk in Train/Test Split (High Impact, Low Effort)

**File:** `src/nba_model_numpy.py:207-229`

The current split uses random shuffling (`np.random.permutation`), which means future games can leak into the training set. Since features include rolling averages and temporal patterns, this inflates accuracy.

**Fix:** Use a **chronological split** — train on earlier seasons, validate/test on later ones:

```python
def split_data(self):
    df_sorted = self.df.sort_values('gamedate')
    n = len(df_sorted)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    # train = first 70%, val = next 15%, test = final 15%
```

---

## 4. Hardcoded File Paths (Medium Impact, Low Effort)

Paths like `/home/claude/nba_model.pkl` and `/mnt/user-data/uploads/` are scattered across all three files. This makes the project non-portable.

**Fix:** Use `argparse` or a config file:

```python
# In each script's __main__ block:
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--data-path', default='data/nba_features_dataset.csv')
parser.add_argument('--model-path', default='models/nba_model.pkl')
args = parser.parse_args()
```

This also makes the empty `data/` and `models/` directories actually useful.

---

## 5. No Error Handling for I/O (Medium Impact, Low Effort)

All three scripts will crash with raw Python tracebacks if files are missing or malformed. There are no `try/except` blocks anywhere.

**Fix:** Add error handling around file operations:

```python
def load_model_and_data(model_path, data_path):
    try:
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
    except FileNotFoundError:
        print(f"Error: Model file not found at {model_path}")
        print("Run nba_model_numpy.py first to train a model.")
        sys.exit(1)
```

---

## 6. No Testing Infrastructure (Medium Impact, Medium Effort)

The project has zero automated tests. Key areas that should be tested:

### Unit Tests
- **Haversine formula:** Known city pairs with expected distances
- **Neural network forward/backward pass:** Gradient checking with finite differences
- **Feature engineering:** Known input → expected output for each feature
- **Standardization:** Verify mean=0, std=1 after transform

### Integration Tests
- End-to-end pipeline with a small synthetic dataset
- Model save/load roundtrip (pickle serialization)

### Suggested Structure
```
tests/
├── test_neural_network.py
├── test_feature_engineering.py
├── test_feature_importance.py
└── fixtures/
    └── sample_data.csv
```

---

## 7. Reproducibility Issues (Medium Impact, Low Effort)

### 7a. Random Seed Not Fully Controlled

`np.random.seed(42)` is set in `__main__` but not within class methods. If the classes are imported and used from another script, results won't be reproducible.

**Fix:** Accept a `seed` parameter in constructors, or use `np.random.RandomState` / `np.random.Generator` instances instead of the global state.

### 7b. No Model Metadata

The saved pickle includes weights, mean, std, and feature columns — but not:
- Training date
- Hyperparameters used (learning rate, architecture, epochs)
- Training/validation metrics
- Data file hashes or row counts
- Random seed

**Fix:** Add a `metadata` dict to the saved model:

```python
model_data = {
    'weights': self.save_weights(),
    'mean': self.mean,
    'std': self.std,
    'feature_cols': self.feature_cols,
    'metadata': {
        'trained_at': datetime.now().isoformat(),
        'learning_rate': self.model.lr,
        'architecture': [input_dim, 64, 32, 1],
        'epochs_trained': epoch + 1,
        'best_val_loss': best_val_loss,
        'train_samples': len(self.X_train),
        'seed': 42,
    }
}
```

---

## 8. Feature Engineering Gaps (Medium Impact, Medium Effort)

### Missing Features That Could Improve Accuracy

| Feature | Rationale |
|---------|-----------|
| **Elo/power rating** | More stable than 5-game rolling average; accounts for opponent strength |
| **Defensive rating** | Only offensive rating is used; defense wins championships |
| **Win streak** | Captures momentum beyond rolling average |
| **Head-to-head record** | Some matchups are historically lopsided |
| **Altitude** | Denver's 5,280ft elevation is a known factor |
| **Injuries/roster** | Biggest single predictor in practice (requires external API) |

### Feature Engineering Code Issues

- **Rolling window crosses season boundaries:** `groupby('team')` doesn't reset at season breaks — a team's last 5 games of one season bleed into the next season's early calculations
- **`min_periods=1`** means the first game of a season uses only itself, which can be noisy. Consider using preseason or prior-season data as priors.

---

## 9. Code Duplication (Low Impact, Low Effort)

### Duplicated Forward Pass

The forward pass logic is implemented twice:
1. `NeuralNetwork.forward()` in `nba_model_numpy.py:62-84`
2. `predict_batch()` in `feature_importance_analysis.py:29-48`

If the architecture changes, only one will be updated.

**Fix:** Import and reuse the `NeuralNetwork` class in the analysis script, or save the full model object (not just weights).

### Duplicated Loss Calculation

Binary cross-entropy is computed inline in both `train_step()` (line 128) and `train()` (lines 275-278).

**Fix:** Extract a `binary_cross_entropy(y_true, y_pred)` function.

---

## 10. Use `logging` Instead of `print` (Low Impact, Low Effort)

All three files use `print()` for progress output. This makes it impossible to:
- Control verbosity levels
- Redirect output to files
- Suppress output when used as a library

**Fix:** Replace `print()` with `logging`:

```python
import logging
logger = logging.getLogger(__name__)

# In __main__:
logging.basicConfig(level=logging.INFO, format='%(message)s')
```

---

## 11. Missing `__init__.py` and Package Structure (Low Impact, Low Effort)

The `src/` directory has no `__init__.py`, so the scripts can't import from each other cleanly. This is why `feature_importance_analysis.py` re-implements the forward pass instead of importing `NeuralNetwork`.

**Fix:**
```
src/
├── __init__.py
├── nba_model_numpy.py
├── nba_prediction_features.py
└── feature_importance_analysis.py
```

Or better yet, restructure into a proper package with `pyproject.toml`.

---

## 12. Security: Pickle Deserialization (Low Impact, Low Effort)

`pickle.load()` can execute arbitrary code. This is a risk if model files come from untrusted sources.

**Fix:** Use `numpy.savez` for weights (which are just arrays), and JSON for metadata:

```python
np.savez(path, **weights)
with open(meta_path, 'w') as f:
    json.dump(metadata, f)
```

---

## Summary: Prioritized Roadmap

| Priority | Item | Impact | Effort |
|----------|------|--------|--------|
| P0 | Fix `_calculate_4in6_indicator` O(n²) bug | High | Low |
| P0 | Fix temporal data leakage in train/test split | High | Low |
| P1 | Add regularization (dropout, L2) | High | Medium |
| P1 | Replace SGD with Adam optimizer | High | Medium |
| P1 | Make file paths configurable | Medium | Low |
| P1 | Add error handling for I/O | Medium | Low |
| P2 | Add unit tests for core logic | Medium | Medium |
| P2 | Fix reproducibility (seeds, metadata) | Medium | Low |
| P2 | Add defensive rating + Elo features | Medium | Medium |
| P2 | Fix rolling window season boundary issue | Medium | Low |
| P3 | Eliminate duplicated forward pass | Low | Low |
| P3 | Switch `print` to `logging` | Low | Low |
| P3 | Add `__init__.py` / package structure | Low | Low |
| P3 | Replace pickle with numpy.savez + JSON | Low | Low |
