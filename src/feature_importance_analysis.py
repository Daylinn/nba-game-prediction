"""
NBA Game Prediction - Feature Importance Analysis
==================================================

Analyzes which features matter most for game outcome prediction using
permutation importance and statistical analysis.

Author: Daylin Hart
Date: January 2026
"""

import argparse
import logging
import pickle
import sys

import pandas as pd
import numpy as np

from nba_model_numpy import NeuralNetwork

logger = logging.getLogger(__name__)


def load_model_and_data(model_path, data_path):
    """Load trained model and test data."""
    try:
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
    except FileNotFoundError:
        logger.error(f"Model file not found: {model_path}")
        logger.error("Run nba_model_numpy.py first to train a model.")
        sys.exit(1)

    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        logger.error(f"Features file not found: {data_path}")
        sys.exit(1)

    return model_data, df


def predict_batch(X, model_data):
    """Make predictions using the NeuralNetwork class (no code duplication)."""
    weights = model_data['weights']
    mean = model_data['mean']
    std = model_data['std']
    feature_cols = model_data['feature_cols']

    # Reconstruct the model from saved weights
    nn = NeuralNetwork(input_dim=len(feature_cols), dropout_rate=0.0)
    nn.W1 = weights['W1']
    nn.b1 = weights['b1']
    nn.W2 = weights['W2']
    nn.b2 = weights['b2']
    nn.W3 = weights['W3']
    nn.b3 = weights['b3']

    X_scaled = (X - mean) / std
    return nn.predict(X_scaled).flatten()


def calculate_baseline_accuracy(X, y, model_data):
    """Calculate baseline accuracy on dataset."""
    predictions = predict_batch(X, model_data)
    pred_labels = (predictions > 0.5).astype(int)
    accuracy = np.mean(pred_labels == y)
    return accuracy


def permutation_importance(X, y, model_data, feature_names, n_repeats=5):
    """
    Calculate permutation importance for each feature.

    Permutation importance measures how much accuracy drops when we
    randomly shuffle a feature's values.
    """
    # Baseline accuracy
    baseline_acc = calculate_baseline_accuracy(X, y, model_data)
    logger.info(f"Baseline accuracy: {baseline_acc:.4f}")

    importances = {}

    for feature_idx, feature_name in enumerate(feature_names):
        logger.info(f"\nAnalyzing: {feature_name}...")

        acc_drops = []

        for repeat in range(n_repeats):
            # Copy data
            X_permuted = X.copy()

            # Shuffle this feature
            np.random.shuffle(X_permuted[:, feature_idx])

            # Calculate new accuracy
            new_acc = calculate_baseline_accuracy(X_permuted, y, model_data)

            # Accuracy drop
            acc_drop = baseline_acc - new_acc
            acc_drops.append(acc_drop)

        # Average importance
        importance = np.mean(acc_drops)
        importance_std = np.std(acc_drops)

        importances[feature_name] = {
            'importance': importance,
            'std': importance_std
        }

        logger.info(f"   Importance: {importance:.4f} +/- {importance_std:.4f}")

    return importances, baseline_acc


def analyze_feature_correlations(df, feature_cols):
    """Analyze correlations between features and target."""
    correlations = {}

    for col in feature_cols:
        if col in df.columns:
            corr = df[col].corr(df['win'])
            correlations[col] = corr

    return correlations


def analyze_feature_distributions(df, feature_cols):
    """Analyze feature distributions for wins vs losses."""
    analysis = {}

    wins = df[df['win'] == 1]
    losses = df[df['win'] == 0]

    for col in feature_cols:
        if col in df.columns:
            analysis[col] = {
                'win_mean': wins[col].mean(),
                'loss_mean': losses[col].mean(),
                'difference': wins[col].mean() - losses[col].mean(),
                'win_std': wins[col].std(),
                'loss_std': losses[col].std()
            }

    return analysis


def main(model_path, data_path):
    logger.info("="*60)
    logger.info("NBA GAME PREDICTION - FEATURE IMPORTANCE ANALYSIS")
    logger.info("="*60)

    # Load data
    logger.info("\n[1/4] Loading model and data...")
    model_data, df = load_model_and_data(model_path, data_path)
    feature_cols = model_data['feature_cols']
    logger.info(f"   ✓ Loaded {len(df)} games with {len(feature_cols)} features")

    # Print model metadata if available
    metadata = model_data.get('metadata', {})
    if metadata:
        logger.info(f"   ✓ Model trained at: {metadata.get('trained_at', 'unknown')}")
        logger.info(f"   ✓ Architecture: {metadata.get('architecture', 'unknown')}")

    # Prepare test set (use last 15% of data)
    test_size = int(len(df) * 0.15)
    test_df = df.iloc[-test_size:]

    X_test = test_df[feature_cols].values
    y_test = test_df['win'].values

    logger.info(f"   ✓ Using {len(test_df)} games for analysis")

    # Permutation importance
    logger.info("\n[2/4] Calculating permutation importance...")
    logger.info("   (This measures accuracy drop when feature is shuffled)\n")

    importances, baseline_acc = permutation_importance(
        X_test, y_test, model_data, feature_cols, n_repeats=5
    )

    # Correlations
    logger.info("\n[3/4] Analyzing feature correlations with outcome...")
    correlations = analyze_feature_correlations(df, feature_cols)

    # Distribution analysis
    logger.info("\n[4/4] Analyzing feature distributions (wins vs losses)...")
    distributions = analyze_feature_distributions(df, feature_cols)

    # Print comprehensive results
    logger.info("\n" + "="*60)
    logger.info("FEATURE IMPORTANCE RANKINGS")
    logger.info("="*60)

    # Sort by importance
    sorted_features = sorted(
        importances.items(),
        key=lambda x: x[1]['importance'],
        reverse=True
    )

    logger.info("\n1. PERMUTATION IMPORTANCE")
    logger.info("   (Accuracy drop when feature is randomized)\n")

    for rank, (feature, data) in enumerate(sorted_features, 1):
        imp = data['importance']
        std = data['std']
        corr = correlations.get(feature, 0)

        # Get distribution stats
        dist = distributions.get(feature, {})
        win_mean = dist.get('win_mean', 0)
        loss_mean = dist.get('loss_mean', 0)
        diff = dist.get('difference', 0)

        logger.info(f"{rank:2d}. {feature:30s} | Importance: {imp:+.4f} +/- {std:.4f}")
        logger.info(f"     Correlation with win: {corr:+.3f}")
        logger.info(f"     Avg when win: {win_mean:.2f} | Avg when loss: {loss_mean:.2f} (diff: {diff:+.2f})")
        logger.info("")

    # Key insights
    logger.info("\n" + "="*60)
    logger.info("KEY INSIGHTS")
    logger.info("="*60)

    top_3 = sorted_features[:3]
    logger.info("\nTop 3 Most Important Features:")
    for rank, (feature, data) in enumerate(top_3, 1):
        logger.info(f"  {rank}. {feature} (importance: {data['importance']:+.4f})")

    # Schedule vs Performance
    schedule_features = [
        'rest_days', 'is_back_to_back', 'is_4in6', 'travel_miles',
        'rest_advantage', 'opp_rest_days', 'opp_is_back_to_back',
        'days_since_season_start'
    ]

    schedule_importance = sum(
        importances[f]['importance']
        for f in schedule_features
        if f in importances
    )

    total_importance = sum(d['importance'] for d in importances.values())

    if total_importance > 0:
        logger.info(f"\nSchedule Factors Contribution: {schedule_importance/total_importance*100:.1f}%")
        logger.info(f"Performance Factors Contribution: {(1-schedule_importance/total_importance)*100:.1f}%")

    # Home court advantage
    if 'home' in importances:
        home_imp = importances['home']['importance']
        home_corr = correlations.get('home', 0)
        logger.info(f"\nHome Court Advantage:")
        logger.info(f"  Importance: {home_imp:+.4f}")
        logger.info(f"  Correlation: {home_corr:+.3f}")

    # Rest advantage
    if 'rest_advantage' in importances:
        rest_imp = importances['rest_advantage']['importance']
        rest_dist = distributions.get('rest_advantage', {})
        logger.info(f"\nRest Advantage Impact:")
        logger.info(f"  Importance: {rest_imp:+.4f}")
        logger.info(f"  Avg for winners: {rest_dist.get('win_mean', 0):+.2f} days")
        logger.info(f"  Avg for losers: {rest_dist.get('loss_mean', 0):+.2f} days")

    # Recent form
    if 'rolling_win_pct_5' in importances:
        form_imp = importances['rolling_win_pct_5']['importance']
        form_dist = distributions.get('rolling_win_pct_5', {})
        logger.info(f"\nRecent Form (Last 5 Games):")
        logger.info(f"  Importance: {form_imp:+.4f}")
        logger.info(f"  Win% for winners: {form_dist.get('win_mean', 0):.3f}")
        logger.info(f"  Win% for losers: {form_dist.get('loss_mean', 0):.3f}")

    logger.info("\n" + "="*60)
    logger.info("ANALYSIS COMPLETE")
    logger.info("="*60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(description="NBA Feature Importance Analysis")
    parser.add_argument("--model", default="models/nba_model.pkl", help="Path to trained model pickle")
    parser.add_argument("--data", default="data/nba_features_dataset.csv", help="Path to features CSV")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    np.random.seed(args.seed)
    main(args.model, args.data)
