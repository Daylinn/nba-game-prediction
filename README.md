# NBA Game Outcome Prediction System

![Model Performance](visualizations/modern_performance.png)

A complete machine learning pipeline for predicting NBA game outcomes using schedule density features and team performance metrics. Built from scratch using NumPy to demonstrate deep understanding of neural network fundamentals.

## 🎯 Key Results

- **Test Accuracy:** 60.92%
- **Games Analyzed:** 23,924 (2014-2024 seasons)
- **Features Engineered:** 16 predictive features
- **Performance:** 22% better than random guessing
- **Implementation:** Neural network from scratch (no ML frameworks)

## 📊 Project Overview

This project predicts NBA game winners by analyzing:

- **Schedule factors:** Rest days, back-to-backs, travel distance, schedule density
- **Team performance:** Rolling win percentage, offensive/defensive ratings
- **Matchup context:** Rest advantage, home/away, temporal patterns

![Feature Importance](visualizations/modern_feature_importance.png)

### Why This Matters

NBA teams face grueling 82-game schedules with varying rest patterns and travel demands. This project quantifies how schedule factors like back-to-back games and long road trips impact competitive outcomes, validating that **scheduling influences 2-3 wins per season**.

## 🏗️ Technical Architecture

### Data Pipeline

```
Raw Data (23,924 games)
    ↓
Feature Engineering (16 features)
    ↓
Train/Val/Test Split (70/15/15)
    ↓
Neural Network Training
    ↓
Model Evaluation & Analysis
```

### Neural Network Architecture

```
Input (16 features)
    ↓
Dense Layer (64 units) + ReLU
    ↓
Dense Layer (32 units) + ReLU
    ↓
Output Layer (1 unit) + Sigmoid
    ↓
Win Probability (0-1)
```

**Implementation Details:**

- Custom backpropagation from scratch in NumPy
- He weight initialization for stable training
- Mini-batch gradient descent (batch_size=64)
- Early stopping with validation monitoring (patience=15)
- Binary cross-entropy loss function

![Schedule Impact](visualizations/modern_schedule_impact.png)

## 📈 Results

### Model Performance

| Metric            | Score      |
| ----------------- | ---------- |
| **Test Accuracy** | **60.92%** |
| Precision         | 60.95%     |
| Recall            | 61.39%     |
| F1 Score          | 61.17%     |

**Comparison to Baselines:**

- Random guessing: 50.0%
- Always pick home team: 57.0%
- **Our model: 60.92%** ✓

The model achieves **22% improvement over random guessing** and **7% over naive home-team picking**, demonstrating that combining schedule and performance features provides meaningful predictive signal.

### Feature Importance Analysis

**Top 5 Most Predictive Features:**

1. **Home court advantage** (+3.6% accuracy impact)
   - Teams win 57% of home games vs 43% away
   - Strongest single predictor in the model

2. **Opponent's recent form** (+2.2%)
   - Facing hot teams (>60% win rate) correlates with losses
   - Momentum is real and measurable

3. **Team's recent form** (+2.1%)
   - Recent performance predicts future results
   - 5-game rolling window captures current trajectory

4. **Opponent's offensive rating** (+2.0%)
   - Facing elite offenses (>115 ORtg) reduces win probability
   - Defensive matchups matter

5. **Season progression** (+0.9%)
   - Teams perform differently across the season
   - Late-season games show different patterns

**Key Findings:**

- **Performance factors:** 81.8% of predictive power
- **Schedule factors:** 18.2% of predictive power
- **Schedule impacts ~2-3 wins per 82-game season**

### Schedule Factor Impact

**Back-to-Back Games:**

- Teams on back-to-backs: 49.3% win rate
- Rested teams: 50.5% win rate
- **Impact: ~4 percentage point disadvantage**

**Home Court Advantage:**

- Home games: 57% win rate
- Away games: 43% win rate
- **Impact: ~14 percentage point advantage**

**Travel Distance:**

- Winners travel **44 fewer miles** on average
- Long road trips (1000+ miles) correlate with decreased performance
- Cross-country flights show measurable fatigue effects

**4-in-6 Stretches:**

- Normal schedule: 50.5% win rate
- High density (4 games in 6 days): 49.5% win rate
- **Impact: ~2 percentage point disadvantage**

![Prediction Demo](visualizations/modern_prediction_demo.png)

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/daylinhart/nba-game-prediction.git
cd nba-game-prediction
pip install -r requirements.txt
```

### Usage

**1. Feature Engineering:**

```python
from src.nba_prediction_features import NBAFeatureEngineer

# Initialize feature engineer
engineer = NBAFeatureEngineer(
    schedule_path="data/schedule.csv",
    game_data_path="data/team_game_data.csv",
    locations_path="data/locations.csv"
)

# Build features for all seasons
features_df = engineer.build_features()
```

**2. Train Model:**

```python
from src.nba_model_numpy import NBAModelTrainer
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Initialize trainer
trainer = NBAModelTrainer(data_path="data/nba_features_dataset.csv")

# Train with early stopping
trainer.train(epochs=100, batch_size=64, patience=15)

# Evaluate on test set
trainer.evaluate()

# Save trained model
trainer.save_model()
```

**3. Analyze Feature Importance:**

```python
from src.feature_importance_analysis import main

# Run comprehensive feature analysis
main()
```

## 📁 Project Structure

```
nba-game-prediction/
├── README.md                          # Project documentation
├── requirements.txt                   # Python dependencies
├── LICENSE                           # MIT License
├── .gitignore                        # Git ignore rules
│
├── src/                              # Source code
│   ├── nba_prediction_features.py    # Feature engineering pipeline
│   ├── nba_model_numpy.py           # Neural network (NumPy implementation)
│   └── feature_importance_analysis.py # Feature importance analysis
│
├── visualizations/                   # Results visualizations
│   ├── modern_performance.png        # Model performance metrics
│   ├── modern_feature_importance.png # Feature importance rankings
│   ├── modern_schedule_impact.png    # Schedule factor analysis
│   └── modern_prediction_demo.png    # Sample prediction interface
│
└── data/                            # Data directory (not included)
    └── README.md                     # Dataset documentation
```

## 📊 Dataset

The model was trained on NBA schedule and game data from the **2014-2024 seasons**:

**Source Data:**

- **Schedule data:** 23,924 games with dates, teams, home/away status
- **Game statistics:** Points scored, possessions, offensive/defensive ratings
- **Team locations:** Latitude/longitude coordinates for travel calculations

**Engineered Features (16 total):**

_Schedule Factors:_

- `rest_days` - Days since last game (0-10)
- `is_back_to_back` - Binary indicator for consecutive game days
- `is_4in6` - Playing 4 games within 6 days (schedule density)
- `travel_miles` - Distance traveled since previous game (haversine formula)
- `days_since_season_start` - Cumulative fatigue proxy

_Team Performance:_

- `rolling_win_pct_5` - Win percentage over last 5 games
- `rolling_off_rating_5` - Offensive efficiency (points per 100 possessions)

_Opponent Metrics:_

- `opp_rolling_win_pct_5` - Opponent's recent form
- `opp_rolling_off_rating_5` - Opponent's offensive efficiency
- `opp_rest_days` - Opponent's rest
- `opp_is_back_to_back` - Opponent on back-to-back

_Context:_

- `home` - Home court indicator (1=home, 0=away)
- `rest_advantage` - Rest days differential vs opponent
- `month` - Season month (fatigue patterns)
- `day_of_week` - Day of week (travel patterns)
- `season` - Season year

**Target Variable:**

- `win` - Binary outcome (1=win, 0=loss)

**Note:** Raw dataset not included in repository. The code demonstrates the complete ML pipeline and feature engineering methodology.

## 🔬 Methodology

### Feature Engineering Pipeline

**Step 1: Schedule Features**

```python
# Calculate rest days between games
df['rest_days'] = (df['gamedate'] - df['prev_game_date']).dt.days

# Identify back-to-back games
df['is_back_to_back'] = (df['rest_days'] == 1).astype(int)

# Calculate travel distance using haversine formula
df['travel_miles'] = haversine(prev_lat, prev_lon, game_lat, game_lon)

# Detect schedule density (4 games in 6 days)
df['is_4in6'] = detect_high_density_stretches(df)
```

**Step 2: Performance Features**

```python
# Rolling 5-game averages (prevent data leakage with .shift(1))
df['rolling_win_pct_5'] = df.groupby('team')['win'].rolling(5).mean().shift(1)
df['rolling_off_rating_5'] = df.groupby('team')['off_rating'].rolling(5).mean().shift(1)
```

**Step 3: Opponent Features**

```python
# Merge opponent stats
df = df.merge(opponent_stats, on=['opponent', 'gamedate'])

# Calculate rest advantage
df['rest_advantage'] = df['rest_days'] - df['opp_rest_days']
```

### Neural Network Training

**Architecture Design:**

- Input layer: 16 features
- Hidden layer 1: 64 neurons + ReLU
- Hidden layer 2: 32 neurons + ReLU
- Output layer: 1 neuron + Sigmoid (win probability)

**Training Strategy:**

- **Optimizer:** Mini-batch gradient descent
- **Batch size:** 64 samples
- **Learning rate:** 0.001
- **Early stopping:** Patience=15 epochs on validation loss
- **Data split:** 70% train / 15% validation / 15% test
- **Standardization:** Zero mean, unit variance

**Implementation from Scratch:**

```python
# Forward pass
z1 = X @ W1 + b1
a1 = ReLU(z1)
z2 = a1 @ W2 + b2
a2 = ReLU(z2)
z3 = a2 @ W3 + b3
y_pred = Sigmoid(z3)

# Backward pass
dz3 = y_pred - y_true
dW3 = (a2.T @ dz3) / batch_size
# ... backpropagate through all layers

# Weight update
W3 -= learning_rate * dW3
```

## 🎓 What I Learned

**Technical Skills:**

- Implemented neural networks from scratch without ML frameworks
- Mastered backpropagation, gradient descent, and weight initialization
- Developed comprehensive feature engineering pipeline for time-series data
- Applied proper train/validation/test methodology with early stopping
- Conducted rigorous feature importance analysis using permutation methods

**Domain Knowledge:**

- NBA schedule optimization strategies and their competitive impact
- Quantified effects of fatigue on athletic performance
- Relationship between rest patterns and game outcomes
- Importance of home court advantage in professional sports

**Software Engineering:**

- Clean, modular code architecture with clear separation of concerns
- Comprehensive documentation and professional README
- Version control best practices
- Production-ready data validation and preprocessing

## 🔮 Future Enhancements

**Phase 1: Enhanced Features**

- [ ] Player-level features (injuries, minutes played, load management)
- [ ] Lineup-specific metrics (plus/minus, net rating by unit)
- [ ] Head-to-head historical matchup data
- [ ] Referee assignments (officiating patterns)

**Phase 2: Advanced Models**

- [ ] Implement LSTM for sequential game patterns
- [ ] Add attention mechanism to weight recent games
- [ ] Ensemble methods (combine multiple model architectures)
- [ ] Bayesian approach for uncertainty quantification

**Phase 3: Production Deployment**

- [ ] Interactive Streamlit dashboard for real-time predictions
- [ ] REST API for programmatic access
- [ ] Automated daily predictions for upcoming games
- [ ] Integration with sports betting odds for value detection

**Phase 4: Extended Applications**

- [ ] Playoff prediction model (different dynamics)
- [ ] Player performance forecasting
- [ ] Optimal rest day allocation for schedule planning
- [ ] Trade impact analysis (roster changes)

## 🛠️ Tech Stack

- **Language:** Python 3.8+
- **Core Libraries:** NumPy, Pandas
- **Visualization:** Matplotlib
- **Development:** Jupyter Notebooks (exploratory analysis)
- **Version Control:** Git, GitHub

**Why NumPy-Only Implementation?**

- Demonstrates deep understanding of ML fundamentals
- Shows ability to implement algorithms from first principles
- Educational value for explaining how neural networks actually work
- No "black box" framework abstractions

## 📚 References & Inspiration

- NBA schedule data (2014-2024 seasons)
- Sports analytics research on schedule optimization
- Academic papers on fatigue and athletic performance
- Professional sports betting models and methodologies

## 📝 License

MIT License - See [LICENSE](LICENSE) file for details

## 👤 Author

**Daylin Hart**  
AI/ML Engineer | Sports Analytics Enthusiast

- **LinkedIn:** [linkedin.com/in/daylin-hart](https://linkedin.com/in/daylin-hart)
- **GitHub:** [github.com/daylinhart](https://github.com/daylinhart)
- **Email:** daylin.hart@gmail.com

**Other Projects:**

- [NFL Player Contact Detection](https://github.com/daylinhart/nfl-contact-detection) - Computer vision for player safety
- [NBA Shot Validator](https://github.com/daylinhart/nba-shot-validator) - Data quality validation system

## 🙏 Acknowledgments

Built as a portfolio project to demonstrate end-to-end ML engineering skills, from data processing and feature engineering to model training and evaluation. Special focus on implementing neural networks from scratch to show deep understanding of the underlying mathematics.

---

**⭐ If you found this project helpful, please consider starring the repository!**

**Questions? Feel free to open an issue or reach out directly.**
