"""
NBA Game Prediction - Feature Engineering Pipeline
===================================================

This module processes raw NBA schedule and game data to create ML-ready features
for game outcome prediction. Combines schedule factors (rest, travel, density)
with team performance metrics (offensive/defensive efficiency, recent form).

Author: Daylin Hart
Date: January 2026
"""

import argparse
import logging
import sys

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class NBAFeatureEngineer:
    """
    Feature engineering pipeline for NBA game prediction.
    
    Combines schedule data (rest days, travel, back-to-backs) with
    team performance metrics (offensive/defensive ratings, recent form).
    """
    
    def __init__(self, schedule_path, game_data_path, locations_path):
        """
        Initialize feature engineer with data paths.
        
        Args:
            schedule_path: Path to schedule.csv
            game_data_path: Path to team_game_data.csv
            locations_path: Path to locations.csv
        """
        logger.info("Loading data...")
        try:
            self.schedule = pd.read_csv(schedule_path, parse_dates=['gamedate'])
            self.game_data = pd.read_csv(game_data_path, parse_dates=['gamedate'])
            self.locations = pd.read_csv(locations_path)
        except FileNotFoundError as e:
            logger.error(f"Data file not found: {e.filename}")
            raise

        # Normalize location column names
        self._normalize_location_columns()

        logger.info(f"Loaded {len(self.schedule)} schedule records")
        logger.info(f"Loaded {len(self.game_data)} game stat records")
        logger.info(f"Loaded {len(self.locations)} team locations")
    
    def _normalize_location_columns(self):
        """Normalize latitude/longitude column names."""
        col_map = {c.lower(): c for c in self.locations.columns}
        lat_col = col_map.get('latitude') or col_map.get('lat')
        lon_col = col_map.get('longitude') or col_map.get('lng')
        
        self.locations = self.locations.rename(
            columns={lat_col: 'lat', lon_col: 'lon'}
        )[['team', 'lat', 'lon']]
    
    def build_features(self, seasons=None):
        """
        Build complete feature set for game prediction.
        
        Args:
            seasons: List of seasons to include (None = all)
        
        Returns:
            DataFrame with features and target variable
        """
        logger.info("\n" + "="*60)
        logger.info("BUILDING FEATURES")
        logger.info("="*60)
        
        # Filter seasons if specified
        df = self.schedule.copy()
        if seasons:
            df = df[df['season'].isin(seasons)]
        
        logger.info(f"\nProcessing {len(df)} games from seasons: {sorted(df['season'].unique())}")
        
        # Step 1: Schedule features
        logger.info("\n[1/4] Calculating schedule features...")
        df = self._add_schedule_features(df)
        
        # Step 2: Performance features
        logger.info("[2/4] Calculating team performance features...")
        df = self._add_performance_features(df)
        
        # Step 3: Opponent features
        logger.info("[3/4] Calculating opponent features...")
        df = self._add_opponent_features(df)
        
        # Step 4: Context features
        logger.info("[4/4] Adding context features...")
        df = self._add_context_features(df)
        
        # Drop rows with missing features (first few games of each team's season)
        initial_rows = len(df)
        df = df.dropna()
        logger.info(f"\nDropped {initial_rows - len(df)} rows with missing values")
        logger.info(f"Final dataset: {len(df)} games with {len(df.columns)} features")
        
        return df
    
    def _add_schedule_features(self, df):
        """Calculate schedule-based features (rest, travel, density)."""
        # Sort by team and date
        df = df.sort_values(['team', 'gamedate']).reset_index(drop=True)
        
        # Calculate rest days
        df['prev_game_date'] = df.groupby('team')['gamedate'].shift(1)
        df['rest_days'] = (df['gamedate'] - df['prev_game_date']).dt.days.fillna(7).clip(0, 10)
        
        # Back-to-back indicator
        df['is_back_to_back'] = (df['rest_days'] == 1).astype(int)
        
        # Calculate travel distance
        df = self._calculate_travel_distance(df)
        
        # 4-in-6 stretch indicator
        df = self._calculate_4in6_indicator(df)
        
        # Days since season start (cumulative fatigue)
        df['season_start'] = df.groupby(['team', 'season'])['gamedate'].transform('min')
        df['days_since_season_start'] = (df['gamedate'] - df['season_start']).dt.days
        
        logger.info(f"   ✓ Rest days: mean={df['rest_days'].mean():.1f}, max={df['rest_days'].max()}")
        logger.info(f"   ✓ Back-to-backs: {df['is_back_to_back'].sum()} games ({df['is_back_to_back'].mean()*100:.1f}%)")
        logger.info(f"   ✓ Travel distance: mean={df['travel_miles'].mean():.0f} miles")
        
        return df
    
    def _calculate_travel_distance(self, df):
        """Calculate travel distance using haversine formula."""
        # Merge arena locations
        df = df.merge(
            self.locations.add_prefix('team_'),
            left_on='team',
            right_on='team_team',
            how='left'
        )
        df = df.merge(
            self.locations.add_prefix('opp_'),
            left_on='opponent',
            right_on='opp_team',
            how='left'
        )
        
        # Game location = home arena if home, else opponent arena
        is_home = df['home'] == 1
        df['game_lat'] = np.where(is_home, df['team_lat'], df['opp_lat'])
        df['game_lon'] = np.where(is_home, df['team_lon'], df['opp_lon'])
        
        # Previous game location
        df['prev_game_lat'] = df.groupby('team')['game_lat'].shift(1)
        df['prev_game_lon'] = df.groupby('team')['game_lon'].shift(1)
        
        # Calculate distance
        df['travel_miles'] = np.where(
            df['prev_game_lat'].notna(),
            self._haversine(
                df['prev_game_lat'], df['prev_game_lon'],
                df['game_lat'], df['game_lon']
            ),
            0.0
        )
        
        return df
    
    @staticmethod
    def _haversine(lat1, lon1, lat2, lon2):
        """Calculate distance between two points on Earth using haversine formula."""
        R = 3959.0  # Earth radius in miles
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        return 2 * R * np.arcsin(np.sqrt(a))
    
    def _calculate_4in6_indicator(self, df):
        """Flag games that are part of a 4-in-6 stretch (vectorized)."""
        df = df.sort_values(['team', 'gamedate']).reset_index(drop=True)

        # Use a 6-day rolling window to count games per team
        df = df.set_index('gamedate')
        games_in_window = df.groupby('team').rolling('6D').size().reset_index(name='games_in_6d')
        df = df.reset_index()
        df['is_4in6'] = (games_in_window['games_in_6d'] >= 4).astype(int)

        logger.info(f"   ✓ 4-in-6 stretches: {df['is_4in6'].sum()} games ({df['is_4in6'].mean()*100:.1f}%)")
        return df
    
    def _add_performance_features(self, df):
        """Calculate rolling team performance metrics."""
        # Merge game stats
        df = df.merge(
            self.game_data[['season', 'gamedate', 'off_team', 'possessions', 'points']],
            left_on=['season', 'gamedate', 'team'],
            right_on=['season', 'gamedate', 'off_team'],
            how='left'
        )
        
        # Calculate offensive rating (points per 100 possessions)
        df['off_rating'] = (df['points'] / df['possessions']) * 100
        
        # Rolling averages (last 5 games), grouped by team AND season to
        # prevent stats from bleeding across season boundaries
        df = df.sort_values(['team', 'season', 'gamedate'])
        group = ['team', 'season']
        df['rolling_win_pct_5'] = df.groupby(group)['win'].transform(
            lambda x: x.rolling(5, min_periods=1).mean()
        )
        df['rolling_off_rating_5'] = df.groupby(group)['off_rating'].transform(
            lambda x: x.rolling(5, min_periods=1).mean()
        )

        # Shift by 1 to avoid data leakage (don't include current game)
        df['rolling_win_pct_5'] = df.groupby(group)['rolling_win_pct_5'].shift(1)
        df['rolling_off_rating_5'] = df.groupby(group)['rolling_off_rating_5'].shift(1)
        
        logger.info("   ✓ Added rolling performance metrics (5-game windows)")
        return df
    
    def _add_opponent_features(self, df):
        """Add opponent's performance features."""
        # Create opponent stats
        opp_stats = df[[
            'team', 'gamedate', 'season',
            'rolling_win_pct_5', 'rolling_off_rating_5',
            'rest_days', 'is_back_to_back'
        ]].rename(columns={
            'team': 'opponent',
            'rolling_win_pct_5': 'opp_rolling_win_pct_5',
            'rolling_off_rating_5': 'opp_rolling_off_rating_5',
            'rest_days': 'opp_rest_days',
            'is_back_to_back': 'opp_is_back_to_back'
        })
        
        df = df.merge(
            opp_stats,
            on=['opponent', 'gamedate', 'season'],
            how='left'
        )
        
        # Rest advantage
        df['rest_advantage'] = df['rest_days'] - df['opp_rest_days']
        
        logger.info("   ✓ Added opponent features and rest advantage")
        return df
    
    def _add_context_features(self, df):
        """Add contextual features (season, month, etc.)."""
        df['month'] = df['gamedate'].dt.month
        df['day_of_week'] = df['gamedate'].dt.dayofweek
        
        logger.info("   ✓ Added temporal context features")
        return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(description="NBA Feature Engineering Pipeline")
    parser.add_argument("--schedule", default="data/schedule.csv", help="Path to schedule CSV")
    parser.add_argument("--game-data", default="data/team_game_data.csv", help="Path to game data CSV")
    parser.add_argument("--locations", default="data/locations.csv", help="Path to locations CSV")
    parser.add_argument("--output", default="data/nba_features_dataset.csv", help="Output path for features CSV")
    args = parser.parse_args()

    engineer = NBAFeatureEngineer(
        schedule_path=args.schedule,
        game_data_path=args.game_data,
        locations_path=args.locations,
    )

    features_df = engineer.build_features()

    logger.info("\n" + "="*60)
    logger.info("FEATURE SUMMARY")
    logger.info("="*60)
    logger.info(f"Total games: {len(features_df)}")
    logger.info(f"Total features: {len(features_df.columns)}")
    logger.info("\nFeature columns:")
    for col in sorted(features_df.columns):
        logger.info(f"  - {col}")

    features_df.to_csv(args.output, index=False)
    logger.info(f"\n✓ Saved features to: {args.output}")