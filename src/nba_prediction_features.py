"""
NBA Game Prediction - Feature Engineering Pipeline
===================================================

This module processes raw NBA schedule and game data to create ML-ready features
for game outcome prediction. Combines schedule factors (rest, travel, density)
with team performance metrics (offensive/defensive efficiency, recent form).

Author: Daylin Hart
Date: January 2026
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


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
        print("Loading data...")
        self.schedule = pd.read_csv(schedule_path, parse_dates=['gamedate'])
        self.game_data = pd.read_csv(game_data_path, parse_dates=['gamedate'])
        self.locations = pd.read_csv(locations_path)
        
        # Normalize location column names
        self._normalize_location_columns()
        
        print(f"Loaded {len(self.schedule)} schedule records")
        print(f"Loaded {len(self.game_data)} game stat records")
        print(f"Loaded {len(self.locations)} team locations")
    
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
        print("\n" + "="*60)
        print("BUILDING FEATURES")
        print("="*60)
        
        # Filter seasons if specified
        df = self.schedule.copy()
        if seasons:
            df = df[df['season'].isin(seasons)]
        
        print(f"\nProcessing {len(df)} games from seasons: {sorted(df['season'].unique())}")
        
        # Step 1: Schedule features
        print("\n[1/4] Calculating schedule features...")
        df = self._add_schedule_features(df)
        
        # Step 2: Performance features
        print("[2/4] Calculating team performance features...")
        df = self._add_performance_features(df)
        
        # Step 3: Opponent features
        print("[3/4] Calculating opponent features...")
        df = self._add_opponent_features(df)
        
        # Step 4: Context features
        print("[4/4] Adding context features...")
        df = self._add_context_features(df)
        
        # Drop rows with missing features (first few games of each team's season)
        initial_rows = len(df)
        df = df.dropna()
        print(f"\nDropped {initial_rows - len(df)} rows with missing values")
        print(f"Final dataset: {len(df)} games with {len(df.columns)} features")
        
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
        
        print(f"   ✓ Rest days: mean={df['rest_days'].mean():.1f}, max={df['rest_days'].max()}")
        print(f"   ✓ Back-to-backs: {df['is_back_to_back'].sum()} games ({df['is_back_to_back'].mean()*100:.1f}%)")
        print(f"   ✓ Travel distance: mean={df['travel_miles'].mean():.0f} miles")
        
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
        """Flag games that are part of a 4-in-6 stretch."""
        df = df.sort_values(['team', 'gamedate']).reset_index(drop=True)
        
        df['is_4in6'] = 0
        for idx, row in df.iterrows():
            window_start = row['gamedate'] - timedelta(days=5)
            window_end = row['gamedate']
            
            games_in_window = df[
                (df['team'] == row['team']) &
                (df['gamedate'] >= window_start) &
                (df['gamedate'] <= window_end)
            ]
            
            if len(games_in_window) >= 4:
                df.loc[idx, 'is_4in6'] = 1
        
        print(f"   ✓ 4-in-6 stretches: {df['is_4in6'].sum()} games ({df['is_4in6'].mean()*100:.1f}%)")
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
        
        # Rolling averages (last 5 games)
        df = df.sort_values(['team', 'gamedate'])
        df['rolling_win_pct_5'] = df.groupby('team')['win'].transform(
            lambda x: x.rolling(5, min_periods=1).mean()
        )
        df['rolling_off_rating_5'] = df.groupby('team')['off_rating'].transform(
            lambda x: x.rolling(5, min_periods=1).mean()
        )
        
        # Shift by 1 to avoid data leakage (don't include current game)
        df['rolling_win_pct_5'] = df.groupby('team')['rolling_win_pct_5'].shift(1)
        df['rolling_off_rating_5'] = df.groupby('team')['rolling_off_rating_5'].shift(1)
        
        print(f"   ✓ Added rolling performance metrics (5-game windows)")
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
        
        print(f"   ✓ Added opponent features and rest advantage")
        return df
    
    def _add_context_features(self, df):
        """Add contextual features (season, month, etc.)."""
        df['month'] = df['gamedate'].dt.month
        df['day_of_week'] = df['gamedate'].dt.dayofweek
        
        print(f"   ✓ Added temporal context features")
        return df


# Example usage
if __name__ == "__main__":
    engineer = NBAFeatureEngineer(
        schedule_path="/mnt/user-data/uploads/schedule.csv",
        game_data_path="/mnt/user-data/uploads/team_game_data.csv",
        locations_path="/mnt/user-data/uploads/locations.csv"
    )
    
    # Build features for all seasons
    features_df = engineer.build_features()
    
    print("\n" + "="*60)
    print("FEATURE SUMMARY")
    print("="*60)
    print(f"Total games: {len(features_df)}")
    print(f"Total features: {len(features_df.columns)}")
    print(f"\nFeature columns:")
    for col in sorted(features_df.columns):
        print(f"  - {col}")
    
    # Save to file
    output_path = "/home/claude/nba_features_dataset.csv"
    features_df.to_csv(output_path, index=False)
    print(f"\n✓ Saved features to: {output_path}")