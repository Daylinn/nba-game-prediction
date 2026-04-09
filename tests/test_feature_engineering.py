"""Tests for feature engineering utilities."""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from nba_prediction_features import NBAFeatureEngineer


class TestHaversine:
    """Test the haversine distance calculation."""

    def test_same_point(self):
        """Distance from a point to itself should be 0."""
        d = NBAFeatureEngineer._haversine(40.0, -74.0, 40.0, -74.0)
        assert abs(d) < 0.01

    def test_known_distance_nyc_to_la(self):
        """NYC (40.7128, -74.0060) to LA (34.0522, -118.2437) ~ 2,451 miles."""
        d = NBAFeatureEngineer._haversine(40.7128, -74.0060, 34.0522, -118.2437)
        assert 2400 < d < 2500

    def test_known_distance_boston_to_miami(self):
        """Boston (42.3601, -71.0589) to Miami (25.7617, -80.1918) ~ 1,260 miles."""
        d = NBAFeatureEngineer._haversine(42.3601, -71.0589, 25.7617, -80.1918)
        assert 1200 < d < 1320

    def test_symmetry(self):
        """Distance A->B should equal distance B->A."""
        d_ab = NBAFeatureEngineer._haversine(40.0, -74.0, 34.0, -118.0)
        d_ba = NBAFeatureEngineer._haversine(34.0, -118.0, 40.0, -74.0)
        assert d_ab == pytest.approx(d_ba, abs=0.01)

    def test_vectorized(self):
        """Should work with numpy arrays (multiple points at once)."""
        lats1 = np.array([40.0, 42.0])
        lons1 = np.array([-74.0, -71.0])
        lats2 = np.array([34.0, 25.0])
        lons2 = np.array([-118.0, -80.0])
        distances = NBAFeatureEngineer._haversine(lats1, lons1, lats2, lons2)
        assert distances.shape == (2,)
        assert all(d > 0 for d in distances)
