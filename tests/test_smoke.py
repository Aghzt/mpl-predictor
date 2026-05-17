"""Smoke tests — verify the pieces import and basic logic works.

Run with: pytest tests/
"""

from src.features.elo import EloConfig, EloTracker, baseline_win_prob


def test_elo_tracker_starts_at_initial():
    tracker = EloTracker()
    assert tracker.get(1) == 1500.0
    assert tracker.get(99) == 1500.0


def test_elo_update_moves_winner_up():
    tracker = EloTracker(config=EloConfig(k_factor=32, margin_multiplier=False))
    r1_after, r2_after = tracker.update(team1_id=1, team2_id=2, score1=2, score2=1)
    assert r1_after > 1500.0
    assert r2_after < 1500.0
    # Equal initial rating, K=32: each team moves by 16.
    assert abs((r1_after - 1500.0) - 16.0) < 1e-6
    assert abs((1500.0 - r2_after) - 16.0) < 1e-6


def test_baseline_win_prob_symmetric():
    p_a = baseline_win_prob(1700, 1500)
    p_b = baseline_win_prob(1500, 1700)
    assert abs(p_a + p_b - 1.0) < 1e-9
    assert p_a > 0.5


def test_baseline_win_prob_equal_ratings():
    assert baseline_win_prob(1500, 1500) == 0.5
