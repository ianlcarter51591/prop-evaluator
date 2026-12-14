"""Dec 14 fix (NFL): last season's weight fades with ALL games played this season, not just the 8-game window."""
import sys
import types
import unittest

import numpy as np

sys.modules.setdefault("nflreadpy", types.ModuleType("nflreadpy"))
if "streamlit" not in sys.modules:
    _st = types.ModuleType("streamlit")
    _st.cache_data = _st.cache_resource = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
    _st.session_state = {}
    sys.modules["streamlit"] = _st
import multi_sport_engine as mse  # noqa: E402


class TestPriorFadeNFL(unittest.TestCase):
    def test_share_falls_with_games_played(self) -> None:
        cur, pri = np.full(8, 6.0), np.full(17, 3.0)
        old = mse.build_projection(cur, pri, "RECEPTIONS", n_prior=4.0)
        new = mse.build_projection(cur, pri, "RECEPTIONS", n_prior=4.0, n_season=13)
        self.assertAlmostEqual(old.mu, (8 * 6 + 4 * 3) / 12)
        self.assertAlmostEqual(new.mu, (13 * 6 + 4 * 3) / 17)
        self.assertGreater(new.mu, old.mu)
        self.assertEqual(new.n_current, 13)
        self.assertAlmostEqual(mse.build_projection(cur, pri, "RECEPTIONS", n_prior=4.0, n_season=5).mu, old.mu)
        self.assertGreater(mse.build_projection(np.array([]), pri, "RECEPTIONS", n_season=0).mu, 0)


if __name__ == "__main__":
    unittest.main()
