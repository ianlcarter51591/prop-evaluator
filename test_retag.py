"""DEF_TAG's ✅ / ⚠️ follows the picked side in NFL snapshots too."""
import unittest

import pandas as pd

import defense_tags as dt
import nfl_snapshots


class TestNflRetag(unittest.TestCase):
    def test_tracked_under_vs_soft_defense_is_against(self):
        row = {c: "" for c in nfl_snapshots.COLS}
        row.update({"PLAYER": "Cooper Kupp", "STAT": "Receptions", "SHOWN_SIDE": "Over", "TRK_SIDE": "Under",
                    "DEF_RANK": 29, "DEF_N": 32, "DEF_TAG": "✅ 🎯 Bottom 5 D vs REC"})
        d = nfl_snapshots.normalize(pd.DataFrame([row]))
        self.assertEqual(d["DEF_TAG"].iloc[0], "⚠️ 🎯 Bottom 5 D vs REC")

    def test_pick_side_priority(self):
        d = pd.DataFrame({"SHOWN_SIDE": ["Over"], "BP_SIDE": ["Under"], "TRK_SIDE": [""], "PLACED_SIDE": ["Over"]})
        self.assertEqual(dt.pick_side(d).iloc[0], "Over")


if __name__ == "__main__":
    unittest.main()
