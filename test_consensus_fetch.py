"""NFL odds client: the 10-book consensus request, and the fallback to DraftKings + Pinnacle if a book key is refused."""
import unittest
from unittest.mock import MagicMock, patch

import consensus
import odds_api_client


def resp(status=200, payload=None):
    r = MagicMock()
    r.status_code, r.headers, r.text = status, {"x-requests-remaining": "450"}, "bad"
    r.json.return_value = payload or {"bookmakers": []}
    return r


class TestNflConsensusFetch(unittest.TestCase):
    def test_falls_back_to_two_books_when_refused(self):
        with patch.object(odds_api_client.requests, "get", side_effect=[resp(422), resp(422), resp(200)]) as get:
            board, left = odds_api_client.fetch_prop_board("NFL", "e1", "Passing Yards", consensus.CONSENSUS_BOOKS, "KEY")
        self.assertEqual(get.call_count, 3)
        self.assertEqual(get.call_args_list[0][1]["params"]["bookmakers"], consensus.books_param(True))
        self.assertEqual(get.call_args[1]["params"]["bookmakers"], "draftkings,pinnacle")
        self.assertEqual(left, 450)

    def test_no_fallback_for_draftkings_only(self):
        with patch.object(odds_api_client.requests, "get", side_effect=[resp(422), resp(422)]):
            with self.assertRaises(odds_api_client.OddsApiError):
                odds_api_client.fetch_prop_board("NFL", "e1", "Passing Yards", ("draftkings",), "KEY")


if __name__ == "__main__":
    unittest.main()
