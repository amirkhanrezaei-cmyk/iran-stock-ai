import unittest
from unittest import mock

import pandas as pd

from iran_stock_ai import history as h
from iran_stock_ai.analysis import build_hybrid_scan


def daily_row(deven, close, volume=1000, trades=10):
    return {"dEven": deven, "priceFirst": close - 5, "priceMax": close + 10, "priceMin": close - 10,
            "pClosing": close, "qTotTran5J": volume, "qTotCap": close * volume, "zTotTran": trades,
            "pDrCotVal": close, "priceYesterday": close}


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise h.requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self.payload


class FakeSession:
    """Answers TSETMC URLs from a dict of {url fragment: payload}."""
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def get(self, url, headers=None, timeout=None):
        self.calls.append(url)
        for fragment, payload in self.routes.items():
            if fragment in url:
                return FakeResponse(payload)
        return FakeResponse({}, status=404)


class TestParsing(unittest.TestCase):
    def test_parse_daily_history(self):
        payload = {"closingPriceDaily": [daily_row(20251102, 1100), daily_row(20251101, 1000),
                                         daily_row(20251103, 1100, volume=0, trades=0)]}
        df = h.parse_daily_history(payload, "سايپا")
        self.assertEqual(list(df.columns), h.HISTORY_COLUMNS)
        self.assertEqual(len(df), 2)  # halted day (no trades) dropped
        self.assertEqual(df["ticker"].iloc[0], "سایپا")
        self.assertEqual(df["date"].iloc[0], pd.Timestamp("2025-11-01"))  # sorted ascending
        self.assertEqual(df["close"].tolist(), [1000, 1100])

    def test_parse_respects_max_days(self):
        rows = [daily_row(int(d.strftime("%Y%m%d")), 1000 + i)
                for i, d in enumerate(pd.date_range("2024-01-01", periods=50))]
        df = h.parse_daily_history({"closingPriceDaily": rows}, "A", max_days=20)
        self.assertEqual(len(df), 20)
        self.assertEqual(df["close"].iloc[-1], 1049)

    def test_parse_rejects_changed_format(self):
        with self.assertRaises(ValueError):
            h.parse_daily_history({"somethingElse": []}, "A")
        with self.assertRaises(ValueError):
            h.parse_daily_history({"closingPriceDaily": [{"dEven": 20250101}]}, "A")

    def test_adjustment_halves_prices_before_capital_increase(self):
        payload = {"closingPriceDaily": [daily_row(20250101, 2000), daily_row(20250102, 2000),
                                         daily_row(20250103, 1000), daily_row(20250104, 1010)]}
        hist = h.parse_daily_history(payload, "A")
        adj = h.parse_price_adjustments({"priceAdjust": [
            {"dEven": 20250103, "pClosing": 1000, "pClosingNotAdjusted": 2000}]})
        self.assertAlmostEqual(adj["factor"].iloc[0], 0.5)
        out = h.apply_adjustments(hist, adj)
        self.assertEqual(out["close"].tolist(), [1000, 1000, 1000, 1010])
        self.assertEqual(out["volume"].tolist(), [2000, 2000, 1000, 1000])

    def test_adjustments_compound(self):
        hist = h.parse_daily_history({"closingPriceDaily": [daily_row(20250101, 400), daily_row(20250105, 100)]}, "A")
        adj = h.parse_price_adjustments({"priceAdjust": [
            {"dEven": 20250102, "pClosing": 200, "pClosingNotAdjusted": 400},
            {"dEven": 20250104, "pClosing": 100, "pClosingNotAdjusted": 200}]})
        self.assertEqual(h.apply_adjustments(hist, adj)["close"].tolist(), [100, 100])

    def test_bad_adjustment_payload_is_ignored(self):
        self.assertTrue(h.parse_price_adjustments({"priceAdjust": [{"x": 1}]}).empty)
        self.assertTrue(h.parse_price_adjustments(None).empty)


class TestFetching(unittest.TestCase):
    def setUp(self):
        rows = [daily_row(int(d.strftime("%Y%m%d")), 1000 + i)
                for i, d in enumerate(pd.date_range("2025-01-01", periods=60))]
        self.routes = {
            "GetClosingPriceDailyList/111/": {"closingPriceDaily": rows},
            "GetPriceAdjustList/111": {"priceAdjust": []},
            "GetInstrumentSearch/": {"instrumentSearch": [
                {"insCode": "999", "lVal18AFC": "فولادx"},
                {"insCode": "111", "lVal18AFC": "فولاد"}]},
        }

    def _run(self, symbols):
        session = FakeSession(self.routes)
        with mock.patch.object(h.requests, "Session", return_value=session):
            return h.fetch_histories(symbols, max_workers=2), session

    def test_fetch_with_known_code(self):
        (hist, errors), session = self._run([("فولاد", "111")])
        self.assertEqual(errors, {})
        self.assertEqual(len(hist), 60)
        self.assertFalse(any("Search" in c for c in session.calls))

    def test_fetch_looks_up_missing_code_by_exact_ticker(self):
        (hist, errors), session = self._run([("فولاد", None)])
        self.assertEqual(errors, {})
        self.assertEqual(hist["ticker"].unique().tolist(), ["فولاد"])

    def test_one_failing_symbol_does_not_stop_batch(self):
        (hist, errors), _ = self._run([("فولاد", "111"), ("ناموجود", "222")])
        self.assertEqual(hist["ticker"].unique().tolist(), ["فولاد"])
        self.assertIn("ناموجود", errors)

    def test_progress_callback(self):
        seen = []
        session = FakeSession(self.routes)
        with mock.patch.object(h.requests, "Session", return_value=session):
            h.fetch_histories([("فولاد", "111")], progress=lambda d, t: seen.append((d, t)))
        self.assertEqual(seen, [(1, 1)])

    def test_fetched_history_feeds_the_scanner(self):
        (hist, _), _ = self._run([("فولاد", "111")])
        market = pd.DataFrame({"ticker": ["فولاد"], "change_pct": [1.0], "value_irr": [1e12]})
        row = build_hybrid_scan(market, hist).iloc[0]
        self.assertNotIn("تاریخچه قیمت موجود نیست", row["reason"])
        self.assertIn("روند", row["reason"])


class TestMerge(unittest.TestCase):
    def test_uploaded_history_wins(self):
        fetched = pd.DataFrame({"ticker": ["A", "B"], "close": [1, 2]})
        uploaded = pd.DataFrame({"ticker": ["B"], "close": [99]})
        merged = h.merge_histories(fetched, uploaded).set_index("ticker")["close"].to_dict()
        self.assertEqual(merged, {"A": 1, "B": 99})

    def test_merge_with_empty_inputs(self):
        self.assertTrue(h.merge_histories(pd.DataFrame(), pd.DataFrame()).empty)
        self.assertEqual(len(h.merge_histories(pd.DataFrame({"ticker": ["A"]}), pd.DataFrame())), 1)


if __name__ == "__main__":
    unittest.main()
