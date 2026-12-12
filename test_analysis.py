import unittest

import numpy as np
import pandas as pd

from iran_stock_ai.analysis import (_rsi, _market_scores, _technical_score, analyze_history,
                                    build_hybrid_scan)
from iran_stock_ai.io_utils import normalise_text, prepare_market
from iran_stock_ai.market import parse_market_watch


def make_history(ticker, closes):
    n = len(closes)
    return pd.DataFrame({"ticker": [ticker] * n, "date": pd.date_range("2025-01-01", periods=n),
                         "open": closes, "high": [x + 2 for x in closes], "low": [x - 2 for x in closes],
                         "close": closes, "volume": [1000] * n})


class TestMarketParser(unittest.TestCase):
    def test_marketwatch_parser(self):
        row = "123,isin,فولاد,فولاد مبارکه,120000,1000,1010,900,120,10000,10000000,800,1100,950,100,20,500,1,1,1100,800,100,0,0,0,0"
        # Real payloads are "<header>@<market state>@<instruments>@<order book>@..."
        payload = "x@y@" + row + "@z"
        df = parse_market_watch(payload)
        self.assertEqual(df.iloc[0]["ticker"], "فولاد")
        self.assertAlmostEqual(df.iloc[0]["change_pct"], (1000 / 950 - 1) * 100)

    def test_parser_normalises_arabic_letters(self):
        row = "1,isin,سايپا,سايپا,0,1000,1010,900,1,1,1,1,1,950,1,1,1,1,1,1,1,1,0,0,0,0"
        df = parse_market_watch("x@y@" + row)
        self.assertEqual(df.iloc[0]["ticker"], "سایپا")


class TestIndicators(unittest.TestCase):
    def test_history_indicators(self):
        out = analyze_history(make_history("ABC", list(range(100, 180))), "ABC")
        self.assertIn("rsi14", out.columns)
        self.assertIn("ema50", out.columns)

    def test_rsi_without_losses_is_100(self):
        rsi = _rsi(pd.Series(np.linspace(100, 130, 60)))
        self.assertEqual(rsi.iloc[-1], 100.0)

    def test_rsi_flat_is_neutral(self):
        self.assertEqual(_rsi(pd.Series([100.0] * 30)).iloc[-1], 50.0)


class TestNormalisation(unittest.TestCase):
    def test_normalise_text(self):
        self.assertEqual(normalise_text(" سايپا "), "سایپا")
        self.assertEqual(normalise_text("كگل"), "کگل")
        self.assertEqual(normalise_text(None), "")

    def test_prepare_market_coerces_numbers(self):
        m = prepare_market(pd.DataFrame({"ticker": ["سايپا"], "change_pct": ["1.5"], "value_irr": ["x"]}))
        self.assertEqual(m.loc[0, "ticker"], "سایپا")
        self.assertEqual(m.loc[0, "change_pct"], 1.5)
        self.assertTrue(pd.isna(m.loc[0, "value_irr"]))


class TestHybridScan(unittest.TestCase):
    def test_empty_market_returns_empty_frame(self):
        out = build_hybrid_scan(pd.DataFrame(columns=["ticker"]))
        self.assertTrue(out.empty)
        self.assertIn("hybrid_score", out.columns)
        self.assertTrue(build_hybrid_scan(None).empty)

    def test_arabic_yeh_tickers_match_across_files(self):
        market = pd.DataFrame({"ticker": ["سایپا"], "change_pct": [1.0], "value_irr": [1e9]})
        fundamentals = pd.DataFrame({"ticker": ["سايپا"], "eps": [10]})
        history = make_history("سايپا", list(range(100, 160)))
        row = build_hybrid_scan(market, history, fundamentals).iloc[0]
        self.assertIn("داده بنیادی برای 1 شاخص", row["reason"])
        self.assertNotIn("تاریخچه‌ای وجود ندارد", row["reason"])

    def test_market_csv_without_value_column(self):
        market = pd.DataFrame({"ticker": ["A", "B"], "change_pct": ["1", "-1"]})
        out = build_hybrid_scan(market)
        self.assertEqual(len(out), 2)

    def test_market_score_uses_breadth_and_reaches_max(self):
        market = pd.DataFrame({"ticker": ["A", "B", "C"], "change_pct": [5.0, 1.0, 2.0]})
        scores = _market_scores(market)
        self.assertAlmostEqual(scores.max(), 5.0)  # all positive + above average
        self.assertAlmostEqual(scores.min(), 3.0)  # all positive, below average
        weak = _market_scores(pd.DataFrame({"change_pct": [-1.0, -2.0, np.nan]}))
        self.assertAlmostEqual(weak.iloc[0], 2.0)
        self.assertTrue(pd.isna(weak.iloc[2]))


    def test_completeness_is_out_of_full_model(self):
        market = pd.DataFrame({"ticker": ["A", "B"], "change_pct": [1.0, -1.0], "value_irr": [1e9, 2e9]})
        fundamentals = pd.DataFrame({"ticker": ["A"], "eps": [10]})
        history = make_history("A", list(range(100, 160)))
        out = build_hybrid_scan(market, history, fundamentals).set_index("ticker")
        # A has every implemented dimension: 65 of 100 designed points, 100% of implemented ones.
        self.assertEqual(out.loc["A", "data_completeness"], 65.0)
        self.assertEqual(out.loc["A", "implemented_coverage"], 100.0)
        self.assertNotEqual(out.loc["A", "signal"], "داده ناکافی")
        # B has only liquidity + market: 15 of 100, 23% of implemented -> no review signal.
        self.assertEqual(out.loc["B", "data_completeness"], 15.0)
        self.assertAlmostEqual(out.loc["B", "implemented_coverage"], 23.1)
        self.assertEqual(out.loc["B", "signal"], "داده ناکافی")
        self.assertTrue((out["hybrid_score"].dropna() <= 100).all())


class TestAtrScoring(unittest.TestCase):
    def _score(self, swing):
        closes = list(np.linspace(100, 130, 60))
        h = make_history("A", closes)
        h["high"] = h["close"] + swing
        h["low"] = h["close"] - swing
        return _technical_score(h, "A")

    def test_low_volatility_scores_higher(self):
        calm_score, calm_reason = self._score(0.5)
        wild_score, wild_reason = self._score(10)
        self.assertEqual(calm_score - wild_score, 2)
        self.assertIn("نوسان کنترل‌شده", calm_reason)
        self.assertIn("نوسان بالا", wild_reason)

    def test_technical_score_max_is_30(self):
        score, _ = self._score(0.5)
        self.assertLessEqual(score, 30)


if __name__ == "__main__":
    unittest.main()
