import unittest
import pandas as pd
from iran_stock_ai.market import parse_market_watch
from iran_stock_ai.analysis import analyze_history

class TestCore(unittest.TestCase):
    def test_marketwatch_parser(self):
        row = "123,isin,فولاد,فولاد مبارکه,120000,1000,1010,900,120,10000,10000000,800,1100,950,100,20,500,1,1,1100,800,100,0,0,0,0"
        payload = "@x@y@" + row + "@z"
        df = parse_market_watch(payload)
        self.assertEqual(df.iloc[0]["ticker"], "فولاد")
        self.assertAlmostEqual(df.iloc[0]["change_pct"], (1000/950-1)*100)

    def test_history_indicators(self):
        n = 80
        close = list(range(100, 100+n))
        h = pd.DataFrame({"ticker":["ABC"]*n,"date":pd.date_range("2025-01-01",periods=n),
                          "open":close,"high":[x+2 for x in close],"low":[x-2 for x in close],
                          "close":close,"volume":[1000]*n})
        out = analyze_history(h,"ABC")
        self.assertIn("rsi14",out.columns)
        self.assertIn("ema50",out.columns)

if __name__ == "__main__":
    unittest.main()
