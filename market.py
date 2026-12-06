import requests
import pandas as pd

URL = "https://old.tsetmc.com/tsev2/data/MarketWatchInit.aspx?h=0&r=0"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
    "Accept": "*/*",
    "Referer": "https://www.tsetmc.com/"
}

def _to_float(x):
    try:
        return float(str(x).strip()) if str(x).strip() not in ("", "None", "null") else None
    except Exception:
        return None

def _normalise(s):
    return str(s or "").replace("ي", "ی").replace("ك", "ک").strip()

def parse_market_watch(payload: str) -> pd.DataFrame:
    parts = payload.split("@")
    if len(parts) < 3:
        raise ValueError("ساختار پاسخ MarketWatchInit قابل تشخیص نیست.")
    rows = []
    for line in parts[2].split(";"):
        cols = line.strip().split(",")
        if len(cols) < 26:
            continue
        try:
            ins_code = cols[0].strip()
            ticker = _normalise(cols[2])
            name = _normalise(cols[3])
            last_price = _to_float(cols[6])  # pl
            close_price = _to_float(cols[5]) # pc
            prev_price = _to_float(cols[13]) # py
            volume = _to_float(cols[9])
            value = _to_float(cols[10])
            trade_count = _to_float(cols[8])
            eps = _to_float(cols[14])
            if not ticker or not ins_code:
                continue
            change_pct = ((close_price / prev_price) - 1) * 100 if close_price and prev_price else None
            rows.append({
                "ins_code": ins_code, "ticker": ticker, "name": name,
                "last_price_irr": last_price, "close_price_irr": close_price,
                "prev_price_irr": prev_price, "last_price_toman": last_price / 10 if last_price else None,
                "volume": volume, "value_irr": value, "trade_count": trade_count,
                "eps_tsetmc": eps, "change_pct": change_pct,
                "flow": cols[17].strip(), "source": "TSETMC MarketWatch"
            })
        except (IndexError, ValueError):
            continue
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("پاسخ دریافت شد اما ردیف قابل‌خواندن پیدا نشد؛ احتمالاً قالب منبع تغییر کرده است.")
    return df.drop_duplicates(subset=["ins_code"]).reset_index(drop=True)

def fetch_market_watch(timeout=25) -> pd.DataFrame:
    response = requests.get(URL, headers=HEADERS, timeout=timeout)
    response.raise_for_status()
    response.encoding = response.apparent_encoding or "utf-8"
    return parse_market_watch(response.text)
