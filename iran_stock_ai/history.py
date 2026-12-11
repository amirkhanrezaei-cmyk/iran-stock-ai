"""Automatic daily price history from TSETMC's public JSON API (cdn.tsetmc.com).

The API is unofficial and has no stability guarantee. Field names below follow the
responses of the current TSETMC site; if TSETMC changes them, parsing raises a clear error.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

from .io_utils import normalise_text
from .market import HEADERS

API_BASE = "https://cdn.tsetmc.com/api"
DAILY_URL = API_BASE + "/ClosingPrice/GetClosingPriceDailyList/{ins_code}/0"
ADJUST_URL = API_BASE + "/ClosingPrice/GetPriceAdjustList/{ins_code}"
SEARCH_URL = API_BASE + "/Instrument/GetInstrumentSearch/{query}"

HISTORY_COLUMNS = ["ticker", "date", "open", "high", "low", "close", "volume", "value_irr", "trade_count"]
# Enough candles for EMA200 plus a warm-up period.
DEFAULT_MAX_DAYS = 400

# TSETMC field -> our column. Prices are in rials.
_DAILY_FIELDS = {
    "dEven": "date",
    "priceFirst": "open",
    "priceMax": "high",
    "priceMin": "low",
    "pClosing": "close",        # قیمت پایانی
    "qTotTran5J": "volume",
    "qTotCap": "value_irr",
    "zTotTran": "trade_count",
}


def _get_json(url, session=None, timeout=20):
    http = session or requests
    response = http.get(url, headers=HEADERS, timeout=timeout)
    response.raise_for_status()
    return response.json()


def _parse_deven(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")


def parse_daily_history(payload: dict, ticker: str, max_days: int = DEFAULT_MAX_DAYS) -> pd.DataFrame:
    """Turn a GetClosingPriceDailyList response into the app's history format."""
    rows = (payload or {}).get("closingPriceDaily")
    if rows is None:
        raise ValueError("پاسخ تاریخچه TSETMC کلید closingPriceDaily ندارد؛ احتمالاً قالب منبع تغییر کرده است.")
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    missing = [k for k in _DAILY_FIELDS if k not in df.columns]
    if missing:
        raise ValueError("فیلدهای تاریخچه TSETMC ناقص است: " + ", ".join(missing))
    df = df[list(_DAILY_FIELDS)].rename(columns=_DAILY_FIELDS)
    df["date"] = _parse_deven(df["date"])
    for c in ["open", "high", "low", "close", "volume", "value_irr", "trade_count"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # Days without any trade (symbol halted) carry stale prices and would distort indicators.
    df = df[(df["trade_count"] > 0) & (df["volume"] > 0)]
    df = df.dropna(subset=["date", "close"]).drop_duplicates("date").sort_values("date")
    df = df.tail(max_days)
    df.insert(0, "ticker", normalise_text(ticker))
    return df[HISTORY_COLUMNS].reset_index(drop=True)


def parse_price_adjustments(payload: dict) -> pd.DataFrame:
    """Turn a GetPriceAdjustList response into (date, factor) rows; factor < 1 for capital increases/dividends."""
    rows = (payload or {}).get("priceAdjust") or []
    df = pd.DataFrame(rows)
    if df.empty or not {"dEven", "pClosing", "pClosingNotAdjusted"} <= set(df.columns):
        return pd.DataFrame(columns=["date", "factor"])
    df["date"] = _parse_deven(df["dEven"])
    adjusted = pd.to_numeric(df["pClosing"], errors="coerce")
    raw = pd.to_numeric(df["pClosingNotAdjusted"], errors="coerce")
    df["factor"] = adjusted / raw
    df = df[(df["factor"] > 0) & (df["factor"] < 1)].dropna(subset=["date"])
    return df[["date", "factor"]].sort_values("date").reset_index(drop=True)


def apply_adjustments(history: pd.DataFrame, adjustments: pd.DataFrame) -> pd.DataFrame:
    """Back-adjust prices before each event so capital increases/dividends don't look like crashes."""
    if history.empty or adjustments is None or adjustments.empty:
        return history
    out = history.copy()
    cumulative = pd.Series(1.0, index=out.index)
    for _, event in adjustments.iterrows():
        cumulative[out["date"] < event["date"]] *= event["factor"]
    for c in ["open", "high", "low", "close"]:
        out[c] = out[c] * cumulative
    out["volume"] = out["volume"] / cumulative  # more shares after a capital increase
    return out


def search_ins_code(ticker: str, session=None, timeout=20):
    """Find a symbol's TSETMC internal code (insCode) by its ticker; None if not found."""
    target = normalise_text(ticker)
    payload = _get_json(SEARCH_URL.format(query=requests.utils.quote(target)), session, timeout)
    for item in (payload or {}).get("instrumentSearch") or []:
        if normalise_text(item.get("lVal18AFC")) == target and item.get("insCode"):
            return str(item["insCode"])
    return None


def fetch_daily_history(ins_code: str, ticker: str, adjusted: bool = True, session=None,
                        timeout=20, max_days: int = DEFAULT_MAX_DAYS) -> pd.DataFrame:
    history = parse_daily_history(_get_json(DAILY_URL.format(ins_code=ins_code), session, timeout),
                                  ticker, max_days)
    if adjusted and not history.empty:
        try:
            adjustments = parse_price_adjustments(_get_json(ADJUST_URL.format(ins_code=ins_code), session, timeout))
        except (requests.RequestException, ValueError):
            adjustments = None  # history is still usable; it is just not adjusted
        history = apply_adjustments(history, adjustments)
    return history


def fetch_histories(symbols, adjusted: bool = True, max_workers: int = 4, timeout: int = 20,
                    max_days: int = DEFAULT_MAX_DAYS, progress=None):
    """Fetch history for many symbols.

    symbols: iterable of (ticker, ins_code or None). Missing codes are looked up by ticker.
    progress: optional callback(done, total).
    Returns (history DataFrame, {ticker: error message}).
    """
    symbols = list(symbols)
    frames, errors = [], {}
    session = requests.Session()

    def work(ticker, ins_code):
        code = ins_code or search_ins_code(ticker, session, timeout)
        if not code:
            raise ValueError("کد نماد در TSETMC پیدا نشد")
        return fetch_daily_history(code, ticker, adjusted, session, timeout, max_days)

    # A few parallel requests only: TSETMC throttles aggressive clients.
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(work, t, c): t for t, c in symbols}
        for i, future in enumerate(as_completed(futures), 1):
            ticker = futures[future]
            try:
                frame = future.result()
                if frame.empty:
                    errors[ticker] = "تاریخچه معاملاتی ندارد"
                else:
                    frames.append(frame)
            except Exception as e:  # one bad symbol must not stop the batch
                errors[ticker] = str(e)
            if progress:
                progress(i, len(symbols))
    history = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=HISTORY_COLUMNS)
    return history, errors


def merge_histories(fetched: pd.DataFrame, uploaded: pd.DataFrame) -> pd.DataFrame:
    """Combine fetched and uploaded history; uploaded data wins for tickers present in both."""
    if fetched is None or fetched.empty:
        return uploaded if uploaded is not None else pd.DataFrame()
    if uploaded is None or uploaded.empty or "ticker" not in uploaded.columns:
        return fetched
    uploaded_tickers = set(uploaded["ticker"].map(normalise_text))
    keep = fetched[~fetched["ticker"].map(normalise_text).isin(uploaded_tickers)]
    return pd.concat([keep, uploaded], ignore_index=True)
