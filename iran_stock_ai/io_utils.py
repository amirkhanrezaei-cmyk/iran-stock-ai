import pandas as pd

MARKET_NUMERIC_COLUMNS = ["last_price_toman", "change_pct", "volume", "value_irr"]


def normalise_text(s) -> str:
    """Unify Arabic/Persian letter variants so tickers from different sources match."""
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    return str(s).replace("ي", "ی").replace("ك", "ک").replace("ى", "ی").strip()


def normalise_tickers(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df whose `ticker` column is normalised (no-op if the column is absent)."""
    if df is None or df.empty or "ticker" not in df.columns:
        return df
    out = df.copy()
    out["ticker"] = out["ticker"].map(normalise_text)
    return out


def coerce_numeric(df: pd.DataFrame, columns) -> pd.DataFrame:
    """Convert the listed columns (when present) to numbers; unreadable values become NaN."""
    out = df.copy()
    for c in columns:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def prepare_market(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise tickers and numeric columns of a market table from any source."""
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df
    return coerce_numeric(normalise_tickers(df), MARKET_NUMERIC_COLUMNS)


def read_csv_safely(file):
    try:
        file.seek(0)
    except Exception:
        pass
    try:
        return pd.read_csv(file, encoding="utf-8-sig")
    except UnicodeDecodeError:
        file.seek(0)
        return pd.read_csv(file, encoding="cp1256")
