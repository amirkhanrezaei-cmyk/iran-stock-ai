import numpy as np
import pandas as pd

def _rsi(s, period=14):
    d = s.diff()
    gain = d.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100/(1+rs)

def analyze_history(history: pd.DataFrame, ticker: str) -> pd.DataFrame:
    required = {"ticker","date","open","high","low","close","volume"}
    missing = required - set(history.columns)
    if missing:
        raise ValueError("ستون‌های تاریخچه ناقص است: " + ", ".join(sorted(missing)))
    d = history[history["ticker"].astype(str).str.strip() == str(ticker).strip()].copy()
    if d.empty:
        raise ValueError("برای این نماد تاریخچه‌ای وجود ندارد.")
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    for c in ["open","high","low","close","volume"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["date","high","low","close"]).sort_values("date")
    d["ema20"] = d.close.ewm(span=20, adjust=False).mean()
    d["ema50"] = d.close.ewm(span=50, adjust=False).mean()
    d["ema200"] = d.close.ewm(span=200, adjust=False).mean()
    d["rsi14"] = _rsi(d.close)
    e12 = d.close.ewm(span=12, adjust=False).mean()
    e26 = d.close.ewm(span=26, adjust=False).mean()
    d["macd"] = e12 - e26
    d["macd_signal"] = d.macd.ewm(span=9, adjust=False).mean()
    prev_close = d.close.shift(1)
    tr = pd.concat([(d.high-d.low), (d.high-prev_close).abs(), (d.low-prev_close).abs()], axis=1).max(axis=1)
    d["atr14"] = tr.rolling(14).mean()
    d["volume_ma20"] = d.volume.rolling(20).mean()
    return d

def _technical_score(history, ticker):
    if history.empty:
        return None, "تاریخچه قیمت موجود نیست"
    try:
        d = analyze_history(history, ticker)
        if len(d) < 30:
            return None, "حداقل ۳۰ کندل برای تحلیل تکنیکال لازم است"
        x = d.iloc[-1]
        score = 0
        reasons = []
        if x.close > x.ema20 > x.ema50:
            score += 10; reasons.append("روند کوتاه‌مدت مثبت")
        elif x.close < x.ema20 < x.ema50:
            score += 0; reasons.append("روند کوتاه‌مدت منفی")
        else:
            score += 5; reasons.append("روند ترکیبی")
        if pd.notna(x.rsi14):
            if 50 <= x.rsi14 <= 68: score += 8; reasons.append("RSI در محدوده مومنتوم مناسب")
            elif 42 <= x.rsi14 < 50: score += 4
            elif x.rsi14 > 75: score += 2; reasons.append("ریسک اشباع خرید")
            else: score += 1
        if x.macd > x.macd_signal:
            score += 8; reasons.append("MACD مثبت")
        else:
            score += 2
        if pd.notna(x.volume_ma20) and x.volume_ma20 > 0 and x.volume >= x.volume_ma20:
            score += 4; reasons.append("حجم بالاتر از میانگین")
        return min(score,30), "، ".join(reasons)
    except Exception as e:
        return None, f"خطای تاریخچه: {e}"

def _fundamental_score(row):
    fields = ["eps","pe","sales_growth_yoy","profit_growth_yoy","roe","operating_cashflow"]
    if not any(pd.notna(row.get(f)) for f in fields):
        return None, "داده بنیادی موجود نیست"
    score = 0
    used = 0
    if pd.notna(row.get("eps")):
        used += 1; score += 4 if row["eps"] > 0 else 0
    if pd.notna(row.get("pe")):
        used += 1; score += 4 if 0 < row["pe"] < 15 else (2 if 15 <= row["pe"] <= 25 else 0)
    if pd.notna(row.get("sales_growth_yoy")):
        used += 1; score += 4 if row["sales_growth_yoy"] > 20 else (2 if row["sales_growth_yoy"] > 0 else 0)
    if pd.notna(row.get("profit_growth_yoy")):
        used += 1; score += 3 if row["profit_growth_yoy"] > 20 else (1 if row["profit_growth_yoy"] > 0 else 0)
    if pd.notna(row.get("roe")):
        used += 1; score += 3 if row["roe"] > 15 else (1 if row["roe"] > 0 else 0)
    if pd.notna(row.get("operating_cashflow")):
        used += 1; score += 2 if row["operating_cashflow"] > 0 else 0
    return min(score,20), f"داده بنیادی برای {used} شاخص"

def build_hybrid_scan(market, history=None, fundamentals=None):
    history = history if history is not None else pd.DataFrame()
    fundamentals = fundamentals if fundamentals is not None else pd.DataFrame()
    f = fundamentals.copy()
    if not f.empty:
        if "ticker" not in f.columns:
            raise ValueError("فایل بنیادی باید ستون ticker داشته باشد.")
        for c in ["eps","pe","sales_growth_yoy","profit_growth_yoy","roe","operating_cashflow"]:
            if c in f:
                f[c] = pd.to_numeric(f[c], errors="coerce")
        f = f.drop_duplicates("ticker").set_index("ticker")
    out = []
    for _, m in market.iterrows():
        ticker = str(m.get("ticker",""))
        ts, tr = _technical_score(history, ticker)
        fr = f.loc[ticker].to_dict() if not f.empty and ticker in f.index else {}
        fs, freason = _fundamental_score(fr)
        # Liquidity (10): only relative to the scanned universe; not an absolute liquidity guarantee.
        val = pd.to_numeric(m.get("value_irr"), errors="coerce")
        values = pd.to_numeric(market.get("value_irr"), errors="coerce")
        liq = 10 * (values.rank(pct=True).loc[m.name] if pd.notna(val) and len(values) else np.nan)
        # Market context (5): provisional breadth proxy; explicitly not a full market-regime model.
        breadth = pd.to_numeric(market.get("change_pct"), errors="coerce").mean()
        ms = 3 if pd.notna(m.get("change_pct")) and m.get("change_pct") > 0 else (1 if pd.notna(m.get("change_pct")) else None)
        components = [("technical",ts,30),("fundamental",fs,20),("liquidity",liq,10),("market",ms,5)]
        available = [(v,w) for _,v,w in components if v is not None and pd.notna(v)]
        possible = sum(w for _,v,w in components if v is not None and pd.notna(v))
        completeness = (possible / 65) * 100
        score = (sum(v for v,w in available) / possible * 65) if possible else np.nan
        # The 25-point smart-money + 10-point sector components are intentionally missing.
        # Do not issue BUY/SELL while these required hybrid dimensions are unavailable.
        signal = "داده ناکافی"
        if completeness >= 70 and pd.notna(score):
            if score >= 55 and ts is not None and fs is not None:
                signal = "بررسی خرید"
            elif score <= 25:
                signal = "بررسی خروج"
            else:
                signal = "انتظار"
        reasons = [x for x in [tr, freason] if x]
        out.append({
            "ticker": ticker, "name": m.get("name"),
            "last_price_toman": m.get("last_price_toman"),
            "change_pct": m.get("change_pct"),
            "hybrid_score": round(float(score),1) if pd.notna(score) else None,
            "data_completeness": round(float(completeness),1),
            "signal": signal,
            "reason": " | ".join(reasons),
            "smart_money_status": "در انتظار اتصال داده حقیقی/حقوقی",
            "sector_status": "در انتظار طبقه‌بندی صنعت"
        })
    return pd.DataFrame(out).sort_values(["hybrid_score","data_completeness"], ascending=False, na_position="last")
