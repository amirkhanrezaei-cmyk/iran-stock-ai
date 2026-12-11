import streamlit as st
import pandas as pd
import plotly.express as px
from iran_stock_ai.market import fetch_market_watch
from iran_stock_ai.analysis import build_hybrid_scan, analyze_history
from iran_stock_ai.io_utils import read_csv_safely, prepare_market

st.set_page_config(page_title="Iran Stock AI", page_icon="📈", layout="wide")
st.markdown("""
<style>
html, body, [class*="css"] { direction: rtl; text-align: right; }
[data-testid="stSidebar"] { direction: rtl; }
div[data-testid="stMetric"] { direction: rtl; }
</style>
""", unsafe_allow_html=True)

st.title("📈 Iran Stock AI")
st.caption("نسخه اجرایی اولیه | اسکن بورس و فرابورس | تحلیل ترکیبی | فقط تحلیل، بدون معامله خودکار")

with st.sidebar:
    st.header("تنظیمات")
    source_mode = st.radio("منبع داده بازار", ["دریافت آنلاین TSETMC", "بارگذاری فایل CSV"], index=0)
    st.caption("واحد قیمت و ارزش در خروجی خام TSETMC ریال است؛ برای نمایش تومان بر ۱۰ تقسیم می‌شود.")
    st.divider()
    st.subheader("ورودی‌های تکمیلی")
    hist_file = st.file_uploader("تاریخچه قیمت CSV (اختیاری)", type=["csv"])
    fundamental_file = st.file_uploader("اطلاعات بنیادی CSV (اختیاری)", type=["csv"])
    st.caption("برای سیگنال ترکیبی معتبر، تاریخچه قیمت و داده بنیادی و جریان حقیقی/حقوقی باید تکمیل شود.")

st.info("این نسخه، زیرساخت اجرایی و اتصال اولیه بازار را فراهم می‌کند. تا وقتی داده تاریخی، بنیادی و جریان پول تکمیل نشده باشد، سیگنال قطعی صادر نمی‌شود.")

market_df = pd.DataFrame()
errors = []
if source_mode == "دریافت آنلاین TSETMC":
    if st.button("دریافت/به‌روزرسانی کل بازار", type="primary"):
        with st.spinner("در حال دریافت داده بازار از TSETMC..."):
            try:
                market_df = prepare_market(fetch_market_watch())
                st.session_state["market_df"] = market_df
                st.session_state.pop("scan_df", None)  # previous scan belongs to old data
                st.session_state["market_source_time"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            except Exception as e:
                st.error(f"اتصال بازار ناموفق بود: {e}")
                st.session_state["market_error"] = str(e)
    market_df = st.session_state.get("market_df", pd.DataFrame())
    if not market_df.empty:
        st.success(f"داده بازار دریافت شد: {len(market_df):,} نماد | آخرین دریافت: {st.session_state.get('market_source_time','')}")
    elif st.session_state.get("market_error"):
        st.warning("اتصال زنده برقرار نشده است. ممکن است دسترسی شبکه/محدودیت TSETMC یا تغییر ساختار منبع علت باشد.")
else:
    uploaded_market = st.file_uploader("فایل بازار CSV", type=["csv"], key="market_csv")
    if uploaded_market:
        try:
            market_df = prepare_market(read_csv_safely(uploaded_market))
            if st.session_state.get("market_file_id") != uploaded_market.file_id:
                st.session_state["market_file_id"] = uploaded_market.file_id
                st.session_state.pop("scan_df", None)  # previous scan belongs to old data
            st.session_state["market_df"] = market_df
            st.success(f"{len(market_df):,} ردیف بارگذاری شد.")
        except Exception as e:
            st.error(f"خواندن فایل ناموفق بود: {e}")
    market_df = st.session_state.get("market_df", market_df)

if not market_df.empty:
    st.subheader("نمای کلی بازار")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("تعداد نمادها", f"{len(market_df):,}")
    c2.metric("نمادهای مثبت", f"{(market_df['change_pct'] > 0).sum():,}" if "change_pct" in market_df else "—")
    c3.metric("نمادهای منفی", f"{(market_df['change_pct'] < 0).sum():,}" if "change_pct" in market_df else "—")
    c4.metric("ارزش معاملات (میلیارد تومان)", f"{market_df['value_irr'].fillna(0).sum()/10/1e9:,.1f}" if "value_irr" in market_df else "—")

    if "change_pct" in market_df and "value_irr" in market_df:
        chart_df = market_df.dropna(subset=["change_pct", "value_irr"]).nlargest(15, "value_irr")
        if not chart_df.empty:
            st.plotly_chart(px.bar(chart_df, x="ticker", y="change_pct", color="change_pct",
                                   title="درصد تغییر ۱۵ نماد با بیشترین ارزش معامله"), use_container_width=True)

    st.subheader("اسکنر بازار")
    history_df = pd.DataFrame()
    fundamental_df = pd.DataFrame()
    if hist_file:
        history_df = read_csv_safely(hist_file)
    if fundamental_file:
        fundamental_df = read_csv_safely(fundamental_file)
    if st.button("اجرای موتور تحلیل ترکیبی", type="primary", key="scan"):
        try:
            scan = build_hybrid_scan(market_df, history_df, fundamental_df)
            st.session_state["scan_df"] = scan
        except Exception as e:
            st.error(f"خطا در موتور تحلیل: {e}")
    scan = st.session_state.get("scan_df", pd.DataFrame())
    if not scan.empty:
        view_cols = [c for c in ["ticker","name","last_price_toman","change_pct","hybrid_score","data_completeness","implemented_coverage","signal","reason"] if c in scan]
        st.dataframe(scan[view_cols], use_container_width=True, hide_index=True)
        st.download_button("دانلود خروجی اسکن CSV", scan.to_csv(index=False).encode("utf-8-sig"),
                           file_name="iran_stock_ai_scan.csv", mime="text/csv")
        st.caption("امتیاز ترکیبی (۰ تا ۱۰۰) = درصد امتیاز کسب‌شده از ابعادی که داده دارند. "
                   "«تکمیل داده» سهم داده موجود از کل مدل ۱۰۰ امتیازی است و تا اتصال پول هوشمند و صنعت حداکثر ۶۵٪ است. "
                   "«پوشش ابعاد پیاده‌شده» سهم داده موجود از ۶۵ امتیاز فعلی است؛ پیام «بررسی خرید/خروج» فقط با پوشش حداقل ۷۰٪ صادر می‌شود. "
                   "امتیاز به‌تنهایی احتمال سود نیست.")
    else:
        st.caption("پس از دریافت داده بازار و بارگذاری فایل‌های تکمیلی، دکمه اجرای موتور تحلیل را بزنید.")

    st.subheader("جزئیات یک نماد")
    tickers = market_df["ticker"].dropna().astype(str).unique().tolist() if "ticker" in market_df else []
    selected = st.selectbox("نماد", sorted(tickers)[:5000]) if tickers else None
    if selected and not history_df.empty:
        try:
            detail = analyze_history(history_df, selected)
            st.write(detail.tail(80))
        except Exception as e:
            st.warning(f"تحلیل تاریخچه ممکن نشد: {e}")
else:
    st.markdown("### وضعیت اتصال")
    st.write("هنوز داده بازار در این نشست بارگذاری نشده است. برای شروع، «دریافت/به‌روزرسانی کل بازار» را انتخاب کنید.")
    st.write("اگر TSETMC از شبکه فعلی پاسخ نداد، فایل CSV بازار را بارگذاری کنید؛ قالب آن در `README_FA.md` توضیح داده شده است.")

with st.expander("تعریف امتیازدهی نسخه اول"):
    st.markdown("""
    - تکنیکال: ۳۰ امتیاز (روند EMA ۱۰، RSI ۸، MACD ۷، حجم ۳، نوسان ATR ۲)
    - جریان پول حقیقی/حقوقی: ۲۵ امتیاز (در این نسخه تا اتصال و اعتبارسنجی منبع، داده آن غیرفعال است)
    - بنیادی: ۲۰ امتیاز (از فایل ورودی؛ EPS، P/E، رشد فروش/سود، ROE و جریان نقد)
    - صنعت: ۱۰ امتیاز (در انتظار تکمیل طبقه‌بندی صنایع)
    - نقدشوندگی و حجم: ۱۰ امتیاز
    - شرایط بازار: ۵ امتیاز
    """)
st.caption("نسخه 2.0.0 | داده‌های عمومی TSETMC ممکن است تغییر کنند و API آن تعهد پایداری رسمی ندارد. قبل از اتکا، کیفیت داده و بک‌تست لازم است.")
