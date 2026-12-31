import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
import requests
import yfinance as yf

MA_LEN1 = 150
MA_LEN2 = 200
ATR_MULT = 0.6
USE_SLOPE = True
SLOPE_LOOK = 10
USE_FAST_TP = True
BIAS_PCT = 35.0
FAST_TP_LEN = 20
S2_STRICT = False
BENCHMARK_TICKER = "2800.HK"
BATCH_SIZE = 80
SECTOR_CACHE_FILE = "sector_cache.json"
SECTOR_TTL_DAYS = 7
OUTPUT_JSON_FILE = "data/latest.json"
SIGNAL_HISTORY_FILE = "data/signal_history.json"

SECTOR_ZH = {
    "Technology": "科技",
    "Financial Services": "金融",
    "Consumer Cyclical": "非必需消費",
    "Consumer Defensive": "必需消費",
    "Healthcare": "醫療保健",
    "Industrials": "工業",
    "Communication Services": "電訊及媒體",
    "Real Estate": "地產",
    "Energy": "能源",
    "Utilities": "公用事業",
    "Basic Materials": "原材料",
}

FALLBACK_LIST = {
    "1810.HK": "小米集團-W", "1888.HK": "建滔積層板", "0700.HK": "騰訊控股",
    "9988.HK": "阿里巴巴-W", "3690.HK": "美團-W", "1211.HK": "比亞迪股份",
    "0981.HK": "中芯國際", "2800.HK": "盈富基金", "3033.HK": "南方恒生科技",
    "9660.HK": "地平線機械人", "1686.HK": "新意網集團", "2858.HK": "易鑫集團",
}


def get_ggt_watchlist():
    url = "https://www3.hkexnews.hk/sdw/search/mutualmarket_c.aspx?t=hk"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        resp = requests.get(url, headers=headers, timeout=20)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        watchlist = {}
        for row in soup.select("table.table tbody tr"):
            code_el = row.select_one("td.col-stock-code .mobile-list-body")
            name_el = row.select_one("td.col-stock-name .mobile-list-body")
            if code_el and name_el:
                code_raw = code_el.get_text(strip=True).zfill(5)
                name = name_el.get_text(strip=True)
                yf_ticker = (code_raw[1:] if code_raw.startswith("0") else code_raw) + ".HK"
                watchlist[yf_ticker] = name
        if len(watchlist) > 50:
            return watchlist
        raise ValueError(f"抓取數量異常 ({len(watchlist)})")
    except Exception as e:
        print(f"從港交所獲取名單失敗 ({e})，改用備用名單。")
        return FALLBACK_LIST


def load_and_update_sectors(tickers):
    cache = {}
    if os.path.exists(SECTOR_CACHE_FILE):
        try:
            with open(SECTOR_CACHE_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                cache = raw
        except Exception:
            cache = {}

    now_ts = time.time()
    ttl_sec = SECTOR_TTL_DAYS * 86400
    missing = []
    for t in tickers:
        entry = cache.get(t)
        if not isinstance(entry, dict):
            missing.append(t)
            continue
        sec = entry.get("sector", "Other")
        updated_at = float(entry.get("updated_at", 0))
        if (now_ts - updated_at) > ttl_sec or (sec == "Other" and (now_ts - updated_at) > 86400):
            missing.append(t)

    if missing:
        def fetch_one(t):
            try:
                info = yf.Ticker(t).info or {}
                return t, str(info.get("sector") or "Other")
            except Exception:
                return t, "Other"

        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(fetch_one, t) for t in missing]
            for fut in as_completed(futures):
                t, sec = fut.result()
                cache[t] = {"sector": sec, "updated_at": now_ts}

        with open(SECTOR_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)

    return {t: (cache[t]["sector"] if isinstance(cache.get(t), dict) else "Other") for t in tickers}


def get_benchmark_series():
    try:
        df_b = yf.Ticker(BENCHMARK_TICKER).history(period="2y")
        s = pd.to_numeric(df_b["Close"], errors="coerce").dropna()
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
        return s[~s.index.duplicated(keep="last")].sort_index()
    except Exception:
        return pd.Series(dtype=float)


def extract_ticker_df(data, ticker, batch_len):
    if data is None or getattr(data, "empty", True):
        return None
    if batch_len == 1:
        df_t = data.copy()
    else:
        if not isinstance(data.columns, pd.MultiIndex) or ticker not in data.columns.get_level_values(0):
            return None
        df_t = data[ticker].copy()
    if isinstance(df_t.columns, pd.MultiIndex):
        df_t.columns = df_t.columns.get_level_values(-1)
    return df_t if {"Close", "High", "Low"}.issubset(set(df_t.columns)) else None


def analyze_dataframe(ticker, name, sector_en, df, bench_close):
    try:
        df = df.copy()
        for col in ("Close", "High", "Low"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["Close", "High", "Low"])
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        if len(df) < MA_LEN2 + 15:
            return None

        close, high, low = df["Close"], df["High"], df["Low"]
        ma1 = close.rolling(MA_LEN1).mean()
        ma2 = close.rolling(MA_LEN2).mean()
        ema_tp = close.ewm(span=FAST_TP_LEN, adjust=False).mean()

        prev_close = close.shift(1)
        tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1 / 14, adjust=False).mean()

        band_top = np.maximum(ma1, ma2)
        band_bot = np.minimum(ma1, ma2)
        buy_thresh = band_top + atr * ATR_MULT
        sell_thresh = band_bot - atr * ATR_MULT
        slope_up = ma1 > ma1.shift(SLOPE_LOOK)
        slope_ok = (ma1 >= ma1.shift(SLOPE_LOOK)) if USE_SLOPE else pd.Series(True, index=df.index)
        bias = (close - ma1) / ma1.replace(0, np.nan) * 100
        is_stage2_s = (close > ma1) & slope_up & (ma1 > ma2) if S2_STRICT else (close > ma1) & slope_up

        trend = 0
        high_bias_hit = False
        last_signal, last_signal_date = "無", "-"

        closes = close.to_numpy(dtype=float)
        emas = ema_tp.to_numpy(dtype=float)
        b_threshs = np.asarray(buy_thresh, dtype=float)
        s_threshs = np.asarray(sell_thresh, dtype=float)
        s_oks = np.asarray(slope_ok, dtype=bool)
        biases = bias.to_numpy(dtype=float)
        dates = df.index.strftime("%Y-%m-%d").to_numpy()

        for i in range(MA_LEN2, len(df)):
            c, prev_c, ema_curr, ema_prev = closes[i], closes[i - 1], emas[i], emas[i - 1]
            if not (np.isfinite(c) and np.isfinite(prev_c) and np.isfinite(ema_curr) and np.isfinite(ema_prev)):
                continue
            if trend == 1 and np.isfinite(biases[i]) and biases[i] >= BIAS_PCT:
                high_bias_hit = True
            buy_cond = np.isfinite(b_threshs[i]) and (c > b_threshs[i]) and bool(s_oks[i]) and (trend != 1)
            normal_sell = np.isfinite(s_threshs[i]) and (c < s_threshs[i]) and (trend == 1)
            fast_tp_sell = USE_FAST_TP and (trend == 1) and high_bias_hit and (prev_c >= ema_prev) and (c < ema_curr)
            if buy_cond:
                trend, high_bias_hit, last_signal, last_signal_date = 1, False, "買入", dates[i]
            elif normal_sell:
                trend, high_bias_hit, last_signal, last_signal_date = -1, False, "賣出", dates[i]
            elif fast_tp_sell:
                trend, high_bias_hit, last_signal, last_signal_date = -1, False, "急升止盈", dates[i]

        n, c_now, prev_price = len(closes), closes[-1], closes[-2]
        if not (np.isfinite(c_now) and np.isfinite(prev_price) and prev_price != 0):
            return None

        r3 = (c_now / closes[-63] - 1) if (n >= 64 and closes[-63] != 0) else 0.0
        r6 = (c_now / closes[-126] - 1) if (n >= 127 and closes[-126] != 0) else r3
        r9 = (c_now / closes[-189] - 1) if (n >= 190 and closes[-189] != 0) else r6
        r12 = (c_now / closes[-252] - 1) if (n >= 253 and closes[-252] != 0) else r9
        raw_rs_score = 0.4 * r3 + 0.2 * r6 + 0.2 * r9 + 0.2 * r12

        mansfield_rs = 0.0
        if not bench_close.empty:
            stock_s = close.copy()
            stock_s.index = pd.to_datetime(stock_s.index).tz_localize(None).normalize()
            stock_s = stock_s[~stock_s.index.duplicated(keep="last")]
            aligned = pd.concat([stock_s.rename("s"), bench_close.rename("b")], axis=1).dropna()
            if len(aligned) >= 200:
                rp = aligned["s"] / aligned["b"].replace(0, np.nan)
                rp_ma = rp.rolling(200).mean()
                if pd.notna(rp_ma.iloc[-1]) and rp_ma.iloc[-1] > 0:
                    mansfield_rs = float((rp.iloc[-1] / rp_ma.iloc[-1] - 1) * 100)

        latest_date = dates[-1]
        return {
            "ticker": ticker, "name": name, "sector_zh": SECTOR_ZH.get(sector_en, "其他"),
            "price": float(c_now), "chg_pct": float((c_now - prev_price) / prev_price * 100),
            "trend": trend, "is_stage2": bool(is_stage2_s.iloc[-1]) if pd.notna(is_stage2_s.iloc[-1]) else False,
            "high_bias_hit": bool(high_bias_hit), "bias": float(biases[-1]) if np.isfinite(biases[-1]) else 0.0,
            "band_top": float(band_top.iloc[-1]) if pd.notna(band_top.iloc[-1]) else 0.0,
            "band_bot": float(band_bot.iloc[-1]) if pd.notna(band_bot.iloc[-1]) else 0.0,
            "ema_tp": float(emas[-1]) if np.isfinite(emas[-1]) else 0.0,
            "last_signal": last_signal, "last_signal_date": last_signal_date,
            "is_today_signal": (last_signal_date == latest_date),
            "raw_rs_score": float(raw_rs_score), "mansfield_rs": mansfield_rs,
            "rs_rating": 50, "sector_rs": 50,
        }
    except Exception:
        return None


def scan_all_stocks(watchlist):
    tickers = list(watchlist.keys())
    sector_map = load_and_update_sectors(tickers)
    bench_close = get_benchmark_series()
    results = []
    for i in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[i:i + BATCH_SIZE]
        try:
            data = yf.download(batch, period="2y", group_by="ticker", threads=True, progress=False, auto_adjust=False)
            for t in batch:
                df_t = extract_ticker_df(data, t, len(batch))
                if df_t is not None:
                    res = analyze_dataframe(t, watchlist[t], sector_map.get(t, "Other"), df_t, bench_close)
                    if res:
                        results.append(res)
        except Exception as e:
            print(f"批次下載錯誤: {e}")
        time.sleep(1)

    if results:
        scores = pd.Series([r["raw_rs_score"] for r in results], dtype=float)
        ranks = scores.rank(pct=True)
        for idx, r in enumerate(results):
            r["rs_rating"] = int(max(1, min(99, round(float(ranks.iloc[idx]) * 99))))
        df_sec = pd.DataFrame([{"sec": r["sector_zh"], "rs": r["rs_rating"]} for r in results])
        sec_ranks = df_sec.groupby("sec")["rs"].mean().rank(pct=True)
        sec_rs_dict = {sec: int(max(1, min(99, round(float(val) * 99)))) for sec, val in sec_ranks.items()}
        for r in results:
            r["sector_rs"] = sec_rs_dict.get(r["sector_zh"], 50)
    return results


def save_outputs(results, now_str):
    os.makedirs(os.path.dirname(OUTPUT_JSON_FILE) or ".", exist_ok=True)
    with open(OUTPUT_JSON_FILE, "w", encoding="utf-8") as f:
        json.dump({"updated_at": now_str, "count": len(results), "data": results}, f, ensure_ascii=False, indent=2)

    history = {}
    if os.path.exists(SIGNAL_HISTORY_FILE):
        try:
            with open(SIGNAL_HISTORY_FILE, "r", encoding="utf-8") as f:
                history = json.load(f)
        except Exception:
            history = {}
    history[now_str[:10]] = [
        {"ticker": r["ticker"], "name": r["name"], "signal": r["last_signal"], "signal_date": r["last_signal_date"], "rs_rating": r["rs_rating"], "is_stage2": r["is_stage2"]}
        for r in results if r["is_today_signal"]
    ]
    with open(SIGNAL_HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def generate_html(results, now_str):
    results_sorted = sorted(results, key=lambda x: (not x["is_today_signal"], not x["is_stage2"], -x["rs_rating"]))
    rows_html = ""
    for r in results_sorted:
        chg_color = "#00c853" if r["chg_pct"] >= 0 else "#ff1744"
        chg_sign = "+" if r["chg_pct"] >= 0 else ""
        rows_html += f"<tr><td>{r['ticker']} {r['name']}</td><td style='color:{chg_color}'>{r['price']:.2f} ({chg_sign}{r['chg_pct']:.2f}%)</td><td>RS {r['rs_rating']}</td><td>{r['sector_zh']}</td><td>{r['last_signal']}</td></tr>"
    html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>港股通掃描</title></head><body><h2>更新：{now_str}（共 {len(results)} 隻）</h2><table border='1'>{rows_html}</table></body></html>"
    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    hkt = timezone(timedelta(hours=8))
    now_str = datetime.now(hkt).strftime("%Y-%m-%d %H:%M HKT")
    watchlist = get_ggt_watchlist()
    results = scan_all_stocks(watchlist)
    save_outputs(results, now_str)
    generate_html(results, now_str)
    print(f"完成！共 {len(results)} 隻，已輸出 data/latest.json 與 index.html")
