#!/usr/bin/env python3
"""
MÓDULO V3: EVENT BUILDER NORMALIZADO POR VOLATILIDAD (ATR-SCALED / CROSS-SECTIONAL)
Resuelve el sesgo transversal ("AMD vs Walmart"):
  - En lugar de exigir porcentajes fijos iguales para una eléctrica/consumo (ATR ~1.1%)
    y una semiconductora (ATR ~4.5%), todas las distancias y caídas se expresan en
    MÚLTIPLOS DE LA VOLATILIDAD PROPIA DE CADA ACCIÓN (ATR_14% = ATR_14 / Close * 100).
  - Simula de forma 100% causal para cada evento la gestión exacta de cartera:
    Stop = min(L_climax, min_low_since) - 0.5*ATR | TP1 = +1.5R (50% + BE) | TP2 = +3.0R (50%) | T_max = 40d.
"""
import os
import sys
import time
import numpy as np
import pandas as pd

BASE = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000"
sys.path.append(os.path.join(BASE, "02_FEATURE_ENGINEERING"))
from event_builder_v2 import load_prices, spy_context, compute_features, UNIVERSE

OUT_B_V3 = os.path.join(BASE, "02_FEATURE_ENGINEERING", "events_B_v3_atr.csv")


def raw_climax_mask_v3(df, f):
    """
    Fase 1 Adaptativa por Volatilidad:
      - Caída en 20 días <= -3.5 * ATR_base (para WMT con ATR 1.2% es -4.2%; para AMD con ATR 4.5% es -15.8%)
        y al menos -5.0% nominal para evitar micro-ruido.
      - Pico de volumen >= 2.0x media de 60d y Z-Score >= 2.0.
      - Precio en el tercio inferior del rango de 20 días.
    """
    atr_pct_base = f["atr_pct"].shift(3).rolling(20, min_periods=5).median().clip(lower=0.7)
    drop20_in_atr = f["drop_20d"] / atr_pct_base

    cond = (
        (f["history_days"] >= 252) &
        (df["close"] >= 5.0) &
        (f["dollar_vol20_m"] >= 20.0) &
        (f["vol_ratio"] >= 2.0) &
        (drop20_in_atr <= -3.5) &
        (f["drop_20d"] <= -5.0)
    )
    return cond, atr_pct_base, drop20_in_atr


def simulate_active_trade(arr_o, arr_h, arr_l, arr_c, entry_idx, stop_price, max_hold=40):
    """
    Ejecución causal al día siguiente (entry_idx + 1) en Open:
      - TP1 = +1.5R (vende 50%, sube Stop a Break-Even = entry_price)
      - TP2 = +3.0R (vende 50% restante)
      - Salida máxima a los 40 días al cierre.
    """
    n = len(arr_c)
    if entry_idx + 1 >= n:
        return np.nan, np.nan, np.nan, np.nan, "LIVE"

    entry_price = float(arr_o[entry_idx + 1])
    if entry_price <= stop_price:
        risk_ref = float(arr_c[entry_idx] - stop_price)
        if risk_ref <= 0:
            return np.nan, np.nan, np.nan, np.nan, "INVALID"
        stop_price = entry_price - risk_ref

    risk = entry_price - stop_price
    risk_pct = (risk / entry_price) * 100.0
    if risk_pct <= 0.3 or risk_pct > 30.0:
        return np.nan, np.nan, np.nan, np.nan, "INVALID"

    tp1 = entry_price + 1.5 * risk
    tp2 = entry_price + 3.0 * risk

    tp1_hit = False
    curr_stop = stop_price
    end_idx = min(entry_idx + max_hold, n - 1)

    for j in range(entry_idx + 1, end_idx + 1):
        lo = float(arr_l[j])
        hi = float(arr_h[j])
        days_held = j - entry_idx

        if lo <= curr_stop:
            if not tp1_hit:
                return -1.0, -risk_pct, risk_pct, days_held, "STOP"
            else:
                return +0.75, 0.75 * risk_pct, risk_pct, days_held, "TP1_BE"

        if hi >= tp2:
            return +2.25, 2.25 * risk_pct, risk_pct, days_held, "TP2_FULL"

        if hi >= tp1 and not tp1_hit:
            tp1_hit = True
            curr_stop = entry_price

    # Salida por tiempo en end_idx
    last_c = float(arr_c[end_idx])
    r_rem = (last_c - entry_price) / risk
    days_held = end_idx - entry_idx
    if tp1_hit:
        total_r = 0.5 * 1.5 + 0.5 * r_rem
        return total_r, total_r * risk_pct, risk_pct, days_held, "TP1_TIME"
    else:
        return r_rem, r_rem * risk_pct, risk_pct, days_held, "TIME"


def main():
    t0 = time.time()
    uni = pd.read_csv(UNIVERSE)
    meta = uni.set_index("symbol")
    spy = load_prices("SPY")
    ctx = spy_context(spy)

    events = []
    scanned = 0

    for ticker in uni["symbol"]:
        df = load_prices(ticker)
        if df is None or len(df) < 300:
            continue
        scanned += 1
        sector = str(meta.loc[ticker, "sector"]) if ticker in meta.index else "N/A"

        f = compute_features(df, ctx)
        mask, atr_base_s, drop20_atr_s = raw_climax_mask_v3(df, f)
        raw_idx = np.flatnonzero(mask.values)
        if len(raw_idx) == 0:
            continue

        # De-clustering de clímax a 10 sesiones
        climax_idx = []
        last_i = -999
        for i in raw_idx:
            if i - last_i >= 10:
                climax_idx.append(i)
                last_i = i

        n = len(df)
        arr_o = df["open"].values
        arr_h = df["high"].values
        arr_l = df["low"].values
        arr_c = df["close"].values
        arr_v = df["volume"].values
        dates = df.index

        atr_arr = f["atr14"].values
        atr_pct_arr = np.clip(f["atr_pct"].values, 0.7, 15.0)
        atr_base_arr = atr_base_s.values
        drop20_atr_arr = drop20_atr_s.values
        drop52w_arr = f["drop_52w"].values
        rsi_arr = f["rsi14"].values
        vol_ratio_arr = f["vol_ratio"].values
        ret1d_arr = f["ret_1d"].values
        close_loc_arr = f["close_loc"].values
        spy_above200_arr = f["spy_above_ema200"].values
        spy_drop20_arr = f["spy_drop_20d"].values

        last_retest_idx = -999
        for i in climax_idx:
            c_low = float(arr_l[i])
            c_vol = float(arr_v[i])
            c_atr_pct = float(atr_base_arr[i]) if not np.isnan(atr_base_arr[i]) else float(atr_pct_arr[i])
            c_rsi = float(rsi_arr[i])
            c_drop20_atr = float(drop20_atr_arr[i])

            end_search = min(i + 30, n - 1)
            for k in range(i + 7, end_search + 1):
                if k - last_retest_idx < 10:
                    continue

                curr_c = float(arr_c[k])
                curr_v = float(arr_v[k])
                curr_atr = float(atr_arr[k])
                curr_atr_pct = float(atr_pct_arr[k])

                # Verificar que el soporte no se haya destruido en términos de su propio ATR (máx -3.0 ATR al cierre)
                min_close_since = float(arr_c[i + 1 : k + 1].min())
                break_in_atr = ((min_close_since / c_low - 1.0) * 100.0) / curr_atr_pct
                if break_in_atr < -3.0:
                    break

                dist_floor_pct = (curr_c / c_low - 1.0) * 100.0
                dist_floor_atr = dist_floor_pct / curr_atr_pct
                dry_ratio = curr_v / c_vol if c_vol > 0 else 1.0

                # Ventana base amplia en unidades de ATR: entre -1.2 ATR y +2.0 ATR del suelo, y secado <= 50%
                if (-1.2 <= dist_floor_atr <= 2.0) and (dry_ratio <= 0.50):
                    min_low_since = float(arr_l[i + 1 : k + 1].min())
                    ref_floor = min(c_low, min_low_since)
                    stop_price = ref_floor - 0.5 * curr_atr
                    if curr_c <= stop_price:
                        continue

                    max_high_before = float(arr_h[i + 1 : k].max()) if k > i + 1 else float(arr_h[i])
                    rally_pct = (max_high_before / c_low - 1.0) * 100.0
                    rally_atr = rally_pct / curr_atr_pct

                    undercut_pct = (min_low_since / c_low - 1.0) * 100.0
                    undercut_atr = undercut_pct / curr_atr_pct

                    drop52w_pct = float(drop52w_arr[k])
                    drop52w_atr = drop52w_pct / curr_atr_pct

                    rsi_div = float(rsi_arr[k]) - c_rsi
                    day_ret_atr = float(ret1d_arr[k]) / curr_atr_pct

                    sim_r, sim_ret_pct, risk_pct, trade_days, outcome = simulate_active_trade(
                        arr_o, arr_h, arr_l, arr_c, k, stop_price, max_hold=40
                    )
                    if outcome == "INVALID":
                        continue

                    events.append({
                        "ticker": ticker,
                        "sector": sector,
                        "date": dates[k].strftime("%Y-%m-%d"),
                        "climax_date": dates[i].strftime("%Y-%m-%d"),
                        "days_since_climax": k - i,
                        "close": round(curr_c, 4),
                        "climax_low": round(c_low, 4),
                        "stop_loss": round(stop_price, 4),
                        "atr_pct": round(curr_atr_pct, 3),
                        "c_atr_pct": round(c_atr_pct, 3),
                        "c_vol_ratio": round(float(vol_ratio_arr[i]), 2),
                        "c_drop20_atr": round(c_drop20_atr, 2),
                        "drop_52w_pct": round(drop52w_pct, 2),
                        "drop52w_atr": round(drop52w_atr, 2),
                        "rally_pct": round(rally_pct, 2),
                        "rally_atr": round(rally_atr, 2),
                        "dist_floor_pct": round(dist_floor_pct, 2),
                        "dist_floor_atr": round(dist_floor_atr, 2),
                        "undercut_pct": round(undercut_pct, 2),
                        "undercut_atr": round(undercut_atr, 2),
                        "dry_ratio": round(dry_ratio, 3),
                        "rsi_div": round(rsi_div, 2),
                        "close_loc": round(float(close_loc_arr[k]), 2),
                        "day_ret_atr": round(day_ret_atr, 2),
                        "spy_above200": int(spy_above200_arr[k]),
                        "spy_drop20": round(float(spy_drop20_arr[k]), 2),
                        "risk_pct": round(risk_pct, 2) if pd.notna(risk_pct) else np.nan,
                        "sim_R": round(sim_r, 4) if pd.notna(sim_r) else np.nan,
                        "sim_ret": round(sim_ret_pct, 3) if pd.notna(sim_ret_pct) else np.nan,
                        "trade_days": trade_days,
                        "outcome": outcome,
                    })
                    last_retest_idx = k
                    break

    df_out = pd.DataFrame(events)
    df_out.to_csv(OUT_B_V3, index=False)
    print(f"Escaneadas {scanned} acciones en {time.time() - t0:.1f}s -> Generados {len(df_out)} eventos V3 (ATR-Normalized).")


if __name__ == "__main__":
    main()
