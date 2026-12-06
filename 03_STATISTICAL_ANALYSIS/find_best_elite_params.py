#!/usr/bin/env python3
"""
FIND BEST ELITE PARAMS (CON SIMULACIÓN EXACTA TP1 1.5R + BE / TP2 3.0R)
Evalúa sobre los 6,834 eventos de Fase 2 tanto el trade clásico como el trade con gestión TP1/TP2,
y busca las combinaciones de parámetros verdaderamente ganadoras.
"""
import os
import numpy as np
import pandas as pd

BASE = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000"
FILE_B = os.path.join(BASE, "02_FEATURE_ENGINEERING", "events_B_retest.csv")
CACHE = os.path.join(BASE, "01_DATA", "cache")


def simulate_tp1_tp2_on_events(df):
    """Simula exactamente la regla de la cartera:
    - Stop = ref_low - 0.5 ATR (ya guardado implícitamente en entry y risk_pct)
    - TP1 = +1.5R (cierra 50%, mueve stop a Break-Even)
    - TP2 = +3.0R (cierra 50% restante)
    - Salida por tiempo = 40 días
    """
    tickers = df["ticker"].unique()
    price_cache = {}
    for t in tickers:
        p = os.path.join(CACHE, f"{t}.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            d.columns = [c.lower() for c in d.columns]
            d["date"] = pd.to_datetime(d["date"], utc=True).dt.tz_convert(None).dt.normalize()
            d = d.drop_duplicates("date").sort_values("date").reset_index(drop=True)
            price_cache[t] = d

    sim_ret = []
    sim_R = []
    sim_outcome = []

    for idx, row in df.iterrows():
        t = row["ticker"]
        if t not in price_cache or pd.isna(row["entry"]) or pd.isna(row["risk_pct"]) or row["risk_pct"] <= 0:
            sim_ret.append(np.nan)
            sim_R.append(np.nan)
            sim_outcome.append("invalido")
            continue

        d = price_cache[t]
        dt = pd.to_datetime(row["date"])
        m = d.index[d["date"] == dt]
        if len(m) == 0:
            sim_ret.append(np.nan)
            sim_R.append(np.nan)
            sim_outcome.append("invalido")
            continue
        i0 = m[0]
        n = len(d)
        if i0 + 1 >= n:
            sim_ret.append(np.nan)
            sim_R.append(np.nan)
            sim_outcome.append("live")
            continue

        entry = d["open"].iloc[i0 + 1]
        risk_pct = row["risk_pct"]
        risk_dollars = entry * (risk_pct / 100.0)
        stop = entry - risk_dollars
        tp1 = entry + 1.5 * risk_dollars
        tp2 = entry + 3.0 * risk_dollars

        if entry <= stop or risk_dollars <= 0:
            sim_ret.append(np.nan)
            sim_R.append(np.nan)
            sim_outcome.append("invalido")
            continue

        o_arr = d["open"].values
        h_arr = d["high"].values
        l_arr = d["low"].values
        c_arr = d["close"].values

        tp1_hit = False
        cur_stop = stop
        realized_R = 0.0
        outcome = "TIEMPO"

        end_idx = min(i0 + 40, n - 1)
        for k in range(i0 + 1, end_idx + 1):
            # Check stop first (conservative)
            low_k = l_arr[k]
            open_k = o_arr[k]
            high_k = h_arr[k]

            if open_k <= cur_stop:
                exit_px = open_k
                r_rem = (exit_px - entry) / risk_dollars
                if tp1_hit:
                    realized_R += 0.5 * r_rem
                    outcome = "TP1_Y_BE"
                else:
                    realized_R = r_rem
                    outcome = "STOP_LOSS"
                break

            if low_k <= cur_stop:
                exit_px = cur_stop
                r_rem = (exit_px - entry) / risk_dollars
                if tp1_hit:
                    realized_R += 0.5 * r_rem
                    outcome = "TP1_Y_BE"
                else:
                    realized_R = r_rem
                    outcome = "STOP_LOSS"
                break

            # Check TP2
            if high_k >= tp2:
                if tp1_hit:
                    realized_R += 0.5 * 3.0
                else:
                    realized_R = 0.5 * 1.5 + 0.5 * 3.0  # 2.25R
                outcome = "TP2_FULL"
                break

            # Check TP1
            if not tp1_hit and high_k >= tp1:
                tp1_hit = True
                realized_R += 0.5 * 1.5  # +0.75R asegurados
                cur_stop = entry         # Break-even

        else:
            # Salida por tiempo en end_idx
            exit_px = c_arr[end_idx]
            r_rem = (exit_px - entry) / risk_dollars
            if tp1_hit:
                realized_R += 0.5 * r_rem
                outcome = "TP1_Y_TIEMPO"
            else:
                realized_R = r_rem
                outcome = "TIEMPO"

        # Descontar comisión (~0.10% total)
        ret_pct = realized_R * risk_pct - 0.10
        realized_R_net = ret_pct / risk_pct

        sim_ret.append(ret_pct)
        sim_R.append(realized_R_net)
        sim_outcome.append(outcome)

    df["sim_ret"] = sim_ret
    df["sim_R"] = sim_R
    df["sim_outcome"] = sim_outcome
    return df


def report_table(df, filters):
    rows = []
    for name, mask in filters:
        sub = df[mask & df["sim_R"].notna()].copy()
        n = len(sub)
        if n < 20:
            continue
        wr_pos = (sub["sim_R"] > 0).mean() * 100.0
        tp1_or_better = sub["sim_outcome"].isin(["TP1_Y_BE", "TP2_FULL", "TP1_Y_TIEMPO"]).mean() * 100.0
        tp2_rate = (sub["sim_outcome"] == "TP2_FULL").mean() * 100.0
        full_stop_rate = (sub["sim_outcome"] == "STOP_LOSS").mean() * 100.0
        avg_R = sub["sim_R"].mean()
        avg_ret = sub["sim_ret"].mean()
        wins_R = sub.loc[sub["sim_R"] > 0, "sim_R"].sum()
        loss_R = abs(sub.loc[sub["sim_R"] < 0, "sim_R"].sum())
        pf_R = wins_R / loss_R if loss_R > 0 else np.nan
        rows.append({
            "Estrategia / Filtro": name,
            "N_Total": n,
            "Señales/Año": round(n / 22.0, 1),
            "Toca_TP1+%": round(tp1_or_better, 1),
            "Toca_TP2%": round(tp2_rate, 1),
            "WinRate_Neto%": round(wr_pos, 1),
            "Stop_Directo%": round(full_stop_rate, 1),
            "Esp_Matemática_R": round(avg_R, 3),
            "Profit_Factor_R": round(pf_R, 2),
            "Ret_Medio_Acción%": round(avg_ret, 2),
            "Fwd20_WR%": round((sub["fwd_20"] > 0).mean() * 100.0, 1),
        })
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(FILE_B)
    df = df[df["is_live"] == 0].copy()
    print("Simulando gestión TP1 (1.5R + BE) y TP2 (3.0R) sobre los 6,834 eventos históricos...")
    df = simulate_tp1_tp2_on_events(df)

    df["rsi_div"] = df["rsi14"] - df["c_rsi14"]
    df["is_spring"] = (df["undercut_pct"] < 0) & (df["dist_floor"] >= 0)

    filters = [
        ("0. BASELINE FASE 2 (Parámetros Actuales Cartera A)", df["sim_R"].notna()),
        ("1. Solo Spring Confirmado (undercut < 0 y cierre >= suelo)", df["is_spring"]),
        ("2. Spring Confirmado + Divergencia RSI (rsi_div >= 4)", df["is_spring"] & (df["rsi_div"] >= 4.0)),
        ("3. Spring + Div RSI >= 4 + Vol Seco (10% - 35%)", df["is_spring"] & (df["rsi_div"] >= 4.0) & (df["dry_ratio"].between(0.10, 0.35))),
        ("4. Spring + Vol Seco <= 30% + Caída Clímax Profunda (c_drop_20d <= -15%)", df["is_spring"] & (df["dry_ratio"] <= 0.30) & (df["c_drop_20d"] <= -15.0)),
        ("5. Spring + Rally Previo >= 6% + Div RSI >= 4", df["is_spring"] & (df["rally_before_test"] >= 6.0) & (df["rsi_div"] >= 4.0)),
        ("6. Cierre >= Suelo + Vol Seco <= 25% + Pánico Sistémico (breadth >= 10)", (df["dist_floor"] >= 0) & (df["dry_ratio"] <= 0.25) & (df["breadth_climax_day"] >= 10)),
        ("7. ÉLITE A: Spring + Div RSI >= 5 + Vol <= 30% + Rally >= 6%", df["is_spring"] & (df["rsi_div"] >= 5.0) & (df["dry_ratio"] <= 0.30) & (df["rally_before_test"] >= 6.0)),
        ("8. ÉLITE B: Spring + Vol <= 25% + Clímax Vol >= 2.5x + Div RSI >= 4", df["is_spring"] & (df["dry_ratio"] <= 0.25) & (df["c_vol_ratio"] >= 2.5) & (df["rsi_div"] >= 4.0)),
        ("9. ÉLITE C: Spring + Caída <= -15% + Vol <= 25% + Div RSI >= 5", df["is_spring"] & (df["c_drop_20d"] <= -15.0) & (df["dry_ratio"] <= 0.25) & (df["rsi_div"] >= 5.0)),
        ("10. ÉLITE D (Sniper): Spring + Div RSI >= 6 + Vol <= 25% + Breadth >= 10", df["is_spring"] & (df["rsi_div"] >= 6.0) & (df["dry_ratio"] <= 0.25) & (df["breadth_climax_day"] >= 10)),
    ]

    res = report_table(df, filters)
    print("\n" + "=" * 125)
    print("RESULTADOS DEL BACKTEST CON GESTIÓN TP1 (1.5R + BE) / TP2 (3.0R) - 20 AÑOS RUSSELL 1000")
    print("=" * 125)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
