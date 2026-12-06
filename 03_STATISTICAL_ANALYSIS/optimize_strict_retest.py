#!/usr/bin/env python3
"""
OPTIMIZE STRICT RETEST (CARTERA B - FRANCOTIRADOR ÉLITE)
Analiza los 6,839 eventos causales de Fase 2 (Wyckoff Re-test) en 20 años del Russell 1000
para identificar los filtros más estrictos que maximizan:
  - Win Rate (%) y Reducción de Tasa de Stop Loss (%)
  - Esperanza Matemática (R), Profit Factor y Retorno Medio
  - Relación Retorno / Drawdown para soportar mayor riesgo por operación (ej. 5% - 10%)
"""
import os
import numpy as np
import pandas as pd

BASE = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000"
FILE_B = os.path.join(BASE, "02_FEATURE_ENGINEERING", "events_B_retest.csv")


def eval_subset(df, label):
    valid = df[df["trade_status"].isin(["tiempo", "stop", "stop_gap"])].copy()
    n = len(valid)
    if n < 20:
        return None
    win_rate = (valid["trade_ret"] > 0).mean() * 100.0
    stop_rate = valid["trade_status"].isin(["stop", "stop_gap"]).mean() * 100.0
    avg_ret = valid["trade_ret"].mean()
    med_ret = valid["trade_ret"].median()
    avg_R = valid["trade_R"].mean()
    wins = valid.loc[valid["trade_ret"] > 0, "trade_ret"].sum()
    losses = abs(valid.loc[valid["trade_ret"] <= 0, "trade_ret"].sum())
    pf = wins / losses if losses > 0 else np.nan
    fwd20_wr = (valid["fwd_20"] > 0).mean() * 100.0
    fwd20_avg = valid["fwd_20"].mean()
    exc20_avg = valid["exc_20"].mean()
    mae20 = valid["mae_20"].mean()
    mfe20 = valid["mfe_20"].mean()
    return {
        "Filtro": label,
        "N": n,
        "Eventos/Año": round(n / 22.0, 1),
        "Trade_WR%": round(win_rate, 1),
        "Stop_Rate%": round(stop_rate, 1),
        "Trade_Ret%": round(avg_ret, 2),
        "Exp_R": round(avg_R, 2),
        "PF": round(pf, 2),
        "Fwd20_WR%": round(fwd20_wr, 1),
        "Fwd20_Ret%": round(fwd20_avg, 2),
        "Alpha20%": round(exc20_avg, 2),
        "MAE20%": round(mae20, 2),
        "MFE20%": round(mfe20, 2),
    }


def main():
    df = pd.read_csv(FILE_B)
    df = df[df["is_live"] == 0].copy()
    # Variables derivadas causales en el día del re-test
    df["rsi_div"] = df["rsi14"] - df["c_rsi14"]  # Divergencia alcista de RSI entre clímax y re-test
    df["is_spring_reclaimed"] = ((df["undercut_pct"] < 0) & (df["dist_floor"] >= 0)).astype(int)
    df["held_floor"] = (df["dist_floor"] >= 0).astype(int)

    print("=" * 110)
    print("1. IMPACTO INDIVIDUAL DE CADA VARIABLE ESTRICTA EN FASE 2 (BASE: 6,834 RE-TESTS)")
    print("=" * 110)

    single_filters = [
        ("BASELINE (Todos los Re-Tests Fase 2)", df),
        # Ubicación respecto al suelo
        ("Cierre sobre el suelo (dist_floor >= 0%)", df[df["dist_floor"] >= 0.0]),
        ("Higher Low (+1.0% <= dist_floor <= +4.5%)", df[(df["dist_floor"] >= 1.0) & (df["dist_floor"] <= 4.5)]),
        ("Debajo del suelo (dist_floor < 0%)", df[df["dist_floor"] < 0.0]),
        ("Spring Recuperado (undercut < 0 y cierre >= L0)", df[(df["undercut_pct"] < 0) & (df["dist_floor"] >= 0)]),
        ("Suelo Intacto Jamás Perforado (undercut == 0)", df[df["undercut_pct"] >= 0]),
        # Vela del día de Re-Test
        ("Vela de Re-Test Fuerte (close_loc >= 0.50)", df[df["close_loc"] >= 0.50]),
        ("Vela de Re-Test Muy Fuerte (close_loc >= 0.65)", df[df["close_loc"] >= 0.65]),
        ("Vela de Re-Test Débil (close_loc < 0.35)", df[df["close_loc"] < 0.35]),
        # Secado de Volumen
        ("Volumen Seco Óptimo (15% <= dry_ratio <= 35%)", df[(df["dry_ratio"] >= 0.15) & (df["dry_ratio"] <= 0.35)]),
        ("Volumen Seco Estricto (dry_ratio <= 30%)", df[df["dry_ratio"] <= 0.30]),
        # Rally Automático previo (Demanda institucional tras el clímax)
        ("Rally Previo >= 6% (Demanda comprobada)", df[df["rally_before_test"] >= 6.0]),
        ("Rally Previo >= 8%", df[df["rally_before_test"] >= 8.0]),
        ("Rally Previo Débil (< 4%)", df[df["rally_before_test"] < 4.0]),
        # Divergencia RSI
        ("Divergencia Alcista RSI (rsi14 > c_rsi14 + 3)", df[df["rsi_div"] >= 3.0]),
        ("Divergencia Fuerte RSI (rsi14 > c_rsi14 + 6)", df[df["rsi_div"] >= 6.0]),
        # Régimen de Mercado y Tendencia
        ("SPY en Tendencia Alcista (spy_above_ema200 == 1)", df[df["spy_above_ema200"] == 1]),
        ("Acción sobre o cerca EMA200 (dist_ema200 >= -10%)", df[df["dist_ema200"] >= -10.0]),
        ("Pánico Sistémico en Clímax (breadth >= 15)", df[df["breadth_climax_day"] >= 15]),
        # Riesgo / Distancia al Stop Loss
        ("Riesgo Controlado (risk_pct <= 4.5%)", df[df["risk_pct"] <= 4.5]),
        ("Riesgo Bajo (risk_pct <= 3.5%)", df[df["risk_pct"] <= 3.5]),
        ("Riesgo Muy Amplio (risk_pct > 6.0%)", df[df["risk_pct"] > 6.0]),
    ]

    rows = [eval_subset(sub, lbl) for lbl, sub in single_filters]
    rows = [r for r in rows if r is not None]
    res_df = pd.DataFrame(rows)
    print(res_df.to_string(index=False))

    print("\n" + "=" * 110)
    print("2. COMBINACIONES MULTI-VARIABLE (BÚSQUEDA DEL 'FRANCOTIRADOR ÉLITE')")
    print("=" * 110)

    combos = [
        ("C0: Baseline Fase 2 Estándar (Cartera A)", df),
        ("C1: Cierre >= L0 + Vela Re-Test >= 0.50",
         df[(df["dist_floor"] >= 0.0) & (df["close_loc"] >= 0.50)]),
        ("C2: Cierre >= L0 + Vela >= 0.50 + Vol Seco (15%-35%)",
         df[(df["dist_floor"] >= 0.0) & (df["close_loc"] >= 0.50) & (df["dry_ratio"].between(0.15, 0.35))]),
        ("C3: Higher Low (+0.5% a +5%) + Vela >= 0.50 + Divergencia RSI >= 2",
         df[(df["dist_floor"] >= 0.5) & (df["close_loc"] >= 0.50) & (df["rsi_div"] >= 2.0)]),
        ("C4: Higher Low (+0.5% a +5%) + Vela >= 0.55 + Vol <= 35% + Riesgo <= 5%",
         df[(df["dist_floor"] >= 0.5) & (df["close_loc"] >= 0.55) & (df["dry_ratio"] <= 0.35) & (df["risk_pct"] <= 5.0)]),
        ("C5: Suelo Respetado (undercut >= -1%) + Vela >= 0.55 + Vol <= 35% + Divergencia RSI >= 2",
         df[(df["undercut_pct"] >= -1.0) & (df["dist_floor"] >= 0.5) & (df["close_loc"] >= 0.55) & (df["dry_ratio"] <= 0.35) & (df["rsi_div"] >= 2.0)]),
        ("C6: ÉLITE (dist >= 0.5% + close_loc >= 0.55 + dry <= 35% + rally >= 5% + risk <= 5%)",
         df[(df["dist_floor"] >= 0.5) & (df["close_loc"] >= 0.55) & (df["dry_ratio"] <= 0.35) & (df["rally_before_test"] >= 5.0) & (df["risk_pct"] <= 5.0)]),
        ("C7: ULTRA-ÉLITE (C6 + Divergencia RSI >= 3 + SPY Alcista o Breadth >= 15)",
         df[(df["dist_floor"] >= 0.5) & (df["close_loc"] >= 0.55) & (df["dry_ratio"] <= 0.35) &
            (df["rally_before_test"] >= 5.0) & (df["risk_pct"] <= 5.0) & (df["rsi_div"] >= 3.0) &
            ((df["spy_above_ema200"] == 1) | (df["breadth_climax_day"] >= 15))]),
        ("C8: FRANCOTIRADOR PURO (undercut >= -0.5% + dist >= 1.0% + close_loc >= 0.60 + dry 15-35% + risk <= 4.5%)",
         df[(df["undercut_pct"] >= -0.5) & (df["dist_floor"] >= 1.0) & (df["close_loc"] >= 0.60) &
            (df["dry_ratio"].between(0.15, 0.35)) & (df["risk_pct"] <= 4.5)]),
    ]

    c_rows = [eval_subset(sub, lbl) for lbl, sub in combos]
    c_rows = [r for r in c_rows if r is not None]
    c_df = pd.DataFrame(c_rows)
    print(c_df.to_string(index=False))


if __name__ == "__main__":
    main()
