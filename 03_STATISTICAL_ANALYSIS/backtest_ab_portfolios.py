#!/usr/bin/env python3
"""
BACKTEST COMPARATIVO DE CARTERAS (2004 - 2026):
  - Cartera A (Diversificada / Amplia): Parámetros Fase 2 estándar, menor riesgo por operación (1.5%).
  - Cartera B (Francotirador Élite): Parámetros Ultra-Estrictos (6 Reglas), mayor riesgo/concentración (5% a 10%).
"""
import os
import sys
import numpy as np
import pandas as pd

BASE = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000"
sys.path.append(os.path.join(BASE, "03_STATISTICAL_ANALYSIS"))
from find_best_elite_params import simulate_tp1_tp2_on_events, FILE_B


def sim_portfolio(events_df, risk_per_trade_pct, max_pos_pct_of_bp, max_open_pos, label):
    eq = 10000.0
    hwm = 10000.0
    max_dd = 0.0
    active_until = []  # (end_date, pos_fraction_of_bp, pnl_dollars)
    trades_taken = 0
    wins = 0

    for _, row in events_df.iterrows():
        dt = row["date"]
        still_open = []
        for end_dt, pos_frac, pnl in active_until:
            if end_dt <= dt:
                eq += pnl
                if eq > hwm:
                    hwm = eq
                dd = (eq - hwm) / hwm * 100.0
                if dd < max_dd:
                    max_dd = dd
            else:
                still_open.append((end_dt, pos_frac, pnl))
        active_until = still_open
        if eq <= 500:
            break

        if len(active_until) >= max_open_pos:
            continue
        used_bp_frac = sum(x[1] for x in active_until)
        if used_bp_frac >= 0.98:
            continue

        bp_total = eq * 2.0  # Apalancamiento máx 2x
        risk_dollars = eq * (risk_per_trade_pct / 100.0)
        risk_pct = max(row["risk_pct"], 1.0)
        pos_dollars = risk_dollars / (risk_pct / 100.0)

        max_pos_dollars = bp_total * (max_pos_pct_of_bp / 100.0)
        avail_dollars = bp_total * (1.0 - used_bp_frac)
        pos_dollars = min(pos_dollars, max_pos_dollars, avail_dollars)
        if pos_dollars < eq * 0.05:
            continue

        pnl = pos_dollars * (row["sim_ret"] / 100.0)
        hold_d = int(row["trade_days"]) if pd.notna(row["trade_days"]) and row["trade_days"] > 0 else 20
        end_dt = dt + pd.Timedelta(days=int(hold_d * 1.4))
        active_until.append((end_dt, pos_dollars / bp_total, pnl))
        trades_taken += 1
        if pnl > 0:
            wins += 1

    for end_dt, pos_frac, pnl in active_until:
        eq += pnl
        if eq > hwm:
            hwm = eq
        dd = (eq - hwm) / hwm * 100.0
        if dd < max_dd:
            max_dd = dd

    years = 22.0
    cagr = ((eq / 10000.0) ** (1.0 / years) - 1.0) * 100.0 if eq > 0 else -100.0
    return {
        "Configuración de Cartera": label,
        "Trades_Tomados": trades_taken,
        "WinRate_Neto%": round(wins / trades_taken * 100, 1) if trades_taken else 0,
        "Capital_Inicial": "$10,000",
        "Capital_Final": f"${eq:,.0f}",
        "CAGR_Anual%": round(cagr, 2),
        "Max_Drawdown%": round(max_dd, 2),
        "Calmar_Ratio": round(cagr / abs(max_dd), 2) if max_dd < 0 else np.nan,
    }


def main():
    df = pd.read_csv(FILE_B)
    df = df[df["is_live"] == 0].copy()
    df = simulate_tp1_tp2_on_events(df)
    df = df[df["sim_R"].notna() & (df["risk_pct"] > 0.5)].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["rsi_div"] = df["rsi14"] - df["c_rsi14"]
    df = df.sort_values("date").reset_index(drop=True)

    # 6 Reglas Estrictas del Modo Francotirador Élite (Cartera B)
    elite_mask = (
        (df["drop_52w"] <= -20.0) &              # 1. Caída estructural previa >= 20% desde máximo 52s
        (df["rally_before_test"] >= 6.0) &       # 2. Demanda institucional en rebote previo >= 6%
        (df["dry_ratio"].between(0.15, 0.38)) &  # 3. Secado de volumen óptimo (15% a 38% del clímax)
        (df["dist_floor"].between(0.0, 4.5)) &   # 4. Cierre recuperado sobre el suelo (0% a +4.5%)
        (df["undercut_pct"] >= -6.0) &           # 5. Sin colapso estructural intermedio (>= -6%)
        (df["rsi_div"] >= 3.0)                   # 6. Divergencia alcista de RSI >= +3 pts
    )

    rows = [
        sim_portfolio(df, 1.5, 12.5, 11, "Cartera A (Amplia Estándar: Riesgo 1.5%, hasta 11 pos)"),
        sim_portfolio(df, 5.0, 20.0, 10, "Cartera A con Riesgo 5% (Sin filtro estricto -> sufre más DD)"),
        sim_portfolio(df, 10.0, 25.0, 8, "Cartera A con Riesgo 10% (Sin filtro estricto -> DD severo)"),
        sim_portfolio(df[elite_mask], 1.5, 12.5, 10, "Cartera B (Élite 6 Reglas) con Riesgo 1.5%"),
        sim_portfolio(df[elite_mask], 5.0, 20.0, 10, "Cartera B (Élite 6 Reglas) con Riesgo 5.0% (Top 10)"),
        sim_portfolio(df[elite_mask], 10.0, 20.0, 10, "Cartera B (Élite 6 Reglas) con Riesgo 10% (Top 10, máx 20% BP c/u)"),
        sim_portfolio(df[elite_mask], 10.0, 33.3, 6,  "Cartera B (Élite 6 Reglas) con Riesgo 10% (Concentrada, máx 33% BP c/u)"),
    ]
    res_df = pd.DataFrame(rows)
    print("=" * 120)
    print("SIMULACIÓN DE CARTERA DE 20 AÑOS ($10,000 INICIALES, APALANCAMIENTO MÁX 2X)")
    print("=" * 120)
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
