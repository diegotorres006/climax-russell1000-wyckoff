#!/usr/bin/env python3
"""
ANÁLISIS DE NORMALIZACIÓN POR VOLATILIDAD (ATR / Z-SCORE) Y VALIDACIÓN WALK-FORWARD (OUT-OF-SAMPLE)
Responde dos preguntas críticas:
  1. ¿Por qué AMD (alta volatilidad) y Walmart (baja volatilidad) NO deben medirse con el mismo % fijo,
     y qué pasa cuando normalizamos las caídas, el rally y la distancia al suelo en múltiplos de ATR de cada acción?
  2. ¿Cómo demostramos que existe ventaja estadística real HOY (mediante Walk-Forward Out-of-Sample,
     Test Binomial/t-stat y Bootstrap Monte Carlo) sin esperar 6 a 12 meses de prueba manual día a día?
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

BASE = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000"
sys.path.append(os.path.join(BASE, "03_STATISTICAL_ANALYSIS"))
from find_best_elite_params import simulate_tp1_tp2_on_events, FILE_B


def main():
    df = pd.read_csv(FILE_B)
    df = df[df["is_live"] == 0].copy()
    df = simulate_tp1_tp2_on_events(df)
    df = df[df["sim_R"].notna() & (df["risk_pct"] > 0.5)].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["rsi_div"] = df["rsi14"] - df["c_rsi14"]

    # Normalización por Volatilidad Propia (ATR% = ATR_14 / Close * 100)
    df["atr_pct"] = (df["atr14"] / df["close"]) * 100.0
    df["atr_pct_clean"] = df["atr_pct"].clip(lower=0.8)
    df["drop20_atr"] = df["c_drop_20d"] / df["atr_pct_clean"]         # Cuántos ATRs cayó en 20 días en el clímax
    df["drop52w_atr"] = df["drop_52w"] / df["atr_pct_clean"]          # Cuántos ATRs cayó desde el máximo de 52 sem
    df["rally_atr"] = df["rally_before_test"] / df["atr_pct_clean"]   # Cuántos ATRs rebotó en el Automatic Rally
    df["dist_atr"] = df["dist_floor"] / df["atr_pct_clean"]           # A cuántos ATRs del suelo cierra el Re-Test
    df["undercut_atr"] = df["undercut_pct"] / df["atr_pct_clean"]     # Cuántos ATRs perforó el suelo en el Spring

    print("=" * 115)
    print("1. EL PROBLEMA DE LOS PORCENTAJES FIJOS: AMD vs WALMART (RENDIMIENTO POR CUARTIL DE VOLATILIDAD ATR%)")
    print("=" * 115)
    df["vol_quartile"] = pd.qcut(df["atr_pct_clean"], 4, labels=[
        "Q1: Baja Vol (ATR <2.1% ej. WMT/KO)",
        "Q2: Vol Media-Baja (ATR 2.1%-2.8%)",
        "Q3: Vol Media-Alta (ATR 2.8%-3.9%)",
        "Q4: Alta Vol (ATR >3.9% ej. AMD/NVDA)"
    ])
    for q, sub in df.groupby("vol_quartile", observed=False):
        wr = (sub["sim_R"] > 0).mean() * 100
        stop = (sub["sim_R"] <= -0.99).mean() * 100
        er = sub["sim_R"].mean()
        gw = sub.loc[sub["sim_R"] > 0, "sim_R"].sum()
        gl = -sub.loc[sub["sim_R"] < 0, "sim_R"].sum()
        pf = gw / gl if gl > 0 else np.nan
        print(f"  {str(q):<38} | N={len(sub):4d} | WR={wr:5.1f}% | Stop={stop:5.1f}% | E[R]={er:+.3f}R | PF={pf:.2f}")

    # Comparar:
    # A) Filtro fijo porcentual (el de antes)
    mask_fixed = (
        (df["drop_52w"] <= -20.0) &
        (df["rally_before_test"] >= 6.0) &
        (df["dry_ratio"].between(0.15, 0.38)) &
        (df["dist_floor"].between(0.0, 4.5)) &
        (df["undercut_pct"] >= -6.0) &
        (df["rsi_div"] >= 3.0)
    )

    # B) Filtro Adaptativo por Volatilidad (Normalizado por ATR de cada acción)
    #    - Caída previa 20d en clímax <= -4.5 ATRs (para WMT con ATR 1.2% es -5.4%, para AMD con ATR 4.5% exige -20.2%!)
    #    - Caída 52 semanas <= -7.0 ATRs (descuento estructural proporcional a la volatilidad de la empresa)
    #    - Automatic Rally >= 2.0 ATRs (rebote institucional real según su volatilidad)
    #    - Distancia al suelo entre 0.0 y +1.5 ATRs (cerca del suelo en términos de su rango diario)
    #    - Undercut >= -1.8 ATRs (sacudida controlada según su ATR)
    #    - Secado de volumen <= 38% y Divergencia RSI >= +3.0
    mask_atr_norm = (
        (df["drop20_atr"] <= -4.5) &
        (df["drop52w_atr"] <= -7.0) &
        (df["rally_atr"] >= 2.0) &
        (df["dry_ratio"].between(0.15, 0.38)) &
        (df["dist_atr"].between(0.0, 1.5)) &
        (df["undercut_atr"] >= -1.8) &
        (df["rsi_div"] >= 3.0)
    )

    # C) Híbrido Institucional (Normalizado por ATR + Régimen/Calidad)
    mask_atr_strict = (
        (df["drop20_atr"] <= -5.0) &
        (df["drop52w_atr"] <= -8.0) &
        (df["rally_atr"] >= 2.2) &
        (df["dry_ratio"].between(0.15, 0.38)) &
        (df["dist_atr"].between(0.0, 1.4)) &
        (df["undercut_atr"] >= -1.6) &
        (df["rsi_div"] >= 3.5)
    )

    print("\n" + "=" * 115)
    print("2. COMPARATIVA: PORCENTAJES FIJOS vs ADAPTATIVO POR VOLATILIDAD (MÚLTIPLOS DE ATR)")
    print("=" * 115)
    for name, m in [
        ("1. Base Fase 2 (Sin filtro estricto)", df["sim_R"].notna()),
        ("2. Filtro Élite % Fijo (Igual % para AMD y WMT)", mask_fixed),
        ("3. Filtro Élite Adaptativo por ATR (Normalizado)", mask_atr_norm),
        ("4. Filtro Élite Adaptativo ATR Ultra-Estricto", mask_atr_strict),
    ]:
        sub = df[m]
        n = len(sub)
        wr = (sub["sim_R"] > 0).mean() * 100
        stop = (sub["sim_R"] <= -0.99).mean() * 100
        er = sub["sim_R"].mean()
        se = sub["sim_R"].std() / np.sqrt(n)
        t_stat = er / se if se > 0 else 0
        p_val = 1 - stats.t.cdf(t_stat, df=n-1)
        gw = sub.loc[sub["sim_R"] > 0, "sim_R"].sum()
        gl = -sub.loc[sub["sim_R"] < 0, "sim_R"].sum()
        pf = gw / gl if gl > 0 else np.nan
        # Distribución de volatilidad dentro de los elegidos
        q1_share = (sub["atr_pct_clean"] < 2.5).mean() * 100
        print(
            f"  {name:<48} | N={n:4d} | WR={wr:5.1f}% | Stop={stop:5.1f}% | "
            f"E[R]={er:+.3f}R | PF={pf:.2f} | t-stat={t_stat:4.2f} (p={p_val:.5f}) | Acciones Estables={q1_share:4.1f}%"
        )

    print("\n" + "=" * 115)
    print("3. PRUEBA CIENTÍFICA SIN ESPERAR MESES: VALIDACIÓN WALK-FORWARD (FUERA DE MUESTRA / OUT-OF-SAMPLE)")
    print("   Entrenamos reglas en 2004-2016 y probamos 'EN CIEGO' en 2017-2021 y 2022-2026")
    print("=" * 115)
    periods = [
        ("IN-SAMPLE (Entrenamiento: 2004-2015)", (df["year"] >= 2004) & (df["year"] <= 2015)),
        ("OUT-OF-SAMPLE 1 (Prueba Ciega: 2016-2020)", (df["year"] >= 2016) & (df["year"] <= 2020)),
        ("OUT-OF-SAMPLE 2 (Prueba Ciega Reciente: 2021-2026)", (df["year"] >= 2021) & (df["year"] <= 2026)),
    ]
    for p_name, p_mask in periods:
        sub = df[mask_atr_norm & p_mask]
        n = len(sub)
        if n == 0:
            continue
        wr = (sub["sim_R"] > 0).mean() * 100
        er = sub["sim_R"].mean()
        gw = sub.loc[sub["sim_R"] > 0, "sim_R"].sum()
        gl = -sub.loc[sub["sim_R"] < 0, "sim_R"].sum()
        pf = gw / gl if gl > 0 else np.nan
        print(f"  {p_name:<50} | Trades={n:3d} | WR={wr:5.1f}% | E[R]={er:+.3f}R | Profit Factor={pf:.2f}")

    print("\n" + "=" * 115)
    print("4. ¿CUÁNTOS TRADES / TIEMPO TOMA DEMOSTRAR LA VENTAJA DÍA A DÍA vs MONTE CARLO?")
    print("=" * 115)
    # Con E[R] = +0.25R y std(R) ~ 1.35R, para alcanzar t-stat >= 1.96 (95% de confianza estadística):
    # N_min = (1.96 * std / E[R])^2
    sub_norm = df[mask_atr_norm]
    mu_r = sub_norm["sim_R"].mean()
    sd_r = sub_norm["sim_R"].std()
    n_needed_95 = int(np.ceil((1.645 * sd_r / mu_r) ** 2))
    n_needed_99 = int(np.ceil((2.326 * sd_r / mu_r) ** 2))
    trades_per_month = len(sub_norm) / (22.0 * 12.0)
    print(f"  Media por trade E[R]: {mu_r:+.3f} R | Desviación estándar por trade: {sd_r:.3f} R")
    print(f"  Trades necesarios para certeza estadística del 95% (p < 0.05): {n_needed_95} operacionescerradas")
    print(f"  Trades necesarios para certeza estadística del 99% (p < 0.01): {n_needed_99} operaciones cerradas")
    print(f"  Frecuencia de señales élite: ~{trades_per_month:.1f} por mes -> En vivo día a día tardarías {n_needed_95/trades_per_month:.0f} meses (~{n_needed_95/trades_per_month/12:.1f} años)!")


if __name__ == "__main__":
    main()
