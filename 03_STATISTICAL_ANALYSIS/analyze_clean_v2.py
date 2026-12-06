#!/usr/bin/env python3
"""
ANALYZE CLEAN V2 - Analisis Estadistico Exhaustivo sin sesgos ni look-ahead.
Compara:
  1. Fase A (Comprar Climax al Open t+1) vs Benchmark y Random Buy.
  2. Fase B (Comprar Re-test Wyckoff Causal) vs Benchmark y Fase A.
  3. Desglose: Que pasa si la caida previa es mas profunda (-10%, -15%, -25%, -40%).
  4. Desglose Re-test: Dias desde climax, ratio de secado de volumen, undercut (spring vs higher low).
  5. Desglose Macro / Breadth: Climax aislado vs Capitulación de mercado.
  6. Ranking de variables: Cuales dan ventaja real (Alpha) y cuales destruyen valor.
"""
import os
import numpy as np
import pandas as pd

BASE = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000"
DIR_FE = os.path.join(BASE, "02_FEATURE_ENGINEERING")
FILE_A = os.path.join(DIR_FE, "events_A_climax.csv")
FILE_B = os.path.join(DIR_FE, "events_B_retest.csv")
OUT_MD = os.path.join(BASE, "03_STATISTICAL_ANALYSIS", "informe_estadistico_v2.md")


def load_clean(filepath):
    df = pd.read_csv(filepath)
    # Filtrar solo eventos completados con horizonte completo
    df = df[df["is_live"] == 0].copy()
    # Filtrar trades validos
    df["date"] = pd.to_datetime(df["date"])
    return df


def calc_metrics(df, name="Dataset"):
    n = len(df)
    if n == 0:
        return {}
    
    # Metricas de Trade Realista (con Stop Loss y salida 40d)
    valid_trades = df[df["trade_status"].isin(["tiempo", "stop", "stop_gap"])].copy()
    n_trades = len(valid_trades)
    stopped = (valid_trades["trade_status"].isin(["stop", "stop_gap"])).mean() * 100
    win_trades = (valid_trades["trade_ret"] > 0).mean() * 100
    avg_trade_ret = valid_trades["trade_ret"].mean()
    med_trade_ret = valid_trades["trade_ret"].median()
    
    wins = valid_trades[valid_trades["trade_ret"] > 0]["trade_ret"]
    losses = valid_trades[valid_trades["trade_ret"] <= 0]["trade_ret"]
    profit_factor = (wins.sum() / abs(losses.sum())) if len(losses) > 0 and losses.sum() != 0 else np.nan
    expectancy_R = valid_trades["trade_R"].mean()
    
    # Metricas a Horizontes Fijos (20d y 60d)
    m = {
        "Nombre": name,
        "N_Eventos": n,
        "Trade_WinRate_%": win_trades,
        "Tasa_StopLoss_%": stopped,
        "Trade_Ret_Medio_%": avg_trade_ret,
        "Trade_Ret_Mediano_%": med_trade_ret,
        "Profit_Factor": profit_factor,
        "Esperanza_R": expectancy_R,
        "Fwd20_Medio_%": df["fwd_20"].mean(),
        "Fwd20_WinRate_%": (df["fwd_20"] > 0).mean() * 100,
        "Alpha20_vs_Bench_%": df["exc_20"].mean(),
        "Fwd60_Medio_%": df["fwd_60"].mean(),
        "Alpha60_vs_Bench_%": df["exc_60"].mean(),
        "MAE20_Medio_%": df["mae_20"].mean(),
        "MFE20_Medio_%": df["mfe_20"].mean(),
    }
    return m


def df_to_md(df):
    headers = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(f"{x:.2f}" if isinstance(x, (float, np.floating)) else str(x) for x in row.values) + " |")
    return "\n".join(lines)


def main():
    print("=" * 80)
    print("INICIANDO ANALISIS ESTADISTICO V2 (SIN LOOK-AHEAD, 20 ANOS, RUSSELL 1000)")
    print("=" * 80)
    
    df_a = load_clean(FILE_A)
    df_b = load_clean(FILE_B)
    
    print(f"Eventos historicos cerrados A (Climax directo): {len(df_a)}")
    print(f"Eventos historicos cerrados B (Wyckoff Re-test causal): {len(df_b)}")
    
    # ---------------- 1. TABLA GENERAL COMPARATIVA ----------------
    m_a = calc_metrics(df_a, "Fase A: Climax Directo (t+1 Open)")
    m_b = calc_metrics(df_b, "Fase B: Re-Test Wyckoff Causal (t+1 Open)")
    
    summary_df = pd.DataFrame([m_a, m_b])
    print("\n--- RESUMEN EJECUTIVO GENERAL ---")
    print(summary_df.to_string(index=False))
    
    # ---------------- 2. PREGUNTA USUARIO: ¿QUE PASA SI LA CAIDA ES MAS GRANDE? ----------------
    print("\n" + "=" * 80)
    print("ANALISIS 1: ¿QUE PASA SI LA CAIDA PREVIA ES MAS PROFUNDA? (En Fase A)")
    print("=" * 80)
    
    bins_drop = [-100, -35, -25, -15, -10]
    labels_drop = ["Caída Catastrófica (<-35%)", "Caída Severa (-25% a -35%)", "Caída Fuerte (-15% a -25%)", "Caída Moderada (-10% a -15%)"]
    df_a["drop_group"] = pd.cut(df_a["drop_20d"], bins=bins_drop, labels=labels_drop)
    
    drop_stats = []
    for grp in labels_drop:
        sub = df_a[df_a["drop_group"] == grp]
        m = calc_metrics(sub, grp)
        drop_stats.append(m)
    drop_df = pd.DataFrame(drop_stats)
    print(drop_df[["Nombre", "N_Eventos", "Trade_WinRate_%", "Tasa_StopLoss_%", "Trade_Ret_Medio_%", "Alpha20_vs_Bench_%", "MAE20_Medio_%"]].to_string(index=False))
    
    # ---------------- 3. PREGUNTA USUARIO: ¿QUE PASA CON EL SEGUNDO MINIMO / RE-TEST? ----------------
    print("\n" + "=" * 80)
    print("ANALISIS 2: ANATOMIA DEL SEGUNDO MINIMO (RE-TEST WYCKOFF - FASE B)")
    print("=" * 80)
    
    # 3A. Por Secado de Volumen (dry_ratio vs Climax)
    bins_dry = [0.0, 0.20, 0.35, 0.50]
    labels_dry = ["Volumen Ultra Seco (<= 20%)", "Volumen Seco (20% - 35%)", "Volumen Medio (35% - 50%)"]
    df_b["dry_group"] = pd.cut(df_b["dry_ratio"], bins=bins_dry, labels=labels_dry)
    
    dry_stats = []
    for grp in labels_dry:
        sub = df_b[df_b["dry_group"] == grp]
        dry_stats.append(calc_metrics(sub, grp))
    dry_df = pd.DataFrame(dry_stats)
    print("\n[A] Por Grado de Secado de Volumen:")
    print(dry_df[["Nombre", "N_Eventos", "Trade_WinRate_%", "Tasa_StopLoss_%", "Trade_Ret_Medio_%", "Alpha20_vs_Bench_%", "Profit_Factor"]].to_string(index=False))
    
    # 3B. Por Posicion del Re-test (Undercut / Spring vs Higher Low)
    # undercut_pct = minlow_durante_retest / L0 - 1
    # dist_floor = precio_cierre_retest / L0 - 1
    bins_pos = [-10, -1.0, 1.5, 6.0]
    labels_pos = ["Spring / Falso Rompimiento (< -1.0%)", "Prueba Exacta al Suelo (-1.0% a +1.5%)", "Suelo Mas Alto / Higher Low (+1.5% a +5.0%)"]
    df_b["pos_group"] = pd.cut(df_b["dist_floor"], bins=bins_pos, labels=labels_pos)
    
    pos_stats = []
    for grp in labels_pos:
        sub = df_b[df_b["pos_group"] == grp]
        pos_stats.append(calc_metrics(sub, grp))
    pos_df = pd.DataFrame(pos_stats)
    print("\n[B] Por Ubicacion Respecto al Suelo Original:")
    print(pos_df[["Nombre", "N_Eventos", "Trade_WinRate_%", "Tasa_StopLoss_%", "Trade_Ret_Medio_%", "Alpha20_vs_Bench_%", "Esperanza_R"]].to_string(index=False))

    # 3C. Por Tiempo de Maduración (dias entre climax y re-test)
    bins_days = [6, 12, 18, 25, 32]
    labels_days = ["Rápido (7 - 12 días)", "Típico (13 - 18 días)", "Maduro (19 - 24 días)", "Tardío (25 - 30 días)"]
    df_b["days_group"] = pd.cut(df_b["days_since_climax"], bins=bins_days, labels=labels_days)
    
    days_stats = []
    for grp in labels_days:
        sub = df_b[df_b["days_group"] == grp]
        days_stats.append(calc_metrics(sub, grp))
    days_df = pd.DataFrame(days_stats)
    print("\n[C] Por Dias de Maduracion del Suelo:")
    print(days_df[["Nombre", "N_Eventos", "Trade_WinRate_%", "Tasa_StopLoss_%", "Trade_Ret_Medio_%", "Alpha20_vs_Bench_%", "Profit_Factor"]].to_string(index=False))

    # ---------------- 4. CONTEXTO DE MERCADO: CAPITULACION GENERAL VS AISLADA ----------------
    print("\n" + "=" * 80)
    print("ANALISIS 3: CONTEXTO SISTEMICO VS COLAPSO INDIVIDUAL")
    print("=" * 80)
    
    # Breadth: cuantas acciones hicieron climax ese mismo dia
    df_a["is_market_crash"] = (df_a["breadth_same_day"] >= 20).astype(int)
    m_crash = calc_metrics(df_a[df_a["is_market_crash"] == 1], "Pánico Sistémico (>=20 acciones en Clímax)")
    m_single = calc_metrics(df_a[df_a["is_market_crash"] == 0], "Pánico Aislado / Individual (<20 acciones)")
    breadth_df = pd.DataFrame([m_crash, m_single])
    print(breadth_df[["Nombre", "N_Eventos", "Trade_WinRate_%", "Tasa_StopLoss_%", "Trade_Ret_Medio_%", "Alpha20_vs_Bench_%", "Alpha60_vs_Bench_%"]].to_string(index=False))

    # SPY 200 EMA Context
    df_a["spy_regime"] = df_a["spy_above_ema200"].map({1: "Mercado Alcista (SPY > EMA200)", 0: "Mercado Bajista (SPY < EMA200)"})
    spy_stats = [calc_metrics(df_a[df_a["spy_regime"] == r], r) for r in ["Mercado Alcista (SPY > EMA200)", "Mercado Bajista (SPY < EMA200)"]]
    spy_df = pd.DataFrame(spy_stats)
    print("\n[B] Por Regimen de Mercado (SPY vs EMA 200):")
    print(spy_df[["Nombre", "N_Eventos", "Trade_WinRate_%", "Tasa_StopLoss_%", "Trade_Ret_Medio_%", "Alpha20_vs_Bench_%"]].to_string(index=False))

    # ---------------- 5. IMPORTANCIA DE VARIABLES (CORRELACIONES Y ALPHA) ----------------
    print("\n" + "=" * 80)
    print("ANALISIS 4: RANKING DE VARIABLES (QUE FILTROS CREAN ALPHA Y CUALES NO)")
    print("=" * 80)
    
    num_cols = ["vol_ratio", "vol_z60", "drop_20d", "drop_5d", "drop_52w", "close_loc",
                "lower_wick", "rsi14", "atr_pct", "breadth_same_day", "dist_ema200"]
    
    valid_a = df_a.dropna(subset=num_cols + ["exc_20", "trade_ret", "trade_R"]).copy()
    corrs = []
    for c in num_cols:
        r_exc = valid_a[c].corr(valid_a["exc_20"])
        r_trade = valid_a[c].corr(valid_a["trade_ret"])
        r_R = valid_a[c].corr(valid_a["trade_R"])
        corrs.append({"Variable": c, "Corr_Alpha20": r_exc, "Corr_TradeRet": r_trade, "Corr_Trade_R": r_R})
    corr_df = pd.DataFrame(corrs).sort_values("Corr_Alpha20", ascending=False)
    print(corr_df.to_string(index=False))

    # Guardar reporte detallado
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("# AUDITORÍA Y ESTUDIO ESTADÍSTICO RIGUROSO: CLÍMAX Y WYCKOFF RE-TEST EN RUSSELL 1000 (2004 - 2026)\n\n")
        f.write("## 1. Resumen Ejecutivo Comparativo\n\n")
        f.write(df_to_md(summary_df))
        f.write("\n\n## 2. ¿Qué pasa si la caída previa es más profunda?\n\n")
        f.write(df_to_md(drop_df))
        f.write("\n\n## 3. Anatomía del Re-Test (Fase 2 de Wyckoff)\n\n")
        f.write("### A. Secado de Volumen\n\n")
        f.write(df_to_md(dry_df))
        f.write("\n\n### B. Ubicación Respecto al Suelo (Spring vs Higher Low)\n\n")
        f.write(df_to_md(pos_df))
        f.write("\n\n### C. Tiempo de Maduración\n\n")
        f.write(df_to_md(days_df))
        f.write("\n\n## 4. Contexto de Mercado (Pánico Sistémico vs Aislado)\n\n")
        f.write(df_to_md(breadth_df))
        f.write("\n\n" + df_to_md(spy_df))
        f.write("\n\n## 5. Ranking de Variables y Correlación con Alpha\n\n")
        f.write(df_to_md(corr_df))
    
    print(f"\nReporte guardado exitosamente en: {OUT_MD}")


if __name__ == "__main__":
    main()
