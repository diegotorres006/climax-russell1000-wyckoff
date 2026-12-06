#!/usr/bin/env python3
"""
TRAJECTORY CONDITIONAL PROBABILITY ENGINE (V2)
Analiza la trayectoria post-clímax a Días +3, +5, +10, +15, +20.
Calcula matrices de probabilidad condicional P(Subir | Estado en Día X).

Preguntas que responde con exactitud matemática:
1. Si a los X días el precio está X% por encima o por debajo del clímax, ¿qué probabilidad real tiene de subir o bajar?
2. ¿Qué pasa si el precio supera el máximo del clímax vs si rompe el mínimo?
3. ¿Qué pasa si hace un nuevo mínimo pero recupera (Spring) vs si sigue cayendo?
4. ¿Qué pasa si el volumen se seca totalmente (<25%) vs si sigue habiendo volumen alto (>60%)?
5. ¿Cuál es el "Punto de Inflexión" (Sweet Spot) temporal y porcentual donde la probabilidad de éxito es máxima?
"""
import os
import sys
import numpy as np
import pandas as pd

BASE = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000"
CACHE = os.path.join(BASE, "01_DATA", "cache")
UNIVERSE = os.path.join(BASE, "01_DATA", "russell1000_v2.csv")
EVENTS_A = os.path.join(BASE, "02_FEATURE_ENGINEERING", "events_A_climax.csv")
OUT_DIR = os.path.join(BASE, "03_STATISTICAL_ANALYSIS")
OUT_REPORT = os.path.join(OUT_DIR, "informe_probabilidades_condicionales.md")

CHECKPOINTS = [3, 5, 10, 15, 20]
FWD_HORIZONS = [20, 40, 60]

def load_data():
    uni = pd.read_csv(UNIVERSE)
    spy_df = pd.read_csv(os.path.join(CACHE, "SPY.csv"))
    spy_df["date"] = pd.to_datetime(spy_df["date"], utc=True).dt.tz_convert(None).dt.normalize()
    spy_df = spy_df.sort_values("date").set_index("date")
    
    # Cargar cache de precios para los tickers con eventos
    events = pd.read_csv(EVENTS_A)
    events["date"] = pd.to_datetime(events["date"])
    
    unique_tickers = events["ticker"].unique()
    print(f"Cargando series históricas para {len(unique_tickers)} tickers...")
    
    stock_data = {}
    for t in unique_tickers:
        p = os.path.join(CACHE, f"{t}.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        df.columns = [c.lower() for c in df.columns]
        df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert(None).dt.normalize()
        df = df[["date", "open", "high", "low", "close", "volume"]].dropna()
        df = df[(df["close"] > 0) & (df["open"] > 0) & (df["high"] >= df["low"])]
        df = df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
        stock_data[t] = df
        
    return events, stock_data, spy_df


def extract_trajectories(events, stock_data, spy_df):
    records = []
    
    for idx, ev in events.iterrows():
        t = ev["ticker"]
        if t not in stock_data:
            continue
        df = stock_data[t]
        
        # Encontrar índice del clímax
        ev_date = ev["date"]
        matches = df.index[df["date"] == ev_date]
        if len(matches) == 0:
            continue
        t0 = matches[0]
        n = len(df)
        
        # Necesitamos al menos 60 días hacia adelante tras el último checkpoint
        if t0 + max(CHECKPOINTS) + 20 >= n:
            continue
            
        c0 = df["close"].iloc[t0]
        l0 = df["low"].iloc[t0]
        h0 = df["high"].iloc[t0]
        o0 = df["open"].iloc[t0]
        v0 = df["volume"].iloc[t0]
        atr0 = ev["atr14"] if "atr14" in ev and not np.isnan(ev["atr14"]) else (h0 - l0)
        
        for k in CHECKPOINTS:
            tk = t0 + k
            if tk >= n:
                continue
                
            ck = df["close"].iloc[tk]
            lk = df["low"].iloc[tk]
            hk = df["high"].iloc[tk]
            ok = df["open"].iloc[tk]
            vk = df["volume"].iloc[tk]
            
            # Trayectoria durante los primeros k días
            window = df.iloc[t0+1 : tk+1]
            min_low_k = window["low"].min()
            max_high_k = window["high"].max()
            mean_vol_k = window["volume"].mean()
            
            # Variables porcentuales
            dist_c0 = (ck / c0 - 1.0) * 100.0   # % desde el cierre del clímax
            dist_l0 = (ck / l0 - 1.0) * 100.0   # % desde el mínimo absoluto del clímax
            dist_h0 = (ck / h0 - 1.0) * 100.0   # % desde el máximo del clímax
            
            made_new_low = int(min_low_k < l0)
            reclaimed_l0 = int(made_new_low and ck >= l0) # Spring: rompió abajo pero hoy cerró arriba
            above_h0 = int(ck > h0)
            above_o0 = int(ck > o0)
            
            vol_ratio_k = vk / v0 if v0 > 0 else 1.0
            avg_vol_ratio_k = mean_vol_k / v0 if v0 > 0 else 1.0
            
            # Clasificación de Zona de Precio a Día k
            if dist_l0 < -8.0:
                zone = "Colapso Continuado (<-8% del suelo)"
            elif dist_l0 < -2.0:
                zone = "Pérdida de Suelo (-2% a -8%)"
            elif dist_l0 < 1.0:
                zone = "En el Suelo (-2% a +1%)"
            elif dist_c0 < 0.0:
                zone = "Rebote Débil (+1% del suelo pero bajo Cierre)"
            elif ck <= h0:
                zone = "Consolidación Fuerte (Entre Cierre y Máximo)"
            else:
                zone = "Breakout Alcista (Superó Máximo Clímax)"
                
            # Resultados futuros DESDE el Día k (apertura de tk+1 hacia adelante)
            entry_px = df["open"].iloc[tk + 1] if tk + 1 < n else ck
            
            # Retornos hacia adelante a 20d, 40d, 60d desde Día k
            fwd20 = (df["close"].iloc[tk + 20] / entry_px - 1.0) * 100.0 if tk + 20 < n else np.nan
            fwd40 = (df["close"].iloc[tk + 40] / entry_px - 1.0) * 100.0 if tk + 40 < n else np.nan
            fwd60 = (df["close"].iloc[tk + 60] / entry_px - 1.0) * 100.0 if tk + 60 < n else np.nan
            
            # Max Drawdown (MAE) y Max Runup (MFE) en los 20 días siguientes a Día k
            window_fwd20 = df.iloc[tk + 1 : min(tk + 21, n)]
            mae20 = (window_fwd20["low"].min() / entry_px - 1.0) * 100.0
            mfe20 = (window_fwd20["high"].max() / entry_px - 1.0) * 100.0
            
            # Trade con Stop Loss en el mínimo de la estructura: min(l0, min_low_k) - 0.5 ATR
            stop_px = min(l0, min_low_k) - 0.5 * atr0
            risk_pct = (entry_px - stop_px) / entry_px * 100.0
            
            stopped = 0
            exit_px = df["close"].iloc[min(tk + 40, n - 1)]
            for bar_i in range(tk + 1, min(tk + 41, n)):
                if df["low"].iloc[bar_i] <= stop_px:
                    stopped = 1
                    exit_px = stop_px
                    break
            trade_ret = (exit_px / entry_px - 1.0) * 100.0 - 0.10 # comisión
            
            records.append({
                "ticker": t,
                "climax_date": ev_date,
                "days_post": k,
                "dist_c0": dist_c0,
                "dist_l0": dist_l0,
                "dist_h0": dist_h0,
                "price_zone": zone,
                "made_new_low": made_new_low,
                "reclaimed_l0": reclaimed_l0,
                "above_h0": above_h0,
                "above_o0": above_o0,
                "vol_ratio_k": vol_ratio_k,
                "avg_vol_ratio_k": avg_vol_ratio_k,
                "fwd20": fwd20,
                "fwd40": fwd40,
                "fwd60": fwd60,
                "mae20": mae20,
                "mfe20": mfe20,
                "stopped": stopped,
                "trade_ret": trade_ret,
                "risk_pct": risk_pct
            })
            
    return pd.DataFrame(records)


def df_to_md(df):
    headers = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in df.iterrows():
        formatted = []
        for x in row.values:
            if isinstance(x, (float, np.floating)):
                formatted.append(f"{x:+.2f}%" if "Ret" in str(_) or "Alpha" in str(_) or "%" in str(_) else f"{x:.2f}")
            else:
                formatted.append(str(x))
        lines.append("| " + " | ".join(formatted) + " |")
    return "\n".join(lines)


def analyze_trajectories(traj):
    lines_out = []
    lines_out.append("# ESTUDIO DE TRAYECTORIAS Y PROBABILIDADES CONDICIONALES POST-CLÍMAX")
    lines_out.append("### Muestra: Russell 1000 (2004 - 2026) | Entradas evaluadas a Día +3, +5, +10, +15, +20\n")
    
    # ---------------- 1. PROBABILIDAD DE SUBIR SEGÚN LA ZONA DE PRECIO EN DÍA +3, +5, +10 ----------------
    print("\n" + "=" * 80)
    print("ANALISIS 1: PROBABILIDAD CONDICIONAL SEGUN ZONA DE PRECIO Y TIEMPO TRANSCURRIDO")
    print("=" * 80)
    
    zone_order = [
        "Breakout Alcista (Superó Máximo Clímax)",
        "Consolidación Fuerte (Entre Cierre y Máximo)",
        "Rebote Débil (+1% del suelo pero bajo Cierre)",
        "En el Suelo (-2% a +1%)",
        "Pérdida de Suelo (-2% a -8%)",
        "Colapso Continuado (<-8% del suelo)"
    ]
    
    lines_out.append("## 1. Probabilidad Condicional según Ubicación del Precio tras el Clímax\n")
    lines_out.append("¿Dónde está el precio respecto a la barra del clímax a los 3, 5 y 10 días, y qué probabilidad tiene de ganar los siguientes 20 días?\n")
    
    for k in [3, 5, 10, 15]:
        sub = traj[traj["days_post"] == k].copy()
        stats = []
        for z in zone_order:
            z_df = sub[sub["price_zone"] == z]
            n = len(z_df)
            if n < 30:
                continue
            p_up = (z_df["fwd20"] > 0).mean() * 100.0
            p_big_win = (z_df["fwd20"] > 10.0).mean() * 100.0
            p_big_loss = (z_df["fwd20"] < -10.0).mean() * 100.0
            avg_ret = z_df["fwd20"].mean()
            med_ret = z_df["fwd20"].median()
            avg_mae = z_df["mae20"].mean()
            win_trade = (z_df["trade_ret"] > 0).mean() * 100.0
            stop_rate = (z_df["stopped"] == 1).mean() * 100.0
            
            stats.append({
                "Zona a Día +" + str(k): z,
                "Casos": n,
                "Prob Subir (20d)": p_up,
                "Ret Medio (20d)": avg_ret,
                "Ret Mediano": med_ret,
                "Prob Ganar >+10%": p_big_win,
                "Prob Caer <-10%": p_big_loss,
                "Drawdown Medio": avg_mae,
                "Trade WinRate %": win_trade,
                "Tasa Stop %": stop_rate
            })
        df_res = pd.DataFrame(stats)
        print(f"\n--- ESTADO A DÍA +{k} ---")
        print(df_res[["Zona a Día +" + str(k), "Casos", "Prob Subir (20d)", "Ret Medio (20d)", "Trade WinRate %", "Tasa Stop %"]].to_string(index=False))
        
        lines_out.append(f"### Estado en Día +{k} Bursátil\n")
        lines_out.append(df_to_md(df_res))
        lines_out.append("\n")

    # ---------------- 2. REGLA ESPECÍFICA: DISTANCIA PORCENTUAL EXACTA RESPECTO AL PICO DE VOLUMEN ----------------
    print("\n" + "=" * 80)
    print("ANALISIS 2: REGLAS PORCENTUALES EXACTAS (SI ESTA X% DEL SUELO A LOS X DIAS)")
    print("=" * 80)
    
    lines_out.append("## 2. Matriz de Decisión: Distancia Porcentual Exacta desde el Mínimo de Clímax\n")
    
    pct_bins = [-100, -5.0, -2.0, 0.0, 3.0, 7.0, 15.0, 100.0]
    pct_labels = [
        "Caída Severa (<-5% bajo el suelo)",
        "Quiebre Leve (-5% a -2% bajo el suelo)",
        "Test Inmediato (-2% a 0% del suelo)",
        "Base Inmediata (0% a +3% sobre suelo)",
        "Rebote Inicial (+3% a +7% sobre suelo)",
        "Impulso Fuerte (+7% a +15% sobre suelo)",
        "Extensión Extrema (> +15% sobre suelo)"
    ]
    
    for k in [3, 5, 10]:
        sub = traj[traj["days_post"] == k].copy()
        sub["pct_group"] = pd.cut(sub["dist_l0"], bins=pct_bins, labels=pct_labels)
        stats = []
        for lbl in pct_labels:
            grp = sub[sub["pct_group"] == lbl]
            n = len(grp)
            if n < 30:
                continue
            stats.append({
                f"Distancia a Día +{k}": lbl,
                "Casos": n,
                "Prob Subir (20d)": (grp["fwd20"] > 0).mean() * 100.0,
                "Ret Medio (20d)": grp["fwd20"].mean(),
                "Ret Mediano": grp["fwd20"].median(),
                "Trade WinRate %": (grp["trade_ret"] > 0).mean() * 100.0,
                "Tasa Stop %": (grp["stopped"] == 1).mean() * 100.0,
                "Drawdown Medio": grp["mae20"].mean()
            })
        df_pct = pd.DataFrame(stats)
        print(f"\n--- DISTANCIA % A DÍA +{k} ---")
        print(df_pct.to_string(index=False))
        lines_out.append(f"### Distancia Porcentual a Día +{k}\n")
        lines_out.append(df_to_md(df_pct))
        lines_out.append("\n")

    # ---------------- 3. CONDICIÓN DE VOLUMEN SECO vs VOLUMEN PERSISTENTE ----------------
    print("\n" + "=" * 80)
    print("ANALISIS 3: ¿QUE PASA SI EL VOLUMEN SE SECA VS SI SIGUE ALTO?")
    print("=" * 80)
    
    lines_out.append("## 3. Comportamiento del Volumen: Volumen Seco vs Volumen Persistente\n")
    
    vol_bins = [0.0, 0.25, 0.45, 0.70, 100.0]
    vol_labels = [
        "Volumen Seco Exhausto (< 25% del Clímax)",
        "Volumen Moderadamente Bajo (25% a 45%)",
        "Volumen Normal / Medio (45% a 70%)",
        "Volumen Aún Pesado (> 70% del Clímax)"
    ]
    
    for k in [5, 10]:
        sub = traj[traj["days_post"] == k].copy()
        sub["vol_grp"] = pd.cut(sub["vol_ratio_k"], bins=vol_bins, labels=vol_labels)
        stats = []
        for lbl in vol_labels:
            grp = sub[sub["vol_grp"] == lbl]
            n = len(grp)
            if n < 30:
                continue
            stats.append({
                f"Volumen a Día +{k}": lbl,
                "Casos": n,
                "Prob Subir (20d)": (grp["fwd20"] > 0).mean() * 100.0,
                "Ret Medio (20d)": grp["fwd20"].mean(),
                "Trade WinRate %": (grp["trade_ret"] > 0).mean() * 100.0,
                "Tasa Stop %": (grp["stopped"] == 1).mean() * 100.0
            })
        df_vol = pd.DataFrame(stats)
        print(f"\n--- VOLUMEN A DÍA +{k} ---")
        print(df_vol.to_string(index=False))
        lines_out.append(f"### Volumen a Día +{k}\n")
        lines_out.append(df_to_md(df_vol))
        lines_out.append("\n")

    # ---------------- 4. PATRÓN SPRING: ROMPER EL MÍNIMO Y RECUPERARLO ----------------
    print("\n" + "=" * 80)
    print("ANALISIS 4: EL EFECTO SPRING (FALSO QUIEBRE Y RECUPERACION)")
    print("=" * 80)
    
    lines_out.append("## 4. El Efecto 'Spring' de Wyckoff: Perforar el Suelo y Recuperarlo\n")
    
    for k in [5, 10]:
        sub = traj[traj["days_post"] == k].copy()
        
        # Caso 1: Nunca perforó el mínimo del clímax
        grp1 = sub[sub["made_new_low"] == 0]
        # Caso 2: Perforó el mínimo pero hoy cerró por encima (Spring activo)
        grp2 = sub[sub["reclaimed_l0"] == 1]
        # Caso 3: Perforó el mínimo y hoy sigue por debajo (Falla bajista)
        grp3 = sub[(sub["made_new_low"] == 1) & (sub["reclaimed_l0"] == 0)]
        
        stats = []
        for name, g in [
            ("Mantuvo el Suelo Intacto (Nunca perforó L0)", grp1),
            ("Spring Confirmado (Perforó L0 pero recuperó Cierre >= L0)", grp2),
            ("Estructura Quebrada (Perforó L0 y sigue por debajo)", grp3)
        ]:
            stats.append({
                f"Estructura a Día +{k}": name,
                "Casos": len(g),
                "Prob Subir (20d)": (g["fwd20"] > 0).mean() * 100.0,
                "Ret Medio (20d)": g["fwd20"].mean(),
                "Trade WinRate %": (g["trade_ret"] > 0).mean() * 100.0,
                "Tasa Stop %": (g["stopped"] == 1).mean() * 100.0,
                "Drawdown Medio": g["mae20"].mean()
            })
        df_spring = pd.DataFrame(stats)
        print(f"\n--- EFECTO SPRING A DÍA +{k} ---")
        print(df_spring.to_string(index=False))
        lines_out.append(f"### Estructura de Suelo a Día +{k}\n")
        lines_out.append(df_to_md(df_spring))
        lines_out.append("\n")

    # Guardar reporte
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines_out))
    print(f"\nReporte completo guardado en: {OUT_REPORT}")


def main():
    print("Iniciando análisis de trayectorias condicionales...")
    events, stock_data, spy_df = load_data()
    print("Extrayendo checkpoints a Días +3, +5, +10, +15, +20...")
    traj = extract_trajectories(events, stock_data, spy_df)
    print(f"Total de observaciones de checkpoints: {len(traj)}")
    analyze_trajectories(traj)


if __name__ == "__main__":
    main()
