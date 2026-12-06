#!/usr/bin/env python3
"""
MÓDULO: VARIABLE_IMPORTANCE & PATTERN DISCOVERY
Analiza estadísticamente las 35 variables extraídas para identificar:
1. Cuáles variables tienen un borde real (edge) y aumentan el win rate.
2. Cuáles variables son puro ruido y estorban.
3. El impacto exacto de la magnitud de la caída y del Segundo Test / Mínimo (Wyckoff).
"""

import os
import pandas as pd
import numpy as np

DATASET_PATH = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000\02_FEATURE_ENGINEERING\climax_dataset.csv"

def run_statistical_analysis():
    if not os.path.exists(DATASET_PATH):
        print(f"Error: {DATASET_PATH} no existe.")
        return
        
    df = pd.read_csv(DATASET_PATH)
    print("=" * 80)
    print(f"ANÁLISIS ESTADÍSTICO Y DESCUBRIMIENTO DE PATRONES DE CLÍMAX")
    print(f"Base de datos: {len(df)} eventos históricos analizados")
    print("=" * 80)
    
    # 1. Rendimiento Base sin filtros adicionales
    ret_20 = df['fwd_20d'].dropna()
    ret_60 = df['fwd_60d'].dropna()
    print(f"\n--- 1. RENDIMIENTO GENERAL BASE (Sin filtros extra) ---")
    print(f"Retorno a 20 Días (1 mes)  : Medio: {ret_20.mean():>+6.2f}% | Mediana: {ret_20.median():>+6.2f}% | Win Rate: {(ret_20 > 0).mean()*100:.1f}%")
    print(f"Retorno a 60 Días (3 meses): Medio: {ret_60.mean():>+6.2f}% | Mediana: {ret_60.median():>+6.2f}% | Win Rate: {(ret_60 > 0).mean()*100:.1f}%")
    
    # 2. PREGUNTA DEL USUARIO: ¿Qué pasa si la caída previa es más profunda?
    print(f"\n--- 2. IMPACTO DE LA PROFUNDIDAD DE LA CAÍDA PREVIA (drop_20d / drop_40d) ---")
    print(f"{'Filtro de Caída':<35} | {'Casos':<6} | {'Retorno 20d':<12} | {'Retorno 60d':<12} | {'Win Rate 60d':<12}")
    print("-" * 80)
    for drop_thresh in [-10.0, -15.0, -20.0, -25.0, -30.0]:
        sub = df[df['drop_20d'] <= drop_thresh]
        r20 = sub['fwd_20d'].dropna()
        r60 = sub['fwd_60d'].dropna()
        if len(r20) > 10:
            print(f"Caída 20d <= {drop_thresh:>5.1f}%{'':<18} | {len(sub):<6} | {r20.mean():>+10.2f}% | {r60.mean():>+10.2f}% | {(r60 > 0).mean()*100:>10.1f}%")
            
    # 3. IMPACTO DE LA INTENSIDAD DEL PICO DE VOLUMEN
    print(f"\n--- 3. IMPACTO DE LA INTENSIDAD DEL PICO DE VOLUMEN (vol_ratio_20d) ---")
    print(f"{'Multiplicador de Volumen':<35} | {'Casos':<6} | {'Retorno 20d':<12} | {'Retorno 60d':<12} | {'Win Rate 60d':<12}")
    print("-" * 80)
    for v_thresh in [2.0, 2.5, 3.0, 4.0, 5.0]:
        sub = df[df['vol_ratio_20d'] >= v_thresh]
        r20 = sub['fwd_20d'].dropna()
        r60 = sub['fwd_60d'].dropna()
        if len(r20) > 10:
            print(f"Volumen >= {v_thresh:>3.1f}x la media de 20d{'':<13} | {len(sub):<6} | {r20.mean():>+10.2f}% | {r60.mean():>+10.2f}% | {(r60 > 0).mean()*100:>10.1f}%")

    # 4. PREGUNTA DEL USUARIO: ¿Qué pasa si después de x tiempo del pico de volumen hay otro mínimo? (WYCKOFF SECONDARY TEST)
    print(f"\n--- 4. PATRÓN WYCKOFF: EL SEGUNDO TEST / MÍNIMO (Re-test en 5-30 días) ---")
    print(f"{'Escenario de Re-Test':<45} | {'Casos':<6} | {'Ret 30d Post-Test':<18} | {'Win Rate':<10}")
    print("-" * 85)
    
    # Caso A: El segundo mínimo hace un Higher Low (No perfora el mínimo del clímax)
    hl_mask = (df['sec_depth_pct'] > -1.0) & (df['sec_depth_pct'] < 5.0)
    sub_hl = df[hl_mask]
    r_hl = sub_hl['fwd_30d_from_test'].dropna()
    print(f"A. Segundo Test como Higher Low (Aguanta el suelo) | {len(sub_hl):<6} | {r_hl.mean():>+16.2f}% | {(r_hl > 0).mean()*100:>8.1f}%")
    
    # Caso B: Spring / Shakeout (Perfora ligeramente el mínimo del clímax por -1% a -4% y absorbe)
    spring_mask = (df['sec_depth_pct'] <= -1.0) & (df['sec_depth_pct'] >= -5.0)
    sub_sp = df[spring_mask]
    r_sp = sub_sp['fwd_30d_from_test'].dropna()
    print(f"B. Spring / Falso Quiebre (-1% a -5% bajo clímax)    | {len(sub_sp):<6} | {r_sp.mean():>+16.2f}% | {(r_sp > 0).mean()*100:>8.1f}%")
    
    # Caso C: Volumen seco en el segundo test (< 50% del volumen del clímax)
    dry_mask = (df['sec_vol_ratio_to_climax'] <= 0.50) & (df['sec_depth_pct'] >= -5.0)
    sub_dry = df[dry_mask]
    r_dry = sub_dry['fwd_30d_from_test'].dropna()
    print(f"C. Re-Test con Volumen SECO (<50% del clímax)        | {len(sub_dry):<6} | {r_dry.mean():>+16.2f}% | {(r_dry > 0).mean()*100:>8.1f}%")
    
    # Caso D: Desplome continuo (El segundo test rompe por más de -8% = Cuchillo cayendo)
    fail_mask = df['sec_depth_pct'] < -8.0
    sub_fail = df[fail_mask]
    r_fail = sub_fail['fwd_30d_from_test'].dropna()
    print(f"D. Ruptura bajista violenta (Rompe > -8% el clímax)  | {len(sub_fail):<6} | {r_fail.mean():>+16.2f}% | {(r_fail > 0).mean()*100:>8.1f}%")

    # 5. MORFOLOGÍA DE LA VELA DE CLÍMAX: ¿Vela verde / martillo vs vela roja cerrada en mínimos?
    print(f"\n--- 5. MORFOLOGÍA DE LA VELA DE CLÍMAX (Absorción vs Cierre en Mínimos) ---")
    sub_hammer = df[df['candle_close_loc'] >= 0.50]  # Cerró en la mitad superior
    sub_bottom = df[df['candle_close_loc'] < 0.20]   # Cerró pegado al piso absoluto
    r_ham = sub_hammer['fwd_60d'].dropna()
    r_bot = sub_bottom['fwd_60d'].dropna()
    print(f"Vela con Absorción (Cierre en mitad superior)     : Retorno 60d: {r_ham.mean():>+6.2f}% | Win Rate: {(r_ham > 0).mean()*100:.1f}% ({len(sub_hammer)} casos)")
    print(f"Vela Débil (Cierre en mínimos absolutos de la vela): Retorno 60d: {r_bot.mean():>+6.2f}% | Win Rate: {(r_bot > 0).mean()*100:.1f}% ({len(sub_bottom)} casos)")

    # 6. RANKING DE CORRELACIONES: Cuáles variables AYUDAN y cuáles ESTORBAN
    print(f"\n--- 6. RANKING DE VARIABLES: QUÉ SUMA Y QUÉ RESTA ---")
    features_to_check = [
        'drop_5d', 'drop_10d', 'drop_20d', 'drop_40d', 'drop_from_52w_high',
        'vol_ratio_20d', 'vol_ratio_50d', 'vol_zscore', 'candle_close_loc',
        'lower_wick_ratio', 'is_green', 'gap_down_pct', 'sec_vol_ratio_to_climax'
    ]
    corrs = df[features_to_check].apply(lambda x: x.corr(df['fwd_60d'])).sort_values(ascending=False)
    print(f"{'Variable':<26} | {'Correlación con Retorno 60d':<28} | {'Impacto Práctico'}")
    print("-" * 80)
    for var, c in corrs.items():
        if abs(c) > 0.05:
            direction = "[+] FACTOR CLAVE (Predictivo significativo)" if c > 0 else "[-] FACTOR INVERSO (A mayor caida previa, mayor rebote)"
        else:
            direction = "[o] RUIDO (Poco poder predictivo aislado)"
        print(f"{var:<26} | {c:>+26.4f} | {direction}")
    print("=" * 80)

if __name__ == "__main__":
    run_statistical_analysis()
