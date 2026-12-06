#!/usr/bin/env python3
"""
MÓDULO: FEATURE_EXTRACTOR
Motor de extracción de variables cuantitativas para el análisis de Clímax de Volumen y Suelos en el Russell 1000.
Extrae más de 25 variables técnicas, morfológicas, de volumen, y patrones de re-test (Wyckoff).
"""

import os
import glob
import numpy as np
import pandas as pd

CACHE_DIR = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000\01_DATA\cache"
FEATURES_OUTPUT = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000\02_FEATURE_ENGINEERING\climax_dataset.csv"

def compute_stock_features(df, ticker):
    """
    Toma el DataFrame OHLCV de una acción y calcula todas las variables.
    """
    if len(df) < 260:
        return []
    
    df = df.sort_values(by='date').reset_index(drop=True)
    
    # 1. Medias y Volatilidad
    df['vol_ma20'] = df['volume'].rolling(20).mean()
    df['vol_ma50'] = df['volume'].rolling(50).mean()
    df['vol_std60'] = df['volume'].rolling(60).std()
    df['vol_zscore'] = (df['volume'] - df['volume'].rolling(60).mean()) / df['vol_std60'].replace(0, np.nan)
    df['vol_rank252'] = df['volume'].rolling(252).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) > 0 else 0.5, raw=False)
    
    # ATR 14
    high_low = df['high'] - df['low']
    high_close = (df['high'] - df['close'].shift(1)).abs()
    low_close = (df['low'] - df['close'].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr14'] = tr.rolling(14).mean()
    
    # Medias de precio
    df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
    df['ema200'] = df['close'].ewm(span=200, adjust=False).mean()
    df['high_252'] = df['high'].rolling(252, min_periods=50).max()
    
    # 2. Caídas previas
    for d in [5, 10, 20, 40, 60, 90]:
        df[f'drop_{d}d'] = (df['close'] / df['close'].shift(d) - 1.0) * 100.0
    
    df['drop_from_52w_high'] = (df['close'] / df['high_252'] - 1.0) * 100.0
    df['dist_ema50_pct'] = (df['close'] / df['ema50'] - 1.0) * 100.0
    df['dist_ema200_pct'] = (df['close'] / df['ema200'] - 1.0) * 100.0
    
    # 3. Morfología de la vela
    candle_range = (df['high'] - df['low']).replace(0, np.nan)
    df['candle_close_loc'] = (df['close'] - df['low']) / candle_range
    df['lower_wick_ratio'] = (df[['open', 'close']].min(axis=1) - df['low']) / candle_range
    df['is_green'] = (df['close'] >= df['open']).astype(int)
    df['candle_range_atr'] = candle_range / df['atr14'].replace(0, np.nan)
    df['gap_down_pct'] = (df['open'] / df['close'].shift(1) - 1.0) * 100.0
    df['vol_ratio_20d'] = df['volume'] / df['vol_ma20'].replace(0, np.nan)
    df['vol_ratio_50d'] = df['volume'] / df['vol_ma50'].replace(0, np.nan)
    df['dollar_volume_m'] = (df['volume'] * df['close']) / 1e6
    
    # Filtro base amplio de candidato a clímax para no saturar memoria:
    # Caída previa en 20d <= -8% O en 40d <= -12% Y volumen >= 1.8x la media
    candidate_mask = (
        ((df['drop_20d'] <= -8.0) | (df['drop_40d'] <= -12.0) | (df['drop_from_52w_high'] <= -20.0)) &
        (df['vol_ratio_20d'] >= 1.8) &
        (df['dollar_volume_m'] >= 5.0)  # Liquidez mínima $5M diarios
    )
    
    candidate_indices = df.index[candidate_mask].tolist()
    records = []
    n = len(df)
    
    for idx in candidate_indices:
        # Requerimos al menos 60 días posteriores para evaluar resultados a futuro
        if idx + 60 >= n:
            continue
            
        row = df.iloc[idx]
        entry_price = row['close']
        climax_low = row['low']
        climax_vol = row['volume']
        
        # --- Targets Forward (Rendimientos puros) ---
        fwd_5d = (df.iloc[idx + 5]['close'] / entry_price - 1.0) * 100.0 if idx + 5 < n else np.nan
        fwd_10d = (df.iloc[idx + 10]['close'] / entry_price - 1.0) * 100.0 if idx + 10 < n else np.nan
        fwd_20d = (df.iloc[idx + 20]['close'] / entry_price - 1.0) * 100.0 if idx + 20 < n else np.nan
        fwd_40d = (df.iloc[idx + 40]['close'] / entry_price - 1.0) * 100.0 if idx + 40 < n else np.nan
        fwd_60d = (df.iloc[idx + 60]['close'] / entry_price - 1.0) * 100.0 if idx + 60 < n else np.nan
        
        # --- MAE (Máxima Caída Adversa) y MFE (Máxima Subida Favorable) en 20 días ---
        sub_20 = df.iloc[idx+1 : idx+21]
        mae_20d = ((sub_20['low'].min() / entry_price) - 1.0) * 100.0
        mfe_20d = ((sub_20['high'].max() / entry_price) - 1.0) * 100.0
        
        # --- Wyckoff Secondary Test / Re-test del Mínimo (Próximos 5 a 30 días) ---
        sub_test = df.iloc[idx+5 : min(idx+35, n)]
        if len(sub_test) > 0:
            sec_min_idx = sub_test['low'].idxmin()
            sec_row = df.loc[sec_min_idx]
            days_to_sec_low = sec_min_idx - idx
            sec_low_price = sec_row['low']
            
            # ¿Hizo un nuevo mínimo más bajo (Undercut / Spring) o un Higher Low?
            sec_depth_pct = ((sec_low_price / climax_low) - 1.0) * 100.0
            # Volumen en el segundo mínimo comparado con el volumen del clímax
            sec_vol_ratio_to_climax = sec_row['volume'] / climax_vol if climax_vol > 0 else 1.0
            
            # Rendimiento a 30 días después del segundo test
            post_test_idx = min(sec_min_idx + 30, n - 1)
            fwd_30d_from_test = ((df.iloc[post_test_idx]['close'] / sec_row['close']) - 1.0) * 100.0
        else:
            days_to_sec_low = np.nan
            sec_depth_pct = np.nan
            sec_vol_ratio_to_climax = np.nan
            fwd_30d_from_test = np.nan
            
        # Stop loss inicial recomendado: mínimo del clímax - 0.5 * ATR
        risk_per_share = entry_price - (climax_low - 0.5 * row['atr14'])
        risk_pct = (risk_per_share / entry_price) * 100.0 if risk_per_share > 0 else 5.0
        
        # Ratio 2R y 3R de éxito
        hit_2R = 1 if mfe_20d >= (2.0 * risk_pct) and mae_20d > -risk_pct else 0
        hit_3R = 1 if mfe_20d >= (3.0 * risk_pct) and mae_20d > -risk_pct else 0
        
        records.append({
            'ticker': ticker,
            'date': row['date'],
            'close': entry_price,
            # Variables de Caída Previa
            'drop_5d': row['drop_5d'],
            'drop_10d': row['drop_10d'],
            'drop_20d': row['drop_20d'],
            'drop_40d': row['drop_40d'],
            'drop_60d': row['drop_60d'],
            'drop_from_52w_high': row['drop_from_52w_high'],
            'dist_ema50_pct': row['dist_ema50_pct'],
            'dist_ema200_pct': row['dist_ema200_pct'],
            # Variables de Volumen
            'vol_ratio_20d': row['vol_ratio_20d'],
            'vol_ratio_50d': row['vol_ratio_50d'],
            'vol_zscore': row['vol_zscore'],
            'vol_rank252': row['vol_rank252'],
            'dollar_volume_m': row['dollar_volume_m'],
            # Variables Morfológicas de la Vela
            'candle_close_loc': row['candle_close_loc'],
            'lower_wick_ratio': row['lower_wick_ratio'],
            'is_green': row['is_green'],
            'candle_range_atr': row['candle_range_atr'],
            'gap_down_pct': row['gap_down_pct'],
            # Variables del Segundo Test (Wyckoff)
            'days_to_sec_low': days_to_sec_low,
            'sec_depth_pct': sec_depth_pct,
            'sec_vol_ratio_to_climax': sec_vol_ratio_to_climax,
            'fwd_30d_from_test': fwd_30d_from_test,
            # Métricas de Resultados y Retornos
            'fwd_5d': fwd_5d,
            'fwd_10d': fwd_10d,
            'fwd_20d': fwd_20d,
            'fwd_40d': fwd_40d,
            'fwd_60d': fwd_60d,
            'mae_20d': mae_20d,
            'mfe_20d': mfe_20d,
            'risk_pct': risk_pct,
            'hit_2R': hit_2R,
            'hit_3R': hit_3R
        })
        
    return records

def process_all_cache():
    files = glob.glob(os.path.join(CACHE_DIR, "*.csv"))
    print(f"Procesando extracción de variables sobre {len(files)} activos en caché local...")
    
    all_events = []
    for i, f in enumerate(files):
        ticker = os.path.basename(f).replace(".csv", "")
        try:
            df = pd.read_csv(f)
            events = compute_stock_features(df, ticker)
            all_events.extend(events)
        except Exception as e:
            continue
            
    df_result = pd.DataFrame(all_events)
    os.makedirs(os.path.dirname(FEATURES_OUTPUT), exist_ok=True)
    df_result.to_csv(FEATURES_OUTPUT, index=False)
    
    print("\n Extracción completada exitosamente:")
    print(f"   -> Archivo generado: {FEATURES_OUTPUT}")
    print(f"   -> Total eventos de Clímax detectados e indexados: {len(df_result)}")
    print(f"   -> Número de variables calculadas por evento: {len(df_result.columns)}")
    return df_result

if __name__ == "__main__":
    process_all_cache()
