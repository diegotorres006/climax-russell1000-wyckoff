#!/usr/bin/env python3
"""
MÓDULO: DOWNLOAD_HISTORY (20 AÑOS: 2004 - 2026)
Descarga y almacena en caché local los datos diarios de las 1000 acciones del Russell 1000.
Descarga con 20 años de historia continua (desde 2004).
"""

import os
import sys
import time
import pandas as pd
import yfinance as yf

DATA_DIR = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000\01_DATA"
CACHE_DIR = os.path.join(DATA_DIR, "cache")
TICKERS_CSV = os.path.join(DATA_DIR, "russell1000_tickers.csv")

def download_universe_data(start_date="2004-01-01", max_tickers=None, batch_size=50):
    os.makedirs(CACHE_DIR, exist_ok=True)
    
    if not os.path.exists(TICKERS_CSV):
        print(f"Error: No existe {TICKERS_CSV}. Ejecuta primero build_russell1000_universe.py")
        return
    
    tickers_df = pd.read_csv(TICKERS_CSV)
    all_tickers = tickers_df['symbol'].tolist()
    if max_tickers:
        all_tickers = all_tickers[:max_tickers]
        
    print("=" * 80)
    print(f"DESCARGA DE DATOS HISTÓRICOS DE 20 AÑOS (DESDE {start_date})")
    print(f"Universo Objetivo: {len(all_tickers)} acciones del Russell 1000")
    print("=" * 80)
    
    # 1. Comprobar qué tickers ya tienen historial desde 2004
    pending_tickers = []
    for t in all_tickers:
        cache_file = os.path.join(CACHE_DIR, f"{t}.csv")
        if not os.path.exists(cache_file):
            pending_tickers.append(t)
        else:
            try:
                # Comprobar si el archivo existente tiene datos desde <= 2005
                df_head = pd.read_csv(cache_file, nrows=2)
                if len(df_head) > 0 and 'date' in df_head.columns:
                    first_date = str(df_head['date'].iloc[0])[:4]
                    if int(first_date) > 2005:
                        pending_tickers.append(t)
            except Exception:
                pending_tickers.append(t)
                
    already_ready = len(all_tickers) - len(pending_tickers)
    print(f"Listas con 20 años en caché: {already_ready} | Pendientes por descargar: {len(pending_tickers)}")
    
    if not pending_tickers:
        print("¡Todas las 1000 acciones ya están completamente descargadas con 20 años de historia!")
        return
        
    # 2. Descargar en lotes con yfinance multithreading
    total_batches = (len(pending_tickers) + batch_size - 1) // batch_size
    success_count = already_ready
    
    for b_idx in range(total_batches):
        batch = pending_tickers[b_idx * batch_size : (b_idx + 1) * batch_size]
        print(f"\n[Lote {b_idx + 1}/{total_batches}] Descargando 20 años de {len(batch)} tickers ({batch[0]} ... {batch[-1]})...")
        
        try:
            data = yf.download(batch, start=start_date, group_by='ticker', auto_adjust=True, threads=True, progress=False)
            
            for t in batch:
                try:
                    if len(batch) == 1:
                        df_t = data.dropna().copy()
                    else:
                        if t in data.columns.levels[0]:
                            df_t = data[t].dropna().copy()
                        else:
                            continue
                    
                    if len(df_t) > 50:
                        df_t.reset_index(inplace=True)
                        df_t.rename(columns={'Date': 'date', 'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close', 'Volume': 'volume'}, inplace=True)
                        save_path = os.path.join(CACHE_DIR, f"{t}.csv")
                        df_t.to_csv(save_path, index=False)
                        success_count += 1
                except Exception as e:
                    continue
        except Exception as e:
            print(f"Error descargando lote {b_idx + 1}: {e}")
            time.sleep(2)
            
    print(f"\n Descarga finalizada: {len(os.listdir(CACHE_DIR))} acciones guardadas en {CACHE_DIR}")

if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    download_universe_data(start_date="2004-01-01", max_tickers=limit, batch_size=50)
