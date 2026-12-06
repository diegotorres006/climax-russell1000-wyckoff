#!/usr/bin/env python3
"""
MÓDULO: BUILD_RUSSELL1000_UNIVERSE
Descarga y filtra las 1000 empresas de mayor capitalización bursátil de EE.UU. (Russell 1000).
Genera C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000\01_DATA\russell1000_tickers.csv
"""

import urllib.request
import json
import os
import pandas as pd

OUTPUT_PATH = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000\01_DATA\russell1000_tickers.csv"

def fetch_russell1000_universe(target_count=1000):
    print("Obteniendo universo de acciones del mercado estadounidense (NASDAQ/NYSE/AMEX)...")
    url = 'https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=10000&offset=0&download=true'
    req = urllib.request.Request(url, headers={
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
        'Accept': 'application/json, text/plain, */*'
    })
    
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode('utf-8'))
        rows = data['data']['rows']
        df = pd.DataFrame(rows)
    
    print(f"Total empresas recibidas en crudo: {len(df)}")
    
    # 1. Normalizar capitalización
    df['marketCapNum'] = pd.to_numeric(df['marketCap'], errors='coerce')
    
    # 2. Filtrar clases de acciones complejas, warrants, unidades y preferentes
    # Mantener símbolos alfanuméricos limpios (1 a 5 letras, sin puntos, barras ni guiones raros)
    clean_mask = (
        (df['marketCapNum'] > 0) &
        (~df['symbol'].str.contains(r'[\^\/\.\+\=]', regex=True)) &
        (df['symbol'].str.len() <= 5)
    )
    df_clean = df[clean_mask].copy()
    
    # 3. Ordenar de mayor a menor capitalización bursátil
    df_clean = df_clean.sort_values(by='marketCapNum', ascending=False)
    
    # 4. Seleccionar las Top N (Russell 1000)
    r1000 = df_clean.head(target_count).copy()
    r1000 = r1000[['symbol', 'name', 'marketCapNum', 'sector', 'industry']]
    r1000.rename(columns={'marketCapNum': 'marketCap'}, inplace=True)
    
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    r1000.to_csv(OUTPUT_PATH, index=False)
    print(f"\n Universo Russell 1000 generado con éxito: {len(r1000)} tickers guardados en:")
    print(f"   -> {OUTPUT_PATH}")
    print(f"Rango de Capitalización: ${r1000['marketCap'].max()/1e12:.2f}T (Mayor: {r1000.iloc[0]['symbol']}) hasta ${r1000['marketCap'].min()/1e9:.2f}B (Mínimo: {r1000.iloc[-1]['symbol']})")
    return r1000

if __name__ == "__main__":
    fetch_russell1000_universe(1000)
