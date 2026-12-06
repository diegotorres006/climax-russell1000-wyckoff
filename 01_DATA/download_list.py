#!/usr/bin/env python3
"""Descarga 20 anos (2004+) para una lista de tickers (archivo txt) + SPY como benchmark."""
import os, sys, time
import pandas as pd
import yfinance as yf

CACHE = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000\01_DATA\cache"

def save(df_t, t):
    df_t = df_t.dropna().reset_index()
    if len(df_t) < 50:
        return False
    df_t.columns = [str(c).lower() for c in df_t.columns]
    df_t.to_csv(os.path.join(CACHE, f"{t}.csv"), index=False)
    return True

def main(list_file):
    tickers = [l.strip() for l in open(list_file) if l.strip()]
    tickers = sorted(set(tickers + ["SPY"]))
    ok = 0
    for i in range(0, len(tickers), 50):
        b = tickers[i:i + 50]
        print(f"Lote {i // 50 + 1}: {b[0]}..{b[-1]}")
        try:
            data = yf.download(b, start="2004-01-01", group_by="ticker", auto_adjust=True, threads=True, progress=False)
            for t in b:
                try:
                    if t in data.columns.get_level_values(0):
                        ok += save(data[t].copy(), t)
                except Exception:
                    pass
        except Exception as e:
            print("Error lote:", e); time.sleep(3)
    print(f"Guardados: {ok}/{len(tickers)}")

if __name__ == "__main__":
    main(sys.argv[1])
