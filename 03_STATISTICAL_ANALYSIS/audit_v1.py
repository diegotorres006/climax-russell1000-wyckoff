#!/usr/bin/env python3
"""
AUDITORÍA DEL BACKTEST V1: cuantifica cada sesgo encontrado en feature_extractor.py
"""
import os, glob
import numpy as np
import pandas as pd

BASE = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000"
CACHE = os.path.join(BASE, "01_DATA", "cache")
DS = os.path.join(BASE, "02_FEATURE_ENGINEERING", "climax_dataset.csv")
UNI = os.path.join(BASE, "01_DATA", "russell1000_tickers.csv")

ev = pd.read_csv(DS, parse_dates=["date"])
uni = pd.read_csv(UNI)

print("=" * 90)
print("AUDITORIA 1: EVENTOS DUPLICADOS (mismo episodio contado varios dias seguidos)")
ev = ev.sort_values(["ticker", "date"])
ev["gap_days"] = ev.groupby("ticker")["date"].diff().dt.days
consec = (ev["gap_days"] <= 7).sum()
print(f"Eventos totales: {len(ev)} | Eventos a <=7 dias calendario del anterior (mismo ticker): {consec} ({consec/len(ev)*100:.1f}%)")

print("\nAUDITORIA 2: LOOK-AHEAD en el 'segundo test' (idxmin sobre ventana FUTURA)")
d = ev[ev["sec_depth_pct"] < -8.0]["fwd_30d_from_test"].dropna()
print(f"Escenario 'rompe >8% bajo el climax' (deberia ser malo): ret medio {d.mean():+.2f}%, win {(d>0).mean()*100:.1f}%")
print("-> Gana porque compra EXACTAMENTE en el minimo de los proximos 30 dias, conocido solo a posteriori.")

print("\nAUDITORIA 3: BASELINE INCONDICIONAL (cualquier dia, mismas acciones, mismo periodo)")
rets60, rets20 = [], []
files = glob.glob(os.path.join(CACHE, "*.csv"))
for f in files:
    try:
        df = pd.read_csv(f)
        c = df["close"].values
        if len(c) < 300:
            continue
        r60 = c[60:] / c[:-60] - 1
        r20 = c[20:] / c[:-20] - 1
        rets60.append(r60[::5]); rets20.append(r20[::5])
    except Exception:
        pass
r60 = np.concatenate(rets60) * 100; r20 = np.concatenate(rets20) * 100
print(f"Cualquier dia al azar -> 20d: {r20.mean():+.2f}% (win {(r20>0).mean()*100:.1f}%) | 60d: {r60.mean():+.2f}% (win {(r60>0).mean()*100:.1f}%)")
s60 = ev["fwd_60d"].dropna()
print(f"Senal V1 (sin filtros)     -> 60d: {s60.mean():+.2f}% (win {(s60>0).mean()*100:.1f}%)")
print(f"Ventaja REAL de la senal V1 a 60d sobre el azar: {s60.mean()-r60.mean():+.2f} pts")
ann = ((1 + r60.mean()/100) ** (252/60) - 1) * 100
print(f"Retorno anualizado implicito del universo: {ann:.1f}%/anio (SPY historico ~10%) -> SESGO DE SUPERVIVENCIA")

print("\nAUDITORIA 4: UNIVERSO CONTAMINADO (no es Russell 1000 real)")
bad = uni[uni["name"].str.contains("Depositary|Preferred|Notes|Debentures|Warrant|Unit", case=False, na=False)]
adr = uni[uni["name"].str.contains("American Depositary|ADS|Ordinary Shares", case=False, na=False)]
print(f"Preferentes/depositarias/notas: {len(bad)} -> ej: {bad['symbol'].head(8).tolist()}")
print(f"ADRs / extranjeras (Russell las excluye): ~{len(adr)} -> ej: {adr['symbol'].head(8).tolist()}")
dup = uni["name"].str.split().str[0].duplicated(keep=False)
print(f"Posibles clases duplicadas misma empresa: {dup.sum()} -> ej: {uni[dup]['symbol'].head(8).tolist()}")

print("\nAUDITORIA 5: EVENTOS CONCENTRADOS EN LAS MISMAS FECHAS (no son independientes)")
top = ev.groupby(ev["date"].dt.to_period("M")).size().sort_values(ascending=False).head(5)
print(top.to_string())
print(f"Meses unicos con eventos: {ev['date'].dt.to_period('M').nunique()}")
print("=" * 90)
