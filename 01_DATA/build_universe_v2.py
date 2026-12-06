#!/usr/bin/env python3
"""
UNIVERSO V2 - Aproximacion fiel al Russell 1000 (reglas de FTSE Russell):
  - Solo empresas con pais = United States (Russell excluye extranjeras/ADRs)
  - Solo acciones comunes (sin preferentes, depositarias, notas, warrants, units, rights)
  - Una sola clase por empresa (GOOGL/GOOG -> se queda la de mayor capitalizacion)
  - Top 1000 por capitalizacion
LIMITACION CONOCIDA: es la lista de HOY. Ver README sobre sesgo de supervivencia.
"""
import json, os, re, urllib.request
import pandas as pd

OUT = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000\01_DATA\russell1000_v2.csv"

def main():
    url = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=10000&offset=0&download=true"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    df = pd.DataFrame(json.loads(urllib.request.urlopen(req, timeout=20).read())["data"]["rows"])
    print(f"Crudo: {len(df)}")

    df["marketCap"] = pd.to_numeric(df["marketCap"], errors="coerce")
    df = df[df["marketCap"] > 0]
    df = df[df["country"].fillna("") == "United States"]
    print(f"Solo EE.UU.: {len(df)}")

    bad = r"Depositary|Preferred|Pfd|Notes|Debenture|Warrant|\bUnits?\b|\bRights?\b|Trust Preferred|Fixed-to-Floating|% "
    df = df[~df["name"].str.contains(bad, case=False, regex=True, na=False)]
    df = df[~df["symbol"].str.contains(r"[\^/\.\+=]", regex=True)]
    print(f"Solo acciones comunes: {len(df)}")

    # Una clase por empresa
    def stem(n):
        n = re.split(r"\s+(Class|Common|Series|Ordinary|Capital Stock)\b", n, flags=re.I)[0]
        return re.sub(r"[^a-z0-9]", "", n.lower())
    df["stem"] = df["name"].map(stem)
    df = df.sort_values("marketCap", ascending=False).drop_duplicates("stem", keep="first")
    print(f"Sin clases duplicadas: {len(df)}")

    top = df.head(1000)[["symbol", "name", "marketCap", "sector", "industry", "ipoyear"]]
    top.to_csv(OUT, index=False)
    print(f"\nUniverso V2 guardado: {len(top)} -> {OUT}")
    print(f"Rango: {top['symbol'].iloc[0]} ${top['marketCap'].iloc[0]/1e12:.2f}T ... {top['symbol'].iloc[-1]} ${top['marketCap'].iloc[-1]/1e9:.2f}B")

if __name__ == "__main__":
    main()
