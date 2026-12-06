#!/usr/bin/env python3
"""
EVENT BUILDER V2 - Motor de eventos SIN look-ahead.

Correcciones respecto a V1 (ver 03_STATISTICAL_ANALYSIS/audit_v1.py):
  1. Re-test (Fase 2) detectado en tiempo real: la condicion se evalua dia a dia con
     informacion pasada. V1 usaba idxmin() sobre los 30 dias FUTUROS (compraba el minimo
     exacto conocido a posteriori) -> win rate de 88% ficticio.
  2. Un evento por episodio: cooldown de 20 sesiones por ticker (V1 contaba el mismo
     clímax varios dias seguidos: 38.5% de eventos duplicados).
  3. Entrada realista: apertura del dia SIGUIENTE a la senal (no el cierre de la senal).
  4. Benchmark: cada retorno se compara contra el promedio equiponderado del universo en
     la MISMA ventana de fechas (exceso). V1 no tenia baseline: "cualquier dia" ya daba +4.2%/60d.
  5. Simulacion de trade con stop y salida por tiempo, costes incluidos -> % acierto/falla real.
  6. Volumen relativo contra los 20 dias PREVIOS (V1 incluia el propio dia en la media).
  7. Universo limpio (solo comunes de EE.UU., sin preferentes/ADRs/clases duplicadas).

Uso como libreria: el escaner diario importa compute_features() y detect_signals() de aqui,
para que backtest y escaner usen exactamente la misma logica.
"""
import os
from collections import Counter
import numpy as np
import pandas as pd

BASE = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000"
CACHE = os.path.join(BASE, "01_DATA", "cache")
UNIVERSE = os.path.join(BASE, "01_DATA", "russell1000_v2.csv")
OUT_DIR = os.path.join(BASE, "02_FEATURE_ENGINEERING")
OUT_A = os.path.join(OUT_DIR, "events_A_climax.csv")
OUT_B = os.path.join(OUT_DIR, "events_B_retest.csv")

# ---------------- Parametros de deteccion (amplios: el filtrado fino se estudia despues) ----
A_DROP_20D = -10.0      # caida minima en 20 sesiones (%)
A_VOL_RATIO = 2.0       # volumen >= 2x la media de los 20 dias previos
MIN_PRICE = 5.0
MIN_DOLLAR_VOL_M = 20.0 # liquidez media 20d previa (millones USD)
MIN_HISTORY = 252
COOLDOWN = 20           # sesiones minimas entre eventos del mismo ticker

B_MIN_DAYS, B_MAX_DAYS = 7, 30   # ventana del re-test tras el climax
B_DIST_LO, B_DIST_HI = -4.0, 5.0 # cierre entre -4% y +5% del minimo del climax
B_DRY_MAX = 0.50                 # volumen del dia <= 50% del volumen del climax
B_BREAK = -8.0                   # si algun cierre cae >8% bajo el minimo -> estructura rota

HORIZONS = [5, 10, 20, 40, 60]
HOLD_DAYS = 40          # salida por tiempo del trade simulado
STOP_ATR = 0.5          # stop = minimo de referencia - 0.5 ATR
COST_PCT = 0.10         # coste ida+vuelta (comision + slippage) en %


def load_prices(ticker):
    p = os.path.join(CACHE, f"{ticker}.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    df.columns = [str(c).lower() for c in df.columns]
    if "date" not in df.columns:
        return None
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert(None).dt.normalize()
    df = df[["date", "open", "high", "low", "close", "volume"]].dropna()
    df = df[(df["close"] > 0) & (df["open"] > 0) & (df["high"] >= df["low"])]
    return df.drop_duplicates("date").set_index("date").sort_index()


def spy_context(spy):
    c = spy["close"]
    ctx = pd.DataFrame(index=spy.index)
    ctx["spy_drop_20d"] = (c / c.shift(20) - 1) * 100
    ctx["spy_above_ema200"] = (c > c.ewm(span=200, adjust=False).mean()).astype(int)
    ctx["spy_dist_52w"] = (c / spy["high"].rolling(252, min_periods=126).max() - 1) * 100
    return ctx


def compute_features(df, ctx):
    """Todas las variables usan solo datos hasta el cierre del dia (sin futuro)."""
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    f = pd.DataFrame(index=df.index)
    prev_v20 = v.shift(1).rolling(20).mean()
    f["vol_ratio"] = v / prev_v20.replace(0, np.nan)
    m60, s60 = v.shift(1).rolling(60).mean(), v.shift(1).rolling(60).std()
    f["vol_z60"] = (v - m60) / s60.replace(0, np.nan)
    f["dollar_vol20_m"] = (c * v).shift(1).rolling(20).mean() / 1e6
    for d in [5, 10, 20, 40, 60]:
        f[f"drop_{d}d"] = (c / c.shift(d) - 1) * 100
    f["drop_52w"] = (c / h.rolling(252, min_periods=126).max() - 1) * 100
    f["dist_ema50"] = (c / c.ewm(span=50, adjust=False).mean() - 1) * 100
    f["dist_ema200"] = (c / c.ewm(span=200, adjust=False).mean() - 1) * 100
    c1 = c.shift(1)
    tr = pd.concat([h - l, (h - c1).abs(), (l - c1).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    f["atr14"] = atr
    f["atr_pct"] = atr / c * 100
    rng = (h - l).replace(0, np.nan)
    f["close_loc"] = (c - l) / rng
    f["lower_wick"] = (np.minimum(o, c) - l) / rng
    f["is_green"] = (c >= o).astype(int)
    f["range_atr"] = (h - l) / atr.shift(1)
    f["gap_pct"] = (o / c1 - 1) * 100
    f["ret_1d"] = (c / c1 - 1) * 100
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi14"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    s = (c < c1).astype(int)
    f["down_streak"] = s.groupby((s == 0).cumsum()).cumsum()
    f["history_days"] = np.arange(len(df))
    f = f.join(ctx, how="left")
    return f


def raw_signal_mask(df, f):
    return ((f["drop_20d"] <= A_DROP_20D) & (f["vol_ratio"] >= A_VOL_RATIO) &
            (df["close"] >= MIN_PRICE) & (f["dollar_vol20_m"] >= MIN_DOLLAR_VOL_M) &
            (f["history_days"] >= MIN_HISTORY))


def apply_cooldown(indices, cooldown=COOLDOWN):
    out, last = [], -10**9
    for i in indices:
        if i - last >= cooldown:
            out.append(i); last = i
    return out


def find_retest(arr, t0):
    """Busca el re-test dia a dia usando SOLO informacion disponible en cada dia t.
    Devuelve (t, info) del primer dia que cumple, o (None, motivo)."""
    c, l, h, v = arr["c"], arr["l"], arr["h"], arr["v"]
    n = len(c)
    L0, V0 = l[t0], v[t0]
    if V0 <= 0:
        return None, "sin_volumen"
    minlow, maxhigh = L0, h[t0]
    for t in range(t0 + 1, min(t0 + B_MAX_DAYS + 1, n)):
        if (c[t] / L0 - 1) * 100 < B_BREAK:
            return None, "estructura_rota"
        minlow = min(minlow, l[t])
        maxhigh = max(maxhigh, h[t])
        if t >= t0 + B_MIN_DAYS:
            dist = (c[t] / L0 - 1) * 100
            dry = v[t] / V0
            if B_DIST_LO <= dist <= B_DIST_HI and dry <= B_DRY_MAX:
                return t, {"days_since_climax": t - t0, "dist_floor": dist, "dry_ratio": dry,
                           "undercut_pct": (minlow / L0 - 1) * 100,
                           "rally_before_test": (maxhigh / L0 - 1) * 100, "ref_low": minlow}
    if t0 + B_MAX_DAYS >= n:
        return None, "pendiente"
    return None, "sin_retest"


def simulate(arr, idx, stop, bench, spy_b, calpos):
    """Entrada en apertura de idx+1. Devuelve dict de resultados (NaN si no hay futuro)."""
    o, h, l, c = arr["o"], arr["h"], arr["l"], arr["c"]
    n = len(c)
    r = {"is_live": int(idx + 1 >= n)}
    if idx + 1 >= n:
        return r
    entry = o[idx + 1]
    r["entry"] = entry
    p = calpos[idx]
    for hz in HORIZONS:
        fwd = (c[idx + hz] / entry - 1) * 100 if idx + hz < n else np.nan
        b = bench[hz][p] * 100 if p >= 0 else np.nan
        sb = spy_b[hz][p] * 100 if p >= 0 else np.nan
        r[f"fwd_{hz}"], r[f"bench_{hz}"], r[f"spy_{hz}"] = fwd, b, sb
        r[f"exc_{hz}"] = fwd - b
    seg_end = min(idx + 21, n)
    r["mae_20"] = (l[idx + 1:seg_end].min() / entry - 1) * 100
    r["mfe_20"] = (h[idx + 1:seg_end].max() / entry - 1) * 100
    # ---- trade simulado ----
    risk = (entry - stop) / entry * 100
    r["risk_pct"] = risk
    if stop <= 0 or entry <= stop:
        r["trade_status"] = "invalido_gap_bajo_stop"
        return r
    exit_px, reason, days = None, None, None
    for k in range(idx + 1, min(idx + HOLD_DAYS, n - 1) + 1):
        if k > idx + 1 and o[k] <= stop:
            exit_px, reason, days = o[k], "stop_gap", k - idx; break
        if l[k] <= stop:
            exit_px, reason, days = stop, "stop", k - idx; break
    if exit_px is None:
        if idx + HOLD_DAYS < n:
            exit_px, reason, days = c[idx + HOLD_DAYS], "tiempo", HOLD_DAYS
        else:
            r["trade_status"] = "abierto"
            return r
    ret = (exit_px / entry - 1) * 100 - COST_PCT
    r.update({"trade_status": reason, "trade_ret": ret, "trade_R": ret / risk, "trade_days": days})
    return r


def build_benchmarks(data, cal):
    T = len(cal)
    tick = list(data)
    O = np.full((T, len(tick)), np.nan); C = np.full((T, len(tick)), np.nan)
    for j, t in enumerate(tick):
        d = data[t].reindex(cal)
        O[:, j] = d["open"].values; C[:, j] = d["close"].values
    bench = {}
    with np.errstate(all="ignore"):
        for hz in HORIZONS:
            b = np.full(T, np.nan)
            r = C[hz:T] / O[1:T - hz + 1] - 1
            r = np.clip(r, -0.95, 3.0)
            b[:T - hz] = np.nanmean(r, axis=1)
            bench[hz] = b
    return bench


def main():
    uni = pd.read_csv(UNIVERSE)
    meta = uni.set_index("symbol")
    spy = load_prices("SPY")
    cal = spy.index
    ctx = spy_context(spy)
    spy_b = {}
    so, sc = spy["open"].values, spy["close"].values
    for hz in HORIZONS:
        b = np.full(len(cal), np.nan)
        b[:len(cal) - hz] = sc[hz:] / so[1:len(cal) - hz + 1] - 1
        spy_b[hz] = b

    print("Cargando precios...")
    data = {}
    for t in uni["symbol"]:
        d = load_prices(t)
        if d is not None and len(d) > MIN_HISTORY + 60:
            data[t] = d
    print(f"Acciones con datos utilizables: {len(data)}/{len(uni)}")
    bench = build_benchmarks(data, cal)

    rows_A, rows_B, breadth = [], [], Counter()
    for k, (t, df) in enumerate(data.items()):
        f = compute_features(df, ctx)
        mask = raw_signal_mask(df, f).values
        raw_idx = np.flatnonzero(mask)
        for i in raw_idx:
            breadth[df.index[i]] += 1
        ev_idx = apply_cooldown(raw_idx)
        arr = {"o": df["open"].values, "h": df["high"].values, "l": df["low"].values,
               "c": df["close"].values, "v": df["volume"].values}
        calpos = cal.get_indexer(df.index)
        frec = f.to_dict("index")
        dates = df.index
        sector = meta.loc[t, "sector"] if t in meta.index else None
        last_B = -10**9
        for i in ev_idx:
            base = {"ticker": t, "sector": sector, "date": dates[i], "close": arr["c"][i]}
            base.update(frec[dates[i]])
            stopA = arr["l"][i] - STOP_ATR * base["atr14"]
            rows_A.append({**base, **simulate(arr, i, stopA, bench, spy_b, calpos)})
            # ---- Fase 2: re-test en tiempo real ----
            tb, info = find_retest(arr, i)
            if tb is None or tb - last_B < COOLDOWN:
                continue
            last_B = tb
            fb = frec[dates[tb]]
            rowb = {"ticker": t, "sector": sector, "date": dates[tb], "climax_date": dates[i],
                    "close": arr["c"][tb], "climax_low": arr["l"][i]}
            rowb.update({f"c_{key}": val for key, val in base.items()
                         if key not in ("ticker", "sector", "date", "close")})
            rowb.update({key: fb[key] for key in ("vol_ratio", "rsi14", "dist_ema50", "dist_ema200",
                                                  "drop_52w", "spy_drop_20d", "spy_above_ema200",
                                                  "spy_dist_52w", "atr14", "close_loc")})
            rowb.update({k2: v2 for k2, v2 in info.items() if k2 != "ref_low"})
            stopB = info["ref_low"] - STOP_ATR * fb["atr14"]
            rowb.update(simulate(arr, tb, stopB, bench, spy_b, calpos))
            rows_B.append(rowb)
        if (k + 1) % 200 == 0:
            print(f"  procesadas {k + 1}/{len(data)}")

    A = pd.DataFrame(rows_A); B = pd.DataFrame(rows_B)
    A["breadth_same_day"] = A["date"].map(breadth).fillna(0)
    B["breadth_climax_day"] = B["climax_date"].map(breadth).fillna(0)
    os.makedirs(OUT_DIR, exist_ok=True)
    A.to_csv(OUT_A, index=False); B.to_csv(OUT_B, index=False)
    print(f"\nEventos A (climax, 1 por episodio): {len(A)} -> {OUT_A}")
    print(f"Eventos B (re-test en tiempo real): {len(B)} -> {OUT_B}")


if __name__ == "__main__":
    main()
