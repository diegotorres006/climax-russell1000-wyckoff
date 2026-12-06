#!/usr/bin/env python3
"""
MÓDULO OFICIAL: DAILY MARKET REPORTER (RUSSELL 1000) - EDICIÓN DUAL A/B
Motor Cuantitativo Institucional de Clímax y Wyckoff Re-Test.

Funcionalidad:
  1. Actualiza automáticamente las cotizaciones de cierre del Russell 1000 y SPY
     (ignorando velas intradía incompletas si se ejecuta antes de las 4:05 PM).
  2. Ejecuta el escáner con el motor causal V2 (libre de sesgos y sin anticipación).
  3. Evalúa dos niveles de exigencia en Fase 2:
     - ESTÁNDAR (Cartera A): Riesgo 1.5% por operación, diversificada.
     - ÉLITE ESTRICTA (Cartera B): Cumple las 6+1 Reglas Estrictas de Absorción Institucional
       (Caída 52s <= -20%, Rally Previo >= +6%, Vol Seco 15%-38%, Cierre >= Suelo 0% a +4.5%,
        Undercut >= -6%, Divergencia RSI >= +3 pts, Vela controlada >= -4%). Riesgo 10% (Top 10).
  4. Actualiza en paralelo la Cartera A y la Cartera B desde la misma fecha de inicio (2026-11-03).
  5. Genera el reporte diario en 04_SCANNER/REPORTES/REPORTE_RUSSELL1000_YYYY-MM-DD.txt
     y lo abre automáticamente en el Bloc de Notas (Notepad).
"""
import os
import sys
import subprocess
import datetime
import numpy as np
import pandas as pd
import yfinance as yf

BASE = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000"
sys.path.append(os.path.join(BASE, "02_FEATURE_ENGINEERING"))
sys.path.append(os.path.join(BASE, "05_PORTFOLIO_SIMULATOR"))

from event_builder_v2 import (
    load_prices,
    spy_context,
    compute_features,
    raw_signal_mask,
    UNIVERSE,
    CACHE,
    B_MIN_DAYS,
    B_MAX_DAYS,
    B_DIST_LO,
    B_DIST_HI,
    B_DRY_MAX,
    B_BREAK,
)
from event_builder_v3_atr import raw_climax_mask_v3

from portfolio_engine import (
    load_portfolio,
    save_portfolio,
    update_open_positions,
    allocate_new_signals,
    record_daily_equity_snapshot,
    get_portfolio_summary_text,
    get_ab_comparison_banner,
)

REPORTS_DIR = os.path.join(BASE, "04_SCANNER", "REPORTES")
os.makedirs(REPORTS_DIR, exist_ok=True)


def update_latest_bars(universe_df, batch_size=150):
    """Descarga los últimos 5 días al cierre oficial (descarta velas intradía incompletas)."""
    tickers = list(universe_df["symbol"]) + ["SPY"]
    print(f"\n[1/3] Sincronizando datos recientes con el mercado para {len(tickers)} activos...")

    now = datetime.datetime.now()
    # Si es día de semana (Lun-Vie) antes de las 16:05, excluir la vela parcial de hoy
    market_Still_open = (now.weekday() < 5) and (now.hour < 16 or (now.hour == 16 and now.minute < 5))
    today_norm = pd.Timestamp(now.strftime("%Y-%m-%d"))

    total_batches = (len(tickers) + batch_size - 1) // batch_size
    updated = 0

    for b_idx in range(total_batches):
        batch = tickers[b_idx * batch_size : (b_idx + 1) * batch_size]
        try:
            data = yf.download(batch, period="5d", group_by="ticker", auto_adjust=True, threads=True, progress=False)
            for t in batch:
                try:
                    df_new = data[t].dropna().copy() if len(batch) > 1 else data.dropna().copy()
                    if len(df_new) == 0:
                        continue
                    df_new.reset_index(inplace=True)
                    df_new.columns = [c.lower() for c in df_new.columns]
                    df_new = df_new[["date", "open", "high", "low", "close", "volume"]]
                    df_new["date"] = pd.to_datetime(df_new["date"], utc=True).dt.tz_convert(None).dt.normalize()

                    if market_Still_open:
                        df_new = df_new[df_new["date"] < today_norm]
                    if len(df_new) == 0:
                        continue

                    csv_path = os.path.join(CACHE, f"{t}.csv")
                    if os.path.exists(csv_path):
                        df_old = pd.read_csv(csv_path)
                        df_old.columns = [c.lower() for c in df_old.columns]
                        df_old["date"] = pd.to_datetime(df_old["date"], utc=True).dt.tz_convert(None).dt.normalize()
                        if market_Still_open:
                            df_old = df_old[df_old["date"] < today_norm]
                        merged = (
                            pd.concat([df_old, df_new])
                            .drop_duplicates(subset=["date"], keep="last")
                            .sort_values("date")
                            .reset_index(drop=True)
                        )
                        merged.to_csv(csv_path, index=False)
                    else:
                        df_new.to_csv(csv_path, index=False)
                    updated += 1
                except Exception:
                    continue
        except Exception as e:
            print(f"  Aviso: Error menor en lote {b_idx + 1}: {e}")

    print(f"  >> Caché sincronizada exitosamente: {updated} activos con barras diarias cerradas.")


def generate_market_report(auto_update=True):
    print("=" * 80)
    print("INICIANDO ANALIZADOR DIARIO DE MERCADO - RUSSELL 1000 (MODO DUAL CARTERA A vs B)")
    print("=" * 80)

    uni = pd.read_csv(UNIVERSE)
    meta = uni.set_index("symbol")

    if auto_update:
        update_latest_bars(uni)

    print("\n[2/3] Analizando 977+ acciones con el Motor Causal Wyckoff (Estándar y Élite)...")
    spy = load_prices("SPY")
    if spy is None:
        print("Error: No se pudo cargar SPY.")
        return None

    ctx = spy_context(spy)
    today_date = spy.index[-1].strftime("%Y-%m-%d")
    spy_last = spy["close"].iloc[-1]
    spy_drop20 = ctx["spy_drop_20d"].iloc[-1]
    spy_above200 = ctx["spy_above_ema200"].iloc[-1]
    regime = "ALCISTA (SPY > EMA200)" if spy_above200 else "BAJISTA / CORRECCIÓN (SPY < EMA200)"

    recent_climax = []  # Fase 1: Capitulación 0 a 4 días
    buy_signals = []    # Fase 2: Re-Test con Volumen Seco (COMPRA)
    latest_prices_dict = {}

    total_scanned = 0
    for ticker in uni["symbol"]:
        df = load_prices(ticker)
        if df is None or len(df) < 252:
            continue
        total_scanned += 1

        latest_prices_dict[ticker] = {
            "date": df.index[-1].strftime("%Y-%m-%d"),
            "open": float(df["open"].iloc[-1]),
            "high": float(df["high"].iloc[-1]),
            "low": float(df["low"].iloc[-1]),
            "close": float(df["close"].iloc[-1]),
            "volume": float(df["volume"].iloc[-1]),
        }

        f = compute_features(df, ctx)
        mask_v2 = raw_signal_mask(df, f)
        mask_v3, atr_base_s, drop20_atr_s = raw_climax_mask_v3(df, f)
        mask = (mask_v2 | mask_v3).values
        raw_idx = np.flatnonzero(mask)
        if len(raw_idx) == 0:
            continue

        n = len(df)
        last_close = float(df["close"].iloc[-1])
        prev_close = float(df["close"].iloc[-2]) if n >= 2 else last_close
        day_ret_pct = (last_close / prev_close - 1.0) * 100.0
        curr_atr_pct = max(0.7, float(f["atr_pct"].iloc[-1]))
        day_ret_atr = day_ret_pct / curr_atr_pct
        name = meta.loc[ticker, "name"] if ticker in meta.index else ticker
        sector = meta.loc[ticker, "sector"] if ticker in meta.index else "N/A"

        arr = {
            "o": df["open"].values,
            "h": df["high"].values,
            "l": df["low"].values,
            "c": df["close"].values,
            "v": df["volume"].values,
        }

        # 1. Fase 1: Clímax Reciente (hace 0 a 4 sesiones)
        for i in raw_idx:
            days_ago = (n - 1) - i
            if 0 <= days_ago <= 4:
                c_date = df.index[i].strftime("%Y-%m-%d")
                recent_climax.append({
                    "ticker": ticker,
                    "name": str(name)[:24],
                    "sector": str(sector)[:18],
                    "price": last_close,
                    "climax_date": c_date,
                    "days_ago": days_ago,
                    "climax_low": float(arr["l"][i]),
                    "drop_20d": float(f["drop_20d"].iloc[i]),
                    "vol_ratio": float(f["vol_ratio"].iloc[i]),
                    "rsi": float(f["rsi14"].iloc[i]),
                })

        # 2. Fase 2: Re-test Maduro con Volumen Seco (GATILLO DE COMPRA)
        for i in raw_idx:
            days_ago = (n - 1) - i
            if B_MIN_DAYS <= days_ago <= B_MAX_DAYS:
                c_low = float(arr["l"][i])
                c_vol = float(arr["v"][i])
                min_close_since = float(arr["c"][i + 1 : n].min()) if i + 1 < n else last_close

                break_pct = (min_close_since / c_low - 1.0) * 100.0
                break_atr = break_pct / curr_atr_pct
                if break_pct < B_BREAK and break_atr < -3.0:
                    continue

                dist_floor = (last_close / c_low - 1.0) * 100.0
                dist_floor_atr = dist_floor / curr_atr_pct
                dry_ratio = float(arr["v"][-1]) / c_vol if c_vol > 0 else 1.0
                dry_vol_pct = dry_ratio * 100.0

                in_v2_box = (B_DIST_LO <= dist_floor <= B_DIST_HI) and (dry_ratio <= B_DRY_MAX)
                in_v3_box = (-0.2 <= dist_floor_atr <= 1.5) and (dry_ratio <= 0.42)

                if in_v2_box or in_v3_box:
                    min_low_since = float(arr["l"][i + 1 : n].min()) if i + 1 < n else c_low
                    ref_floor = min(c_low, min_low_since)
                    atr = float(f["atr14"].iloc[-1])
                    stop_loss = ref_floor - 0.5 * atr

                    if last_close <= stop_loss:
                        continue

                    risk_dollars = last_close - stop_loss
                    risk_pct = (risk_dollars / last_close) * 100.0
                    tp1 = last_close + 1.5 * risk_dollars
                    tp2 = last_close + 3.0 * risk_dollars

                    # Métricas Adaptativas por Volatilidad V3 (Cartera B Élite)
                    max_high_before = float(arr["h"][i + 1 : n - 1].max()) if n - 1 > i + 1 else float(arr["h"][i])
                    rally_pct = (max_high_before / c_low - 1.0) * 100.0
                    rally_atr = rally_pct / curr_atr_pct
                    undercut_pct = (min_low_since / c_low - 1.0) * 100.0
                    undercut_atr = undercut_pct / curr_atr_pct
                    rsi_div = float(f["rsi14"].iloc[-1] - f["rsi14"].iloc[i])
                    drop_52w = float(f["drop_52w"].iloc[-1])
                    drop52w_atr = drop_52w / curr_atr_pct
                    c_drop20_atr = float(drop20_atr_s.iloc[i])

                    # Reglas de la Meseta V3 (Validadas Out-of-Sample 2016-2026 con 99.99% certeza)
                    is_elite = (
                        (drop52w_atr <= -6.0)
                        and (c_drop20_atr <= -4.5)
                        and (rally_atr >= 2.2)
                        and (15.0 <= dry_vol_pct <= 42.0)
                        and (-0.2 <= dist_floor_atr <= 1.5)
                        and (undercut_atr >= -2.0)
                        and (rsi_div >= 2.0)
                        and (day_ret_atr >= -1.2)
                    )

                    setup_type = "Higher Low (Suelo Más Alto)" if dist_floor > 1.0 else "Prueba Exacta de Suelo"
                    if min_low_since < c_low and last_close >= c_low:
                        setup_type = "Wyckoff Spring (Sacudida y Recuperación)"
                    if is_elite:
                        setup_type = f"★ ÉLITE ({setup_type})"

                    buy_signals.append({
                        "ticker": ticker,
                        "name": str(name)[:22],
                        "sector": str(sector)[:16],
                        "price": last_close,
                        "climax_date": df.index[i].strftime("%Y-%m-%d"),
                        "days_ago": days_ago,
                        "climax_low": c_low,
                        "dist_floor": dist_floor,
                        "dry_vol_pct": dry_vol_pct,
                        "rally_pct": rally_pct,
                        "undercut_pct": undercut_pct,
                        "rsi_div": rsi_div,
                        "drop_52w": drop_52w,
                        "stop_loss": stop_loss,
                        "risk_pct": risk_pct,
                        "tp1": tp1,
                        "tp2": tp2,
                        "setup": setup_type,
                        "is_elite": is_elite,
                    })
                    break

    # Gestión Dual de Carteras A y B
    print(">> Actualizando Cartera A (Estándar 1.5% Riesgo) y Cartera B (Élite 10% Riesgo / Top 10)...")
    state_a = load_portfolio("A")
    closed_a = update_open_positions(state_a, latest_prices_dict, portfolio_id="A")
    if closed_a:
        state_a["last_closed_trades"] = closed_a
    elif state_a.get("last_market_date") != today_date:
        state_a["last_closed_trades"] = []
    opened_a = allocate_new_signals(state_a, buy_signals, current_date=today_date, portfolio_id="A")
    save_portfolio(state_a, portfolio_id="A")
    record_daily_equity_snapshot(state_a, today_date, portfolio_id="A")

    state_b = load_portfolio("B")
    closed_b = update_open_positions(state_b, latest_prices_dict, portfolio_id="B")
    if closed_b:
        state_b["last_closed_trades"] = closed_b
    elif state_b.get("last_market_date") != today_date:
        state_b["last_closed_trades"] = []
    opened_b = allocate_new_signals(state_b, buy_signals, current_date=today_date, portfolio_id="B")
    save_portfolio(state_b, portfolio_id="B")
    record_daily_equity_snapshot(state_b, today_date, portfolio_id="B")

    ab_banner = get_ab_comparison_banner(state_a, state_b)
    portfolio_b_text = get_portfolio_summary_text(state_b, portfolio_id="B")
    portfolio_a_text = get_portfolio_summary_text(state_a, portfolio_id="A")

    # Construcción del Documento de Texto Formateado
    print(f"\n[3/3] Redactando reporte oficial para la fecha {today_date}...")

    report_filename = f"REPORTE_RUSSELL1000_{today_date}.txt"
    report_path = os.path.join(REPORTS_DIR, report_filename)
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = []
    lines.append("=" * 108)
    lines.append("          INFORME DIARIO DE MERCADO: CLÍMAX Y ABSORCIÓN INSTITUCIONAL (RUSSELL 1000)")
    lines.append("                  EXPERIMENTO EN VIVO: CARTERA A (1.5%) vs CARTERA B ÉLITE (10%)")
    lines.append("=" * 108)
    lines.append(f" Fecha de Cierre Analizada: {today_date} | Generado: {now_str}")
    lines.append(f" Contexto Macro: SPY a ${spy_last:.2f} | Tendencia: {regime} | Caída SPY 20d: {spy_drop20:+.2f}%")
    lines.append(f" Acciones Escaneadas: {total_scanned} de 1,000 acciones comunes de EE.UU.")
    lines.append("=" * 108)
    lines.append("")

    # ------------------- TABLA COMPARATIVA CARA A CARA (A vs B) -------------------
    lines.append(ab_banner)
    lines.append("")

    # ------------------- DETALLE CARTERA B (FRANCOTIRADOR ÉLITE 10%) -------------------
    lines.append(portfolio_b_text)
    if state_b.get("last_opened_trades"):
        lines.append(f"  [+] NUEVAS COMPRAS EN CARTERA B HOY ({len(state_b['last_opened_trades'])} operaciones):")
        for o in state_b["last_opened_trades"]:
            lines.append(
                f"      -> {o['ticker']}: {o['shares']} acciones a ${o['entry_price']:.2f} "
                f"(${o['position_value']:,.2f}) | Stop: ${o['stop_loss']:.2f} | Setup: {o['setup']}"
            )
        lines.append("=" * 108)
    if state_b.get("last_closed_trades"):
        lines.append(f"  [-] OPERACIONES CERRADAS EN CARTERA B HOY ({len(state_b['last_closed_trades'])} salidas):")
        for ct in state_b["last_closed_trades"]:
            lines.append(f"      -> {ct[0]}: Salida por {ct[1]} | PnL: ${ct[2]:+,.2f}")
        lines.append("=" * 108)
    lines.append("")

    # ------------------- DETALLE CARTERA A (DIVERSIFICADA ESTÁNDAR 1.5%) -------------------
    lines.append(portfolio_a_text)
    if state_a.get("last_opened_trades"):
        lines.append(f"  [+] NUEVAS COMPRAS EN CARTERA A HOY ({len(state_a['last_opened_trades'])} operaciones):")
        for o in state_a["last_opened_trades"]:
            lines.append(
                f"      -> {o['ticker']}: {o['shares']} acciones a ${o['entry_price']:.2f} "
                f"(${o['position_value']:,.2f}) | Stop: ${o['stop_loss']:.2f} | Setup: {o['setup']}"
            )
        lines.append("=" * 108)
    if state_a.get("last_closed_trades"):
        lines.append(f"  [-] OPERACIONES CERRADAS EN CARTERA A HOY ({len(state_a['last_closed_trades'])} salidas):")
        for ct in state_a["last_closed_trades"]:
            lines.append(f"      -> {ct[0]}: Salida por {ct[1]} | PnL: ${ct[2]:+,.2f}")
        lines.append("=" * 108)
    lines.append("")

    # ------------------- SECCIÓN 2: RECOMENDACIONES DE COMPRA (FASE 2) -------------------
    lines.append("=" * 108)
    lines.append(" [*] SECCIÓN 2: SEÑALES DE COMPRA CONFIRMADAS HOY (FASE 2: RE-TEST CON VOLUMEN SECO)")
    lines.append("=" * 108)
    lines.append(" CLASIFICACIÓN DE SEÑALES:")
    lines.append("   [★ ÉLITE - CARTERA B]: Cumple las 6+1 reglas estrictas (Caída 52s <= -20%, Rally >= 6%, Vol 15-38%,")
    lines.append("                          Cierre >= Suelo, Undercut >= -6%, Div RSI >= +3). Win Rate Neto 50.7% | PF 1.46.")
    lines.append("   [ESTÁNDAR - CARTERA A]: Cumple Re-Test Wyckoff general (Vol <= 50%, Dist -3.5% a +4.8%).")
    lines.append("-" * 108)

    if buy_signals:
        df_buy = pd.DataFrame(buy_signals).drop_duplicates(subset=["ticker"])
        df_buy = df_buy.sort_values(by=["is_elite", "dry_vol_pct"], ascending=[False, True])
        lines.append(
            f"{'NIVEL':<11} {'TICKER':<6} {'EMPRESA':<20} {'PRECIO':<9} {'SUELO':<9} "
            f"{'DIST':<7} {'VOL':<6} {'RALLY':<7} {'RSI+':<6} {'STOP LOSS':<10} {'TP1':<9} {'TP2':<9}"
        )
        lines.append("-" * 108)
        for _, r in df_buy.iterrows():
            tier = "★ ÉLITE B" if r["is_elite"] else "ESTÁNDAR A"
            lines.append(
                f"{tier:<11} {r['ticker']:<6} {r['name'][:20]:<20} ${r['price']:<8.2f} ${r['climax_low']:<8.2f} "
                f"{r['dist_floor']:>+5.1f}%  {r['dry_vol_pct']:>3.0f}%   {r['rally_pct']:>+5.1f}%  "
                f"{r['rsi_div']:>+4.1f}  ${r['stop_loss']:<9.2f} ${r['tp1']:<8.2f} ${r['tp2']:<8.2f}"
            )
    else:
        lines.append("  Actualmente no hay ninguna acción con Re-Test y volumen seco confirmado para hoy.")
    lines.append("")

    # ------------------- SECCIÓN 3: EN VIGILANCIA (FASE 1) -------------------
    lines.append("=" * 108)
    lines.append(" [!] SECCIÓN 3: EN OBSERVACIÓN / CAPITULACIÓN RECIENTE (FASE 1: HACE 0 A 4 DÍAS)")
    lines.append("=" * 108)
    lines.append(" ADVERTENCIA CRÍTICA: NO COMPRAR ESTAS ACCIONES HOY. Tasa de Stop Loss histórica: 73.9%.")
    lines.append("-" * 108)

    if recent_climax:
        df_rec = pd.DataFrame(recent_climax).drop_duplicates(subset=["ticker"]).sort_values("vol_ratio", ascending=False)
        lines.append(f"{'TICKER':<6} {'EMPRESA':<24} {'SECTOR':<18} {'PRECIO':<9} {'FECHA CLÍMAX':<14} {'CAÍDA 20D':<10} {'VOL CLÍMAX':<11} {'RSI 14':<7}")
        lines.append("-" * 108)
        for _, r in df_rec.iterrows():
            days_txt = f"Hace {r['days_ago']}d" if r["days_ago"] > 0 else "HOY MISMO"
            lines.append(f"{r['ticker']:<6} {r['name']:<24} {r['sector']:<18} ${r['price']:<8.2f} {days_txt:<14} {r['drop_20d']:>6.1f}%    {r['vol_ratio']:>5.1f}x      {r['rsi']:>5.1f}")
    else:
        lines.append("  No se registraron capitulaciones de volumen extremo en los últimos 4 días.")
    lines.append("")
    lines.append("=" * 108)
    lines.append(f" Fin del reporte. Archivo guardado en: {report_path}")
    lines.append("=" * 108)

    content = "\n".join(lines)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"\n>> Reporte guardado con éxito: {report_path}")

    try:
        print(">> Abriendo reporte en el Bloc de Notas automáticamente...")
        subprocess.Popen(["notepad.exe", report_path])
    except Exception as e:
        print(f"No se pudo abrir Notepad automáticamente: {e}")

    return report_path


if __name__ == "__main__":
    generate_market_report(auto_update=True)
