#!/usr/bin/env python3
"""
MÓDULO: PORTFOLIO_ENGINE (Simulador Cuantitativo Dual A/B - $10,000 USD c/u)
Contabilidad Margin / Apalancamiento Real hasta 2.0x.

Compara en vivo dos filosofías de gestión de capital desde la misma fecha de inicio (2026-11-03):
  - CARTERA A (Diversificada / Estándar):
      * Filtro Fase 2 Estándar (Re-Test Wyckoff con volumen <= 50%).
      * Riesgo por operación: 1.5% de la Equidad ($150 USD).
      * Tope por posición: 25% de la Equidad ($2,500 USD = 12.5% del poder de compra 2x).
  - CARTERA B (Francotirador Élite / Concentrada Top 10):
      * Filtro Estricto Élite (6+1 Reglas Institucionales validadas en 20 años).
      * Riesgo por operación: 10.0% de la Equidad ($1,000 USD).
      * Tope por posición: 50% de la Equidad ($5,000 USD = 25% del poder de compra 2x), máx 10 acciones.
"""

import os
import sys
import json
import datetime
import pandas as pd
import numpy as np

BASE = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000"
SIM_DIR = os.path.join(BASE, "05_PORTFOLIO_SIMULATOR")
os.makedirs(SIM_DIR, exist_ok=True)

INITIAL_CAPITAL = 10000.0
MAX_LEVERAGE = 2.0
COMMISSION_PCT = 0.05  # 0.05% por operación

PORTFOLIO_CONFIGS = {
    "A": {
        "id": "A",
        "title": "CARTERA A (DIVERSIFICADA ESTÁNDAR - RIESGO 1.5% / MÁS ACCIONES)",
        "short_name": "Cartera A (Estándar 1.5%)",
        "risk_per_trade_pct": 1.5,
        "max_position_size_pct": 25.0,  # % sobre Equidad ($2,500 en $10k)
        "max_open_positions": 15,
        "elite_only": False,
        "state_file": os.path.join(SIM_DIR, "portfolio_state.json"),
        "trades_file": os.path.join(SIM_DIR, "trade_history.csv"),
        "equity_file": os.path.join(SIM_DIR, "daily_equity_curve.csv"),
    },
    "B": {
        "id": "B",
        "title": "CARTERA B (FRANCOTIRADOR ÉLITE TOP 10 - RIESGO 10% / PARÁMETROS ESTRICTOS)",
        "short_name": "Cartera B (Élite 10%)",
        "risk_per_trade_pct": 10.0,
        "max_position_size_pct": 50.0,  # % sobre Equidad ($5,000 en $10k = 25% de exposición 2x)
        "max_open_positions": 10,
        "elite_only": True,
        "state_file": os.path.join(SIM_DIR, "portfolio_state_B.json"),
        "trades_file": os.path.join(SIM_DIR, "trade_history_B.csv"),
        "equity_file": os.path.join(SIM_DIR, "daily_equity_curve_B.csv"),
    },
}


def get_config(portfolio_id="A"):
    return PORTFOLIO_CONFIGS[portfolio_id]


def init_portfolio(portfolio_id="A", force_reset=False, created_date=None):
    cfg = get_config(portfolio_id)
    state_file = cfg["state_file"]
    if not force_reset and os.path.exists(state_file):
        with open(state_file, "r", encoding="utf-8") as f:
            state = json.load(f)
            state.setdefault("portfolio_id", portfolio_id)
            state.setdefault("last_market_date", "")
            state.setdefault("last_opened_trades", [])
            state.setdefault("last_closed_trades", [])
            return state

    now_str = created_date or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    state = {
        "portfolio_id": portfolio_id,
        "initial_capital": INITIAL_CAPITAL,
        "cash": INITIAL_CAPITAL,
        "equity": INITIAL_CAPITAL,
        "margin_borrowed": 0.0,
        "realized_pnl": 0.0,
        "unrealized_pnl": 0.0,
        "high_watermark": INITIAL_CAPITAL,
        "max_drawdown_pct": 0.0,
        "open_positions": {},
        "closed_trades_count": 0,
        "winning_trades_count": 0,
        "losing_trades_count": 0,
        "last_market_date": "",
        "last_opened_trades": [],
        "last_closed_trades": [],
        "created_at": now_str,
        "last_updated": now_str,
    }
    save_portfolio(state, portfolio_id=portfolio_id)
    return state


load_portfolio = init_portfolio


def save_portfolio(state, portfolio_id=None):
    pid = portfolio_id or state.get("portfolio_id", "A")
    cfg = get_config(pid)
    state["portfolio_id"] = pid
    state["last_updated"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(cfg["state_file"], "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def update_open_positions(state, latest_prices_dict, portfolio_id=None):
    pid = portfolio_id or state.get("portfolio_id", "A")
    closed_in_run = []
    open_pos = state["open_positions"]

    total_unrealized = 0.0
    tickers_to_remove = []

    for ticker, pos in open_pos.items():
        if ticker not in latest_prices_dict:
            unrealized = (pos["current_price"] - pos["entry_price"]) * pos["shares"]
            pos["unrealized_pnl"] = unrealized
            pos["unrealized_pnl_pct"] = (pos["current_price"] / pos["entry_price"] - 1.0) * 100.0
            total_unrealized += unrealized
            continue

        bar = latest_prices_dict[ticker]
        curr_price = float(bar["close"])
        low_price = float(bar["low"])
        high_price = float(bar["high"])
        date_str = str(bar["date"])

        pos["current_price"] = curr_price
        last_eval = pos.get("last_eval_date", pos.get("entry_date", ""))

        # Idempotencia por fecha de mercado: solo evaluar salidas e incrementar días si es una nueva sesión
        if date_str > last_eval:
            pos["days_held"] = pos.get("days_held", 0) + 1
            pos["last_eval_date"] = date_str

            entry = float(pos["entry_price"])
            shares = int(pos["shares"])
            stop = float(pos["stop_loss"])
            tp1 = float(pos["tp1"])
            tp2 = float(pos["tp2"])

            # 1. Comprobar Stop Loss
            if low_price <= stop:
                exit_price = stop
                gross_proceeds = shares * exit_price
                cost = shares * entry
                commission = (cost + gross_proceeds) * (COMMISSION_PCT / 100.0)
                pnl = (gross_proceeds - cost) - commission
                pnl_pct = (exit_price / entry - 1.0) * 100.0

                record_closed_trade(ticker, pos, exit_price, date_str, pnl, pnl_pct, "STOP_LOSS", portfolio_id=pid)
                state["cash"] += gross_proceeds - commission
                state["realized_pnl"] += pnl
                state["closed_trades_count"] += 1
                if pnl > 0:
                    state["winning_trades_count"] += 1
                else:
                    state["losing_trades_count"] += 1
                tickers_to_remove.append(ticker)
                closed_in_run.append([ticker, "STOP_LOSS", round(pnl, 2)])
                continue

            # 2. Comprobar Take Profit 2 (Cierre completo)
            if high_price >= tp2:
                exit_price = tp2
                gross_proceeds = shares * exit_price
                cost = shares * entry
                commission = (cost + gross_proceeds) * (COMMISSION_PCT / 100.0)
                pnl = (gross_proceeds - cost) - commission
                pnl_pct = (exit_price / entry - 1.0) * 100.0

                record_closed_trade(ticker, pos, exit_price, date_str, pnl, pnl_pct, "TAKE_PROFIT_2", portfolio_id=pid)
                state["cash"] += gross_proceeds - commission
                state["realized_pnl"] += pnl
                state["closed_trades_count"] += 1
                state["winning_trades_count"] += 1
                tickers_to_remove.append(ticker)
                closed_in_run.append([ticker, "TAKE_PROFIT_2", round(pnl, 2)])
                continue

            # 3. Comprobar Take Profit 1 (Toma parcial del 50% + Stop a Break-Even)
            if high_price >= tp1 and not pos.get("tp1_hit", False):
                half_shares = shares // 2
                if half_shares > 0:
                    exit_price = tp1
                    gross_proceeds = half_shares * exit_price
                    cost = half_shares * entry
                    commission = (cost + gross_proceeds) * (COMMISSION_PCT / 100.0)
                    pnl_part = (gross_proceeds - cost) - commission
                    pnl_pct_part = (exit_price / entry - 1.0) * 100.0

                    pos_part = dict(pos)
                    pos_part["shares"] = half_shares
                    record_closed_trade(ticker, pos_part, exit_price, date_str, pnl_part, pnl_pct_part, "TP1_PARCIAL_50%", portfolio_id=pid)

                    state["cash"] += gross_proceeds - commission
                    state["realized_pnl"] += pnl_part
                    pos["shares"] -= half_shares
                    pos["position_value"] = pos["shares"] * entry
                    pos["tp1_hit"] = True
                    pos["stop_loss"] = entry  # Mover stop a Break-Even tras TP1
                    closed_in_run.append([ticker, "TP1_PARCIAL", round(pnl_part, 2)])

            # 4. Salida por Tiempo (40 sesiones de mercado)
            if pos["days_held"] >= 40:
                shares_now = int(pos["shares"])
                exit_price = curr_price
                gross_proceeds = shares_now * exit_price
                cost = shares_now * entry
                commission = (cost + gross_proceeds) * (COMMISSION_PCT / 100.0)
                pnl = (gross_proceeds - cost) - commission
                pnl_pct = (exit_price / entry - 1.0) * 100.0

                record_closed_trade(ticker, pos, exit_price, date_str, pnl, pnl_pct, "TIEMPO_40D", portfolio_id=pid)
                state["cash"] += gross_proceeds - commission
                state["realized_pnl"] += pnl
                state["closed_trades_count"] += 1
                if pnl > 0:
                    state["winning_trades_count"] += 1
                else:
                    state["losing_trades_count"] += 1
                tickers_to_remove.append(ticker)
                closed_in_run.append([ticker, "TIEMPO_40D", round(pnl, 2)])
                continue

        entry = float(pos["entry_price"])
        unrealized = (curr_price - entry) * pos["shares"]
        pos["unrealized_pnl"] = unrealized
        pos["unrealized_pnl_pct"] = (curr_price / entry - 1.0) * 100.0
        total_unrealized += unrealized

    for t in tickers_to_remove:
        del state["open_positions"][t]

    invested_capital = sum(p["shares"] * p["current_price"] for p in state["open_positions"].values())
    state["equity"] = state["cash"] + invested_capital
    state["unrealized_pnl"] = total_unrealized
    state["margin_borrowed"] = max(0.0, -state["cash"])

    if state["equity"] > state["high_watermark"]:
        state["high_watermark"] = state["equity"]
    dd = (state["equity"] - state["high_watermark"]) / state["high_watermark"] * 100.0
    if dd < state["max_drawdown_pct"]:
        state["max_drawdown_pct"] = dd

    return closed_in_run


def allocate_new_signals(state, qualified_signals, current_date, portfolio_id=None):
    pid = portfolio_id or state.get("portfolio_id", "A")
    cfg = get_config(pid)

    # Si ya se procesaron entradas para esta fecha exacta, mantener idempotencia
    if state.get("last_market_date") == current_date:
        return state.get("last_opened_trades", [])

    opened_trades = []
    equity = state["equity"]
    max_portfolio_exposure = equity * MAX_LEVERAGE

    invested_capital = sum(p["shares"] * p["current_price"] for p in state["open_positions"].values())
    available_buying_power = max(0.0, max_portfolio_exposure - invested_capital)

    if available_buying_power < 300 or len(state["open_positions"]) >= cfg["max_open_positions"]:
        state["last_market_date"] = current_date
        state["last_opened_trades"] = opened_trades
        return opened_trades

    dollar_risk_target = equity * (cfg["risk_per_trade_pct"] / 100.0)
    max_pos_val = equity * (cfg["max_position_size_pct"] / 100.0)

    # Filtrar según tipo de cartera (Élite vs Estándar)
    if cfg["elite_only"]:
        candidates = [s for s in qualified_signals if s.get("is_elite", False)]
    else:
        candidates = list(qualified_signals)

    def rank_score(s):
        score = 0.0
        if s.get("is_elite", False):
            score += 50.0
        if "Spring" in s.get("setup", ""):
            score += 20.0
        score += max(0.0, 50.0 - float(s.get("dry_vol_pct", 50.0)))
        score += min(20.0, max(0.0, float(s.get("rsi_div", 0.0))))
        return score

    sorted_signals = sorted(candidates, key=rank_score, reverse=True)

    for sig in sorted_signals:
        if len(state["open_positions"]) >= cfg["max_open_positions"]:
            break
        ticker = sig["ticker"]
        if ticker in state["open_positions"]:
            continue

        entry_price = float(sig["price"])
        stop_loss = float(sig["stop_loss"])
        tp1 = float(sig["tp1"])
        tp2 = float(sig["tp2"])

        risk_per_share = entry_price - stop_loss
        if risk_per_share <= 0:
            continue

        ideal_shares = int(dollar_risk_target / risk_per_share)
        if ideal_shares <= 0:
            continue

        position_value = ideal_shares * entry_price

        if position_value > max_pos_val:
            ideal_shares = int(max_pos_val / entry_price)
            position_value = ideal_shares * entry_price

        if position_value > available_buying_power:
            ideal_shares = int(available_buying_power / entry_price)
            position_value = ideal_shares * entry_price

        if ideal_shares <= 0 or position_value < 300:
            continue

        commission = position_value * (COMMISSION_PCT / 100.0)
        state["cash"] -= (position_value + commission)
        available_buying_power -= position_value

        pos = {
            "ticker": ticker,
            "name": sig.get("name", ticker),
            "sector": sig.get("sector", "N/A"),
            "entry_date": current_date,
            "last_eval_date": current_date,
            "entry_price": entry_price,
            "shares": ideal_shares,
            "position_value": position_value,
            "stop_loss": stop_loss,
            "tp1": tp1,
            "tp2": tp2,
            "tp1_hit": False,
            "days_held": 0,
            "current_price": entry_price,
            "unrealized_pnl": 0.0,
            "unrealized_pnl_pct": 0.0,
            "setup": sig.get("setup", "Re-Test Wyckoff"),
            "is_elite": bool(sig.get("is_elite", False)),
        }
        state["open_positions"][ticker] = pos
        opened_trades.append(pos)

    invested_capital = sum(p["shares"] * p["current_price"] for p in state["open_positions"].values())
    state["equity"] = state["cash"] + invested_capital
    state["margin_borrowed"] = max(0.0, -state["cash"])
    if state["equity"] > state["high_watermark"]:
        state["high_watermark"] = state["equity"]
    dd = (state["equity"] - state["high_watermark"]) / state["high_watermark"] * 100.0
    if dd < state["max_drawdown_pct"]:
        state["max_drawdown_pct"] = dd

    state["last_market_date"] = current_date
    state["last_opened_trades"] = opened_trades
    return opened_trades


def record_closed_trade(ticker, pos, exit_price, exit_date, pnl, pnl_pct, reason, portfolio_id="A"):
    cfg = get_config(portfolio_id)
    trades_file = cfg["trades_file"]
    rec = {
        "ticker": ticker,
        "name": pos.get("name", ticker),
        "sector": pos.get("sector", "N/A"),
        "setup": pos.get("setup", "N/A"),
        "entry_date": pos["entry_date"],
        "exit_date": exit_date,
        "entry_price": round(float(pos["entry_price"]), 4),
        "exit_price": round(float(exit_price), 4),
        "shares": int(pos["shares"]),
        "pnl_usd": round(float(pnl), 2),
        "pnl_pct": round(float(pnl_pct), 2),
        "days_held": int(pos.get("days_held", 0)),
        "exit_reason": reason,
    }
    df_new = pd.DataFrame([rec])
    if os.path.exists(trades_file):
        try:
            old_df = pd.read_csv(trades_file)
            dup = (
                (old_df["ticker"] == ticker)
                & (old_df["exit_date"] == exit_date)
                & (old_df["exit_reason"] == reason)
            )
            if not dup.any():
                df_new.to_csv(trades_file, mode="a", header=False, index=False)
        except Exception:
            df_new.to_csv(trades_file, mode="a", header=False, index=False)
    else:
        df_new.to_csv(trades_file, index=False)


def record_daily_equity_snapshot(state, date_str, portfolio_id=None):
    pid = portfolio_id or state.get("portfolio_id", "A")
    cfg = get_config(pid)
    equity_file = cfg["equity_file"]

    open_cnt = len(state["open_positions"])
    invested = sum(p["shares"] * p["current_price"] for p in state["open_positions"].values())
    leverage = invested / state["equity"] if state["equity"] > 0 else 0.0

    rec = {
        "date": date_str,
        "equity": round(state["equity"], 2),
        "cash_balance": round(state["cash"], 2),
        "margin_debt": round(state["margin_borrowed"], 2),
        "invested_exposure": round(invested, 2),
        "leverage_utilizada": f"{leverage:.2f}x",
        "realized_pnl": round(state["realized_pnl"], 2),
        "unrealized_pnl": round(state["unrealized_pnl"], 2),
        "total_return_pct": round(((state["equity"] / state["initial_capital"]) - 1.0) * 100.0, 2),
        "max_drawdown_pct": round(state["max_drawdown_pct"], 2),
        "open_trades_count": open_cnt,
    }
    df_new = pd.DataFrame([rec])
    if os.path.exists(equity_file):
        try:
            old_df = pd.read_csv(equity_file)
            if list(old_df.columns) == list(df_new.columns):
                old_df = old_df[old_df["date"] != date_str]
                merged = pd.concat([old_df, df_new], ignore_index=True)
                merged.to_csv(equity_file, index=False)
            else:
                df_new.to_csv(equity_file, index=False)
        except Exception:
            df_new.to_csv(equity_file, index=False)
    else:
        df_new.to_csv(equity_file, index=False)


def get_ab_comparison_banner(state_a, state_b):
    """Genera una tabla comparativa directa Cara a Cara (Cartera A vs Cartera B)."""
    inv_a = sum(p["shares"] * p["current_price"] for p in state_a["open_positions"].values())
    inv_b = sum(p["shares"] * p["current_price"] for p in state_b["open_positions"].values())
    lev_a = inv_a / state_a["equity"] if state_a["equity"] > 0 else 0.0
    lev_b = inv_b / state_b["equity"] if state_b["equity"] > 0 else 0.0
    ret_a = ((state_a["equity"] / state_a["initial_capital"]) - 1.0) * 100.0
    ret_b = ((state_b["equity"] / state_b["initial_capital"]) - 1.0) * 100.0
    diff_eq = state_b["equity"] - state_a["equity"]
    diff_ret = ret_b - ret_a
    leader = "CARTERA B (ÉLITE 10%)" if state_b["equity"] >= state_a["equity"] else "CARTERA A (ESTÁNDAR 1.5%)"

    lines = []
    lines.append("=" * 108)
    lines.append("        DUELO DE CARTERAS EN VIVO (DESDE 2026-11-03): DIVERSIFICADA (A) vs FRANCOTIRADOR ÉLITE (B)")
    lines.append("=" * 108)
    lines.append(f" {'MÉTRICA DE RENDIMIENTO':<34} | {'CARTERA A (Estándar 1.5% Riesgo)':<32} | {'CARTERA B (Élite 10% Riesgo / Top 10)':<33}")
    lines.append("-" * 108)
    lines.append(f" {'Capital Inicial':<34} | ${state_a['initial_capital']:>30,.2f} | ${state_b['initial_capital']:>31,.2f}")
    lines.append(f" {'Equidad Neta Actual':<34} | ${state_a['equity']:>30,.2f} | ${state_b['equity']:>31,.2f}")
    lines.append(f" {'Rendimiento Acumulado (%)':<34} | {ret_a:>+30.2f}% | {ret_b:>+31.2f}%")
    lines.append(f" {'PnL Realizado (Cerrado)':<34} | ${state_a['realized_pnl']:>+30,.2f} | ${state_b['realized_pnl']:>+31,.2f}")
    lines.append(f" {'PnL Flotante (Abierto)':<34} | ${state_a['unrealized_pnl']:>+30,.2f} | ${state_b['unrealized_pnl']:>+31,.2f}")
    lines.append(f" {'Capital Invertido / Apalancamiento':<34} | ${inv_a:>18,.2f} ({lev_a:.2f}x / 2x) | ${inv_b:>19,.2f} ({lev_b:.2f}x / 2x)")
    lines.append(f" {'Posiciones Abiertas Hoy':<34} | {len(state_a['open_positions']):>24} acciones | {len(state_b['open_positions']):>25} acciones")
    lines.append(f" {'Trades Cerrados (Ganados / Perd.)':<34} | {state_a['closed_trades_count']:>14} ({state_a['winning_trades_count']}G / {state_a['losing_trades_count']}P) | {state_b['closed_trades_count']:>15} ({state_b['winning_trades_count']}G / {state_b['losing_trades_count']}P)")
    lines.append(f" {'Máximo Drawdown Registrado':<34} | {state_a['max_drawdown_pct']:>30.2f}% | {state_b['max_drawdown_pct']:>31.2f}%")
    lines.append("-" * 108)
    lines.append(f" >> LÍDER ACTUAL DEL EXPERIMENTO: {leader} (Ventaja B vs A: ${diff_eq:+,.2f} USD / {diff_ret:+.2f}%)")
    lines.append("=" * 108)
    return "\n".join(lines)


def get_portfolio_summary_text(state, portfolio_id=None):
    pid = portfolio_id or state.get("portfolio_id", "A")
    cfg = get_config(pid)
    lines = []
    lines.append("=" * 108)
    lines.append(f"  {cfg['title']}")
    lines.append("=" * 108)

    total_ret_pct = ((state["equity"] / state["initial_capital"]) - 1.0) * 100.0
    invested = sum(p["shares"] * p["current_price"] for p in state["open_positions"].values())
    lev = invested / state["equity"] if state["equity"] > 0 else 0.0

    cash_display = f"${state['cash']:,.2f}" if state["cash"] >= 0 else f"-${abs(state['cash']):,.2f} (Deuda de Margen)"

    lines.append(f" Capital Inicial: ${state['initial_capital']:,.2f}  |  Equidad Neta: ${state['equity']:,.2f}  |  Rendimiento: {total_ret_pct:+.2f}%")
    lines.append(f" Balance de Efectivo: {cash_display}  |  Capital Invertido: ${invested:,.2f}  |  Apalancamiento: {lev:.2f}x / {MAX_LEVERAGE}x")
    lines.append(f" PnL Realizado: ${state['realized_pnl']:+,.2f}  |  PnL Flotante: ${state['unrealized_pnl']:+,.2f}  |  Máximo Drawdown: {state['max_drawdown_pct']:.2f}%")
    lines.append(f" Operaciones Cerradas: {state['closed_trades_count']}  (Ganadas: {state['winning_trades_count']} | Perdidas: {state['losing_trades_count']})")
    lines.append("-" * 108)

    if state["open_positions"]:
        lines.append(f"{'TICKER':<7} {'EMPRESA':<22} {'ACCIONES':<9} {'VALOR ($)':<11} {'ENTRADA':<9} {'ACTUAL':<9} {'STOP LOSS':<10} {'TP1':<9} {'TP2':<9} {'PNL FLOTANTE'}")
        lines.append("-" * 108)
        for t, p in state["open_positions"].items():
            curr_val = p["shares"] * p["current_price"]
            pnl_str = f"${p['unrealized_pnl']:>+7.2f} ({p['unrealized_pnl_pct']:>+5.1f}%)"
            lines.append(f"{t:<7} {p['name'][:22]:<22} {p['shares']:<9} ${curr_val:<10,.2f} ${p['entry_price']:<8.2f} ${p['current_price']:<8.2f} ${p['stop_loss']:<9.2f} ${p['tp1']:<8.2f} ${p['tp2']:<8.2f} {pnl_str}")
    else:
        lines.append("  Actualmente no hay posiciones abiertas en esta cartera.")
    lines.append("=" * 108)
    return "\n".join(lines)
