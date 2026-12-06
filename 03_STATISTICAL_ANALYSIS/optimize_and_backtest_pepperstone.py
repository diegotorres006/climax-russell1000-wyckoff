#!/usr/bin/env python3
"""
OPTIMIZACIÓN Y BACKTEST CUANTITATIVO DE 22 AÑOS (2004-2026) EXCLUSIVO PARA PEPPERSTONE
Universo: 531 acciones reales de Pepperstone (*.US) con 7,685 eventos causales de Fase 2.
"""
import os
import sys
import itertools
import numpy as np
import pandas as pd
from scipy import stats

BASE = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000"
FILE_PEP = os.path.join(BASE, "02_FEATURE_ENGINEERING", "events_B_v3_pepperstone.csv")


def eval_mask(df, m):
    sub = df[m]
    n = len(sub)
    if n < 15:
        return {"n": n, "wr": 0.0, "stop": 100.0, "er": -1.0, "pf": 0.0, "t": -9.0, "p": 1.0, "ret": 0.0}
    r = sub["sim_R"].values
    wr = (r > 0).mean() * 100.0
    stop = (r <= -0.99).mean() * 100.0
    er = r.mean()
    sd = r.std(ddof=1)
    t_stat = er / (sd / np.sqrt(n)) if sd > 0 else 0.0
    p_val = 1.0 - stats.t.cdf(t_stat, df=n - 1)
    gw = r[r > 0].sum()
    gl = -r[r < 0].sum()
    pf = gw / gl if gl > 0 else 9.99
    ret = sub["sim_ret"].mean()
    return {"n": n, "wr": wr, "stop": stop, "er": er, "pf": pf, "t": t_stat, "p": p_val, "ret": ret}


def build_mask(df, p):
    return (
        (df["drop52w_atr"] <= p["drop52w_atr"]) &
        (df["c_drop20_atr"] <= p["c_drop20_atr"]) &
        (df["rally_atr"] >= p["rally_atr"]) &
        (df["dry_ratio"] >= p["dry_min"]) &
        (df["dry_ratio"] <= p["dry_max"]) &
        (df["dist_floor_atr"] >= p["dist_min_atr"]) &
        (df["dist_floor_atr"] <= p["dist_max_atr"]) &
        (df["undercut_atr"] >= p["undercut_atr"]) &
        (df["rsi_div"] >= p["rsi_div"]) &
        (df["day_ret_atr"] >= -1.2)
    )


def simulate_portfolio(df_sub, risk_pct=10.0, max_pos_bp=25.0, max_open=10, initial_cap=10000.0):
    df_sorted = df_sub.sort_values("date_dt").reset_index(drop=True)
    eq = float(initial_cap)
    hwm = eq
    max_dd = 0.0
    active = []
    trades_taken = 0
    wins = 0

    for _, row in df_sorted.iterrows():
        dt = row["date_dt"]
        still = []
        for end_dt, p_frac, pnl in active:
            if end_dt <= dt:
                eq += pnl
                if eq > hwm:
                    hwm = eq
                dd = (eq - hwm) / hwm * 100.0
                if dd < max_dd:
                    max_dd = dd
            else:
                still.append((end_dt, p_frac, pnl))
        active = still

        if eq <= 500 or len(active) >= max_open:
            continue
        used_bp = sum(x[1] for x in active)
        if used_bp >= 0.96:
            continue

        bp_total = eq * 2.0
        risk_dol = eq * (risk_pct / 100.0)
        rk_pct = max(float(row["risk_pct"]), 1.0) / 100.0
        pos_dol = risk_dol / rk_pct
        max_pos = bp_total * (max_pos_bp / 100.0)
        avail = bp_total * (1.0 - used_bp)
        pos_dol = min(pos_dol, max_pos, avail)

        if pos_dol < eq * 0.04:
            continue

        pnl = pos_dol * rk_pct * float(row["sim_R"]) - (pos_dol * 0.001)
        hold_d = max(1, int(row["trade_days"]))
        end_dt = dt + pd.Timedelta(days=int(hold_d * 1.45))
        active.append((end_dt, pos_dol / bp_total, pnl))
        trades_taken += 1
        if pnl > 0:
            wins += 1

    for end_dt, p_frac, pnl in active:
        eq += pnl
        if eq > hwm:
            hwm = eq
        dd = (eq - hwm) / hwm * 100.0
        if dd < max_dd:
            max_dd = dd

    years = 22.0
    cagr = ((eq / initial_cap) ** (1.0 / years) - 1.0) * 100.0 if eq > 0 else -100.0
    wr = (wins / trades_taken * 100.0) if trades_taken > 0 else 0.0
    return {
        "trades": trades_taken,
        "win_rate": wr,
        "final_equity": eq,
        "net_profit": eq - initial_cap,
        "cagr": cagr,
        "max_dd": max_dd,
        "calmar": cagr / abs(max_dd) if max_dd < 0 else 0.0
    }


def main():
    df = pd.read_csv(FILE_PEP)
    df = df[df["outcome"] != "LIVE"].copy()
    df = df[df["sim_R"].notna() & (df["risk_pct"] > 0.4)].copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    df["year"] = df["date_dt"].dt.year
    df = df.sort_values("date_dt").reset_index(drop=True)

    df_train = df[(df["year"] >= 2004) & (df["year"] <= 2015)].copy()
    df_oos1 = df[(df["year"] >= 2016) & (df["year"] <= 2020)].copy()
    df_oos2 = df[(df["year"] >= 2021) & (df["year"] <= 2026)].copy()
    df_oos_all = df[df["year"] >= 2016].copy()

    print("=" * 110)
    print(f"UNIVERSO PEPPERSTONE (531 ACCIONES): Total={len(df)} eventos | Train (2004-2015)={len(df_train)} | OOS={len(df_oos_all)}")
    print("=" * 110)

    # 1. OPTIMIZACIÓN EN MESETA SOBRE PEPPERSTONE (2004-2015)
    grid = {
        "drop52w_atr": [-5.0, -6.0, -7.0],
        "c_drop20_atr": [-3.5, -4.0, -4.5],
        "rally_atr": [1.8, 2.2, 2.5],
        "dry_min": [0.12, 0.15],
        "dry_max": [0.38, 0.42],
        "dist_min_atr": [-0.2, 0.0],
        "dist_max_atr": [1.2, 1.5],
        "undercut_atr": [-2.0, -1.6],
        "rsi_div": [2.0, 3.0],
    }

    keys = list(grid.keys())
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*[grid[k] for k in keys])]
    train_results = []

    for p in combos:
        m_tr = build_mask(df_train, p)
        res = eval_mask(df_train, m_tr)
        if res["n"] >= 60 and res["t"] >= 1.7:
            row = dict(p)
            row.update(res)
            train_results.append(row)

    df_grid = pd.DataFrame(train_results)
    if len(df_grid) == 0:
        for p in combos:
            res = eval_mask(df_train, build_mask(df_train, p))
            if res["n"] >= 40:
                row = dict(p)
                row.update(res)
                train_results.append(row)
        df_grid = pd.DataFrame(train_results)

    # Plateau scoring
    scores = []
    for i, r in df_grid.iterrows():
        diffs = sum((df_grid[k] != r[k]).astype(int) for k in keys)
        neighbors = df_grid[diffs <= 2]
        score = 0.5 * neighbors["er"].mean() + 0.3 * neighbors["er"].min() + 0.05 * neighbors["t"].mean()
        scores.append(score)

    df_grid["plateau_score"] = scores
    df_grid = df_grid.sort_values("plateau_score", ascending=False).reset_index(drop=True)
    best_p = {k: df_grid.loc[0, k] for k in keys}

    print("\n>> PARÁMETROS ÓPTIMOS DE MESETA PARA PEPPERSTONE (Descubiertos en 2004-2015):")
    for k, v in best_p.items():
        print(f"   - {k:<16}: {v}")

    # 2. VALIDACIÓN CIEGA WALK-FORWARD OUT-OF-SAMPLE (2016-2026) EN PEPPERSTONE
    print("\n" + "=" * 110)
    print("VALIDACIÓN WALK-FORWARD OUT-OF-SAMPLE (PEPPERSTONE 2016-2026)")
    print("=" * 110)
    wf_rows = []
    for p_name, d_sub in [
        ("Base Pepperstone Sin Filtro (2004-2026)", df),
        ("In-Sample Entrenamiento (2004-2015)", df_train),
        ("Out-of-Sample 1 Ciego (2016-2020)", df_oos1),
        ("Out-of-Sample 2 Ciego (2021-2026)", df_oos2),
        ("TOTAL FUERA DE MUESTRA (2016-2026)", df_oos_all),
        ("HISTORIAL COMPLETO 22 AÑOS (2004-2026)", df),
    ]:
        m = d_sub["sim_R"].notna() if "Sin Filtro" in p_name else build_mask(d_sub, best_p)
        st = eval_mask(d_sub, m)
        wf_rows.append({
            "Periodo": p_name,
            "Trades": st["n"],
            "WinRate%": f"{st['wr']:.1f}%",
            "StopLoss%": f"{st['stop']:.1f}%",
            "Esperanza E[R]": f"{st['er']:+.3f} R",
            "Profit Factor": f"{st['pf']:.2f}",
            "Retorno Medio": f"{st['ret']:+.2f}%",
            "t-stat": f"{st['t']:.2f}",
            "Certeza": f"{(1.0 - st['p']) * 100:.2f}%",
        })
    print(pd.DataFrame(wf_rows).to_string(index=False))

    # 3. BACKTEST COMPLETO DE CARTERA ($10,000 INICIALES) EN PEPPERSTONE
    print("\n" + "=" * 110)
    print("SIMULACIÓN DE CARTERA 22 AÑOS ($10,000 USD, APALANCAMIENTO MÁX 2.0X) EN PEPPERSTONE")
    print("=" * 110)
    df_opt_trades = df[build_mask(df, best_p)].copy()

    port_rows = []
    for r_label, r_val, pos_lim in [
        ("Conservador (1.5% Riesgo/Trade)", 1.5, 12.5),
        ("Moderado (3.5% Riesgo/Trade)", 3.5, 20.0),
        ("Agresivo (5.0% Riesgo/Trade)", 5.0, 25.0),
        ("Francotirador (10.0% Riesgo, Top 10)", 10.0, 25.0),
    ]:
        sim = simulate_portfolio(df_opt_trades, risk_pct=r_val, max_pos_bp=pos_lim, max_open=10)
        port_rows.append({
            "Perfil de Riesgo": r_label,
            "Trades Ejecutados": sim["trades"],
            "Win Rate Real": f"{sim['win_rate']:.1f}%",
            "Capital Final": f"${sim['final_equity']:,.2f}",
            "Ganancia Neta": f"${sim['net_profit']:+,.2f}",
            "CAGR Anual": f"{sim['cagr']:.2f}%",
            "Max Drawdown": f"{sim['max_dd']:.2f}%",
            "Calmar": f"{sim['calmar']:.2f}"
        })
    print(pd.DataFrame(port_rows).to_string(index=False))

    # 4. SIMULACIÓN MONTE CARLO (10,000 AÑOS OUT-OF-SAMPLE)
    print("\n" + "=" * 110)
    print("MONTE CARLO (10,000 TRAYECTORIAS DE 1 AÑO SOBRE TRADES CIEGOS 2016-2026)")
    print("=" * 110)
    df_oos_trades = df_oos_all[build_mask(df_oos_all, best_p)].copy()
    r_oos = df_oos_trades["sim_R"].values
    risk_pct_oos = df_oos_trades["risk_pct"].values
    trades_per_yr = max(10, int(round(len(df_oos_trades) / 10.8)))

    rng = np.random.default_rng(42)
    n_sims = 10000
    idx_mat = rng.integers(0, len(r_oos), size=(n_sims, trades_per_yr))

    mc_rows = []
    for r_lbl, r_val, p_lim in [
        ("Conservador 1.5%", 0.015, 0.125),
        ("Moderado 3.5%", 0.035, 0.20),
        ("Agresivo 5.0%", 0.050, 0.25),
        ("Francotirador 10%", 0.100, 0.25),
    ]:
        ret_1y = np.zeros(n_sims)
        dd_1y = np.zeros(n_sims)
        for s in range(n_sims):
            eq = 10000.0
            hwm = 10000.0
            mdd = 0.0
            for j in idx_mat[s]:
                rk = max(risk_pct_oos[j], 1.2) / 100.0
                desired = (eq * r_val) / rk
                max_p = (eq * 2.0) * p_lim
                actual_p = min(desired, max_p)
                pnl = actual_p * rk * r_oos[j] - (actual_p * 0.001)
                eq = max(100.0, eq + pnl)
                if eq > hwm:
                    hwm = eq
                dd = (eq - hwm) / hwm * 100.0
                if dd < mdd:
                    mdd = dd
            ret_1y[s] = (eq / 10000.0 - 1.0) * 100.0
            dd_1y[s] = mdd

        mc_rows.append({
            "Estrategia en Pepperstone": r_lbl,
            "Prob. Año Positivo": f"{(ret_1y > 0).mean()*100:.1f}%",
            "Retorno Mediano 1Y": f"{np.median(ret_1y):+.1f}%",
            "Peor 5% (P5)": f"{np.percentile(ret_1y, 5):+.1f}%",
            "Mejor 95% (P95)": f"{np.percentile(ret_1y, 95):+.1f}%",
            "Drawdown Mediano": f"{np.median(dd_1y):.1f}%",
            "DD Peor 5%": f"{np.percentile(dd_1y, 5):.1f}%",
            "Riesgo DD > 25%": f"{(dd_1y < -25.0).mean()*100:.1f}%"
        })
    print(pd.DataFrame(mc_rows).to_string(index=False))


if __name__ == "__main__":
    main()
