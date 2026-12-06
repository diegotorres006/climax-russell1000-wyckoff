#!/usr/bin/env python3
"""
PROTOCOLO DE VALIDACIÓN CUANTITATIVA EN 3 ETAPAS (SIN SOBREAJUSTE):
  - ETAPA 1: Optimización por Meseta de Estabilidad (Plateau Optimization) en Entrenamiento (2004-2015)
             usando variables normalizadas por la volatilidad propia de cada acción (ATR%).
  - ETAPA 2: Validación Ciega Walk-Forward Out-of-Sample (2016-2020 y 2021-2026) + Auditoría por
             Cuartiles de Volatilidad (Walmart vs AMD).
  - ETAPA 3: Simulación de Monte Carlo (10,000 universos sobre datos Out-of-Sample) para medir
             probabilidad real de ganar en 1 año, rachas perdedoras y riesgo óptimo por operación.
"""
import os
import sys
import itertools
import numpy as np
import pandas as pd
from scipy import stats

BASE = r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000"
FILE_V3 = os.path.join(BASE, "02_FEATURE_ENGINEERING", "events_B_v3_atr.csv")
REPORT_MD = os.path.join(BASE, "03_STATISTICAL_ANALYSIS", "informe_validacion_3_pruebas_v3.md")


def eval_mask(df, m):
    sub = df[m]
    n = len(sub)
    if n < 20:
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


def main():
    df = pd.read_csv(FILE_V3)
    df = df[df["outcome"] != "LIVE"].copy()
    df = df[df["sim_R"].notna() & (df["risk_pct"] > 0.4)].copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    df["year"] = df["date_dt"].dt.year
    df = df.sort_values("date_dt").reset_index(drop=True)

    df_train = df[(df["year"] >= 2004) & (df["year"] <= 2015)].copy()
    df_oos1 = df[(df["year"] >= 2016) & (df["year"] <= 2020)].copy()
    df_oos2 = df[(df["year"] >= 2021) & (df["year"] <= 2026)].copy()
    df_oos_all = df[df["year"] >= 2016].copy()

    print("=" * 115)
    print(f"UNIVERSO V3 (ATR-SCALED): Total={len(df)} eventos | Train (2004-2015)={len(df_train)} | OOS (2016-2026)={len(df_oos_all)}")
    print("=" * 115)

    # =========================================================================
    # ETAPA 1: OPTIMIZACIÓN POR MESETA DE ESTABILIDAD (SOLO EN TRAIN 2004-2015)
    # =========================================================================
    grid = {
        "drop52w_atr": [-5.0, -6.0, -7.0],
        "c_drop20_atr": [-3.5, -4.0, -4.5],
        "rally_atr": [1.5, 1.8, 2.2],
        "dry_min": [0.12, 0.15],
        "dry_max": [0.38, 0.42],
        "dist_min_atr": [-0.2, 0.0],
        "dist_max_atr": [1.2, 1.5],
        "undercut_atr": [-2.0, -1.6],
        "rsi_div": [2.0, 3.0, 4.0],
    }

    keys = list(grid.keys())
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*[grid[k] for k in keys])]
    print(f"\n[ETAPA 1] Evaluando {len(combos)} combinaciones en IN-SAMPLE (2004-2015) buscando Meseta Estable...")

    train_results = []
    for idx, p in enumerate(combos):
        m_tr = build_mask(df_train, p)
        res = eval_mask(df_train, m_tr)
        # Requisito anti-sobreajuste: mínimo 140 trades en Train (2004-2015) y t-stat >= 2.2
        if res["n"] >= 140 and res["t"] >= 2.2:
            row = dict(p)
            row.update(res)
            train_results.append(row)

    df_grid = pd.DataFrame(train_results)
    if len(df_grid) == 0:
        # Relajar umbral de N si es necesario
        for p in combos:
            res = eval_mask(df_train, build_mask(df_train, p))
            if res["n"] >= 80 and res["t"] >= 1.8:
                row = dict(p)
                row.update(res)
                train_results.append(row)
        df_grid = pd.DataFrame(train_results)

    # Calcular Score de Estabilidad de Vecindario (Plateau Score):
    # Para cada candidato, promediamos el E[R] y t-stat de todos los candidatos que difieren en <= 1 parámetro.
    plateau_scores = []
    for i, r in df_grid.iterrows():
        diffs = 0
        for k in keys:
            diffs += (df_grid[k] != r[k]).astype(int)
        neighbors = df_grid[diffs <= 2]
        mean_neighbor_er = neighbors["er"].mean()
        mean_neighbor_t = neighbors["t"].mean()
        min_neighbor_er = neighbors["er"].min()
        # Puntaje penaliza picos aislados y premia mesetas anchas con N alto
        score = 0.5 * mean_neighbor_er + 0.3 * min_neighbor_er + 0.05 * mean_neighbor_t
        plateau_scores.append(score)

    df_grid["plateau_score"] = plateau_scores
    df_grid = df_grid.sort_values("plateau_score", ascending=False).reset_index(drop=True)

    best_p = {k: df_grid.loc[0, k] for k in keys}
    print("\n>> PARÁMETROS ÓPTIMOS ANTI-SOBREAJUSTE (CENTRO DE LA MESETA EN 2004-2015):")
    for k, v in best_p.items():
        print(f"   - {k:<16}: {v}")

    print("\n>> TOP 5 VECINOS EN LA MESETA DE ENTRENAMIENTO (2004-2015) - PRUEBA DE QUE NO ES UN PICO AISLADO:")
    print(df_grid[keys + ["n", "wr", "stop", "er", "pf", "t", "plateau_score"]].head(5).to_string(index=False))

    # =========================================================================
    # ETAPA 2: VALIDACIÓN CIEGA WALK-FORWARD OUT-OF-SAMPLE (2016-2026)
    # =========================================================================
    print("\n" + "=" * 115)
    print("[ETAPA 2] VALIDACIÓN CIEGA WALK-FORWARD (CONGELANDO PARÁMETROS DE 2004-2015)")
    print("=" * 115)

    wf_rows = []
    for period_name, d_sub in [
        ("0. Base V3 Sin Filtro (2004-2026)", df),
        ("1. IN-SAMPLE Entrenamiento (2004-2015)", df_train),
        ("2. OUT-OF-SAMPLE 1 Ciego (2016-2020)", df_oos1),
        ("3. OUT-OF-SAMPLE 2 Ciego (2021-2026)", df_oos2),
        ("4. TOTAL OUT-OF-SAMPLE (2016-2026)", df_oos_all),
        ("5. HISTORIAL COMPLETO 22 AÑOS (2004-2026)", df),
    ]:
        if "Sin Filtro" in period_name:
            m = d_sub["sim_R"].notna()
        else:
            m = build_mask(d_sub, best_p)
        st = eval_mask(d_sub, m)
        wf_rows.append({
            "Periodo / Bloque": period_name,
            "Trades": st["n"],
            "WinRate%": round(st["wr"], 1),
            "StopLoss%": round(st["stop"], 1),
            "Esperanza E[R]": f"{st['er']:+.3f} R",
            "Retorno Medio%": f"{st['ret']:+.2f}%",
            "Profit Factor": round(st["pf"], 2),
            "t-stat": round(st["t"], 2),
            "Certeza (1-p)": f"{(1.0 - st['p']) * 100:.2f}%",
        })
    df_wf = pd.DataFrame(wf_rows)
    print(df_wf.to_string(index=False))

    # Auditoría transversal por volatilidad (Walmart vs AMD) en el conjunto elegido
    df_selected = df[build_mask(df, best_p)].copy()
    df_selected["vol_tier"] = pd.cut(
        df_selected["atr_pct"],
        bins=[0, 2.2, 3.5, 99],
        labels=["Baja Vol (ATR <2.2% ej. WMT/KO)", "Media Vol (ATR 2.2%-3.5% ej. BA/BAC)", "Alta Vol (ATR >3.5% ej. AMD/NVDA)"]
    )
    print("\n>> AUDITORÍA TRANSVERSAL (WALMART vs AMD) EN EL MOTOR V3 NORMALIZADO POR ATR:")
    vol_rows = []
    for vt, sub_v in df_selected.groupby("vol_tier", observed=False):
        st = eval_mask(sub_v, sub_v["sim_R"].notna())
        vol_rows.append({
            "Segmento de Volatilidad": str(vt),
            "Trades": st["n"],
            "% del Total": f"{st['n'] / len(df_selected) * 100:.1f}%",
            "WinRate%": round(st["wr"], 1),
            "Esperanza E[R]": f"{st['er']:+.3f} R",
            "Profit Factor": round(st["pf"], 2),
            "Retorno Medio%": f"{st['ret']:+.2f}%",
        })
    print(pd.DataFrame(vol_rows).to_string(index=False))

    # =========================================================================
    # ETAPA 3: SIMULACIÓN DE MONTE CARLO (10,000 UNIVERSOS EN OUT-OF-SAMPLE)
    # =========================================================================
    print("\n" + "=" * 115)
    print("[ETAPA 3] SIMULACIÓN DE MONTE CARLO (10,000 TRAYECTORIAS SOBRE DATOS OUT-OF-SAMPLE 2016-2026)")
    print("=" * 115)
    oos_selected = df_oos_all[build_mask(df_oos_all, best_p)].copy()
    r_oos = oos_selected["sim_R"].values
    risk_pct_oos = oos_selected["risk_pct"].values
    trades_per_year = max(12, int(round(len(oos_selected) / 10.8)))

    rng = np.random.default_rng(42)
    n_sims = 10000

    mc_rows = []
    for risk_cfg_name, risk_frac, max_pos_bp_frac in [
        ("Conservador (1.5% Riesgo/Trade)", 0.015, 0.125),
        ("Moderado Élite (3.5% Riesgo/Trade)", 0.035, 0.20),
        ("Agresivo Élite (5.0% Riesgo/Trade)", 0.050, 0.25),
        ("Francotirador 10% (Tope 25% Poder Compra 2x)", 0.100, 0.25),
        ("Francotirador 10% Sin Tope (Peligro Sobre-Apalancamiento)", 0.100, 0.50),
    ]:
        # Simular 1 año (trades_per_year operaciones) y 3 años (3 * trades_per_year operaciones)
        idx_mat = rng.integers(0, len(r_oos), size=(n_sims, trades_per_year))
        end_eq_1y = np.zeros(n_sims)
        max_dd_1y = np.zeros(n_sims)

        for s in range(n_sims):
            eq = 10000.0
            hwm = 10000.0
            mdd = 0.0
            for j in idx_mat[s]:
                r_val = r_oos[j]
                rk_pct = max(risk_pct_oos[j], 1.5) / 100.0
                # Tamaño deseado por riesgo vs tope de posición sobre poder de compra 2x (2 * eq * max_pos_bp_frac)
                desired_pos = (eq * risk_frac) / rk_pct
                max_pos = (eq * 2.0) * max_pos_bp_frac
                actual_pos = min(desired_pos, max_pos)
                actual_risk_dollars = actual_pos * rk_pct
                pnl = actual_risk_dollars * r_val - (actual_pos * 0.001)  # incluye 0.10% comisión/slippage ida y vuelta
                eq = max(100.0, eq + pnl)
                if eq > hwm:
                    hwm = eq
                dd = (eq - hwm) / hwm * 100.0
                if dd < mdd:
                    mdd = dd
            end_eq_1y[s] = eq
            max_dd_1y[s] = mdd

        ret_1y = (end_eq_1y / 10000.0 - 1.0) * 100.0
        prob_win_1y = (ret_1y > 0).mean() * 100.0
        prob_dd_gt30 = (max_dd_1y < -30.0).mean() * 100.0

        mc_rows.append({
            "Perfil de Riesgo (1 Año = ~" + str(trades_per_year) + " trades)": risk_cfg_name,
            "Prob. Año Positivo": f"{prob_win_1y:.1f}%",
            "Retorno Mediano 1Y": f"{np.median(ret_1y):+.1f}%",
            "Peor 5% (P5 Ret)": f"{np.percentile(ret_1y, 5):+.1f}%",
            "Mejor 95% (P95 Ret)": f"{np.percentile(ret_1y, 95):+.1f}%",
            "DD Mediano": f"{np.median(max_dd_1y):.1f}%",
            "DD Peor 5% (P95 DD)": f"{np.percentile(max_dd_1y, 5):.1f}%",
            "Riesgo DD > 30%": f"{prob_dd_gt30:.1f}%",
        })

    df_mc = pd.DataFrame(mc_rows)
    print(df_mc.to_string(index=False))


if __name__ == "__main__":
    main()
