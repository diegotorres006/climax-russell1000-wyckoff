#!/usr/bin/env python3
"""
cTrader Studio | Wyckoff Institutional Backtester & Optimizer
Aplicación GUI de escritorio con estética cTrader para probar, optimizar y analizar
estrategias de Clímax y Wyckoff Re-Test sobre el Russell 1000.
"""

import os
import sys
import datetime
import threading
import numpy as np
import pandas as pd

# Tkinter & CustomTkinter
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import customtkinter as ctk

# Matplotlib
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.dates as mdates

# Configuración visual CustomTkinter
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

# Paleta de colores cTrader
CLR_BG = "#0c1017"
CLR_SURFACE = "#131822"
CLR_CARD = "#182030"
CLR_BORDER = "#222d42"
CLR_TEXT = "#e2e8f0"
CLR_TEXT_MUTED = "#8e9eb5"
CLR_CYAN = "#00c8b3"
CLR_BLUE = "#38bdf8"
CLR_GREEN = "#10b981"
CLR_RED = "#ef4444"
CLR_GOLD = "#f59e0b"
CLR_PURPLE = "#a855f7"


def get_data_path(filename):
    """Busca los archivos de datos tanto en PyInstaller _MEIPASS como en disco local."""
    if hasattr(sys, "_MEIPASS"):
        bundled = os.path.join(sys._MEIPASS, filename)
        if os.path.exists(bundled):
            return bundled

    curr_dir = os.path.dirname(os.path.abspath(__file__))
    local_p = os.path.join(curr_dir, filename)
    if os.path.exists(local_p):
        return local_p

    base_p = os.path.join(r"C:\cTraderLogs\PROYECTO_CLIMAX_RUSSELL1000\02_FEATURE_ENGINEERING", filename)
    if os.path.exists(base_p):
        return base_p

    return filename


class WyckoffBacktestEngine:
    """Motor de cálculo ultrarrápido para simulación de cartera y optimización."""

    def __init__(self):
        self.v3_file = get_data_path("events_B_v3_atr.csv")
        self.df_v3 = None
        self.load_data()

    def load_data(self):
        if os.path.exists(self.v3_file):
            self.df_v3 = pd.read_csv(self.v3_file)
            self.df_v3 = self.df_v3[self.df_v3["outcome"] != "LIVE"].copy()
            self.df_v3 = self.df_v3[self.df_v3["sim_R"].notna() & (self.df_v3["risk_pct"] > 0.4)].copy()
            self.df_v3["date_dt"] = pd.to_datetime(self.df_v3["date"])
            self.df_v3["year"] = self.df_v3["date_dt"].dt.year
            self.df_v3 = self.df_v3.sort_values("date_dt").reset_index(drop=True)

    def run_backtest(self, params, capital=10000.0, leverage=2.0, risk_pct=10.0,
                     max_pos_pct_bp=25.0, max_open_pos=10, start_yr=2004, end_yr=2026):
        if self.df_v3 is None or len(self.df_v3) == 0:
            return None

        df = self.df_v3[(self.df_v3["year"] >= start_yr) & (self.df_v3["year"] <= end_yr)].copy()

        # Filtro de señales
        mask = (
            (df["drop52w_atr"] <= params["drop52w_atr"]) &
            (df["c_drop20_atr"] <= params["c_drop20_atr"]) &
            (df["rally_atr"] >= params["rally_atr"]) &
            (df["dry_ratio"] >= params["dry_min"]) &
            (df["dry_ratio"] <= params["dry_max"]) &
            (df["dist_floor_atr"] >= params["dist_min_atr"]) &
            (df["dist_floor_atr"] <= params["dist_max_atr"]) &
            (df["undercut_atr"] >= params["undercut_atr"]) &
            (df["rsi_div"] >= params["rsi_div"]) &
            (df["day_ret_atr"] >= params.get("day_ret_atr", -1.2))
        )
        selected = df[mask].copy().reset_index(drop=True)

        if len(selected) == 0:
            return {"empty": True, "trades_count": 0}

        # Simulación de Cartera
        eq = float(capital)
        hwm = eq
        max_dd_pct = 0.0
        max_dd_usd = 0.0

        equity_curve = []
        drawdown_curve = []
        trades_log = []

        active_positions = []  # (end_dt, pos_fraction_of_bp, pnl_dollars, trade_dict)

        for _, row in selected.iterrows():
            curr_dt = row["date_dt"]

            # Cerrar posiciones expiradas
            still_open = []
            for end_dt, pos_frac, pnl_val, t_dict in active_positions:
                if end_dt <= curr_dt:
                    eq += pnl_val
                    if eq > hwm:
                        hwm = eq
                    dd = (eq - hwm) / hwm * 100.0
                    dd_usd = hwm - eq
                    if dd < max_dd_pct:
                        max_dd_pct = dd
                    if dd_usd > max_dd_usd:
                        max_dd_usd = dd_usd
                    t_dict["exit_equity"] = eq
                    trades_log.append(t_dict)
                else:
                    still_open.append((end_dt, pos_frac, pnl_val, t_dict))
            active_positions = still_open

            # Límite de ruina
            if eq <= 200:
                break

            # Límite de posiciones abiertas
            if len(active_positions) >= max_open_pos:
                equity_curve.append((curr_dt, eq))
                drawdown_curve.append((curr_dt, (eq - hwm) / hwm * 100.0))
                continue

            used_bp_frac = sum(x[1] for x in active_positions)
            if used_bp_frac >= 0.96:
                equity_curve.append((curr_dt, eq))
                drawdown_curve.append((curr_dt, (eq - hwm) / hwm * 100.0))
                continue

            bp_total = eq * leverage
            risk_dollars = eq * (risk_pct / 100.0)
            rk_pct = max(float(row["risk_pct"]), 1.0)
            pos_dollars = risk_dollars / (rk_pct / 100.0)

            max_pos_dollars = bp_total * (max_pos_pct_bp / 100.0)
            avail_dollars = bp_total * (1.0 - used_bp_frac)
            pos_dollars = min(pos_dollars, max_pos_dollars, avail_dollars)

            if pos_dollars < eq * 0.04:
                equity_curve.append((curr_dt, eq))
                drawdown_curve.append((curr_dt, (eq - hwm) / hwm * 100.0))
                continue

            sim_r = float(row["sim_R"])
            pnl_dollars = pos_dollars * (rk_pct / 100.0) * sim_r - (pos_dollars * 0.001)  # comisiones
            hold_days = max(1, int(row["trade_days"]))
            end_dt = curr_dt + pd.Timedelta(days=int(hold_days * 1.45))

            entry_p = float(row["close"])
            shares = int(pos_dollars / entry_p) if entry_p > 0 else 0
            exit_p = entry_p + (entry_p - float(row["stop_loss"])) * sim_r

            trade_record = {
                "ticker": row["ticker"],
                "sector": row["sector"],
                "date_entry": row["date"],
                "date_exit": end_dt.strftime("%Y-%m-%d"),
                "entry_price": entry_p,
                "exit_price": exit_p,
                "shares": shares,
                "pos_dollars": pos_dollars,
                "risk_pct": rk_pct,
                "pnl_usd": pnl_dollars,
                "pnl_pct": (pnl_dollars / pos_dollars) * 100.0 if pos_dollars > 0 else 0.0,
                "sim_R": sim_r,
                "days_held": hold_days,
                "outcome": row["outcome"]
            }

            active_positions.append((end_dt, pos_dollars / bp_total, pnl_dollars, trade_record))
            equity_curve.append((curr_dt, eq))
            drawdown_curve.append((curr_dt, (eq - hwm) / hwm * 100.0))

        # Liquidar restantes al final
        for end_dt, pos_frac, pnl_val, t_dict in active_positions:
            eq += pnl_val
            if eq > hwm:
                hwm = eq
            dd = (eq - hwm) / hwm * 100.0
            dd_usd = hwm - eq
            if dd < max_dd_pct:
                max_dd_pct = dd
            if dd_usd > max_dd_usd:
                max_dd_usd = dd_usd
            t_dict["exit_equity"] = eq
            trades_log.append(t_dict)
            equity_curve.append((end_dt, eq))
            drawdown_curve.append((end_dt, dd))

        if len(trades_log) == 0:
            return {"empty": True, "trades_count": 0}

        df_trades = pd.DataFrame(trades_log)
        wins = df_trades[df_trades["pnl_usd"] > 0]
        losses = df_trades[df_trades["pnl_usd"] <= 0]

        total_trades = len(df_trades)
        win_count = len(wins)
        loss_count = len(losses)
        win_rate = (win_count / total_trades) * 100.0 if total_trades > 0 else 0.0

        net_profit = eq - capital
        total_return_pct = (net_profit / capital) * 100.0

        years = max(1.0, (end_yr - start_yr + 1))
        cagr = ((eq / capital) ** (1.0 / years) - 1.0) * 100.0 if eq > 0 else -100.0

        gross_win = wins["pnl_usd"].sum() if len(wins) > 0 else 0.0
        gross_loss = abs(losses["pnl_usd"].sum()) if len(losses) > 0 else 0.0
        profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)

        exp_r = df_trades["sim_R"].mean()
        avg_win_usd = wins["pnl_usd"].mean() if len(wins) > 0 else 0.0
        avg_loss_usd = losses["pnl_usd"].mean() if len(losses) > 0 else 0.0
        win_loss_ratio = abs(avg_win_usd / avg_loss_usd) if avg_loss_usd != 0 else 0.0

        calmar = cagr / abs(max_dd_pct) if max_dd_pct < 0 else 0.0
        r_std = df_trades["sim_R"].std()
        sharpe = (exp_r / r_std * np.sqrt(total_trades / years)) if r_std > 0 else 0.0

        df_eq = pd.DataFrame(equity_curve, columns=["date", "equity"]).drop_duplicates("date").sort_values("date")
        df_dd = pd.DataFrame(drawdown_curve, columns=["date", "drawdown"]).drop_duplicates("date").sort_values("date")

        return {
            "empty": False,
            "initial_capital": capital,
            "final_equity": eq,
            "net_profit": net_profit,
            "total_return_pct": total_return_pct,
            "cagr": cagr,
            "total_trades": total_trades,
            "win_count": win_count,
            "loss_count": loss_count,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "max_dd_pct": max_dd_pct,
            "max_dd_usd": max_dd_usd,
            "expectancy_R": exp_r,
            "calmar": calmar,
            "sharpe": sharpe,
            "avg_win_usd": avg_win_usd,
            "avg_loss_usd": avg_loss_usd,
            "win_loss_ratio": win_loss_ratio,
            "equity_curve": df_eq,
            "drawdown_curve": df_dd,
            "trades_df": df_trades
        }

    def run_optimization_grid(self, progress_callback=None):
        if self.df_v3 is None or len(self.df_v3) == 0:
            return []

        grid = [
            # Variaciones de caídas y rebote en ATR
            {"name": "Élite V3 Meseta Óptima", "drop52w_atr": -6.0, "c_drop20_atr": -4.5, "rally_atr": 2.2, "dry_min": 0.15, "dry_max": 0.42, "dist_min_atr": -0.2, "dist_max_atr": 1.5, "undercut_atr": -2.0, "rsi_div": 2.0},
            {"name": "Élite Conservador", "drop52w_atr": -7.0, "c_drop20_atr": -4.5, "rally_atr": 2.2, "dry_min": 0.15, "dry_max": 0.38, "dist_min_atr": 0.0, "dist_max_atr": 1.2, "undercut_atr": -1.8, "rsi_div": 3.0},
            {"name": "Élite Agresivo (Más Trades)", "drop52w_atr": -5.0, "c_drop20_atr": -4.0, "rally_atr": 1.8, "dry_min": 0.12, "dry_max": 0.45, "dist_min_atr": -0.3, "dist_max_atr": 1.8, "undercut_atr": -2.2, "rsi_div": 2.0},
            {"name": "Filtro RSI Severo (+4.0)", "drop52w_atr": -6.0, "c_drop20_atr": -4.0, "rally_atr": 2.0, "dry_min": 0.15, "dry_max": 0.40, "dist_min_atr": 0.0, "dist_max_atr": 1.5, "undercut_atr": -1.8, "rsi_div": 4.0},
            {"name": "Secado Estricto (15-35%)", "drop52w_atr": -6.0, "c_drop20_atr": -4.5, "rally_atr": 2.2, "dry_min": 0.15, "dry_max": 0.35, "dist_min_atr": -0.2, "dist_max_atr": 1.4, "undercut_atr": -1.8, "rsi_div": 2.5},
            {"name": "Rebote Rápido (Rally >= 2.5 ATR)", "drop52w_atr": -6.0, "c_drop20_atr": -4.0, "rally_atr": 2.5, "dry_min": 0.15, "dry_max": 0.42, "dist_min_atr": 0.0, "dist_max_atr": 1.5, "undercut_atr": -1.6, "rsi_div": 2.0},
            {"name": "Descuento Profundo (52w <= -8 ATR)", "drop52w_atr": -8.0, "c_drop20_atr": -5.0, "rally_atr": 2.0, "dry_min": 0.15, "dry_max": 0.45, "dist_min_atr": -0.2, "dist_max_atr": 1.5, "undercut_atr": -2.0, "rsi_div": 2.0},
            {"name": "Suelo Estricto (0 a +1 ATR)", "drop52w_atr": -6.0, "c_drop20_atr": -4.0, "rally_atr": 2.0, "dry_min": 0.15, "dry_max": 0.40, "dist_min_atr": 0.0, "dist_max_atr": 1.0, "undercut_atr": -1.5, "rsi_div": 2.0},
            {"name": "Meseta Vecino 1", "drop52w_atr": -6.0, "c_drop20_atr": -4.0, "rally_atr": 2.2, "dry_min": 0.15, "dry_max": 0.42, "dist_min_atr": -0.2, "dist_max_atr": 1.5, "undercut_atr": -2.0, "rsi_div": 2.0},
            {"name": "Meseta Vecino 2", "drop52w_atr": -6.0, "c_drop20_atr": -4.5, "rally_atr": 2.0, "dry_min": 0.15, "dry_max": 0.40, "dist_min_atr": -0.2, "dist_max_atr": 1.5, "undercut_atr": -2.0, "rsi_div": 2.0},
            {"name": "Base Amplia (Cartera A Estilo)", "drop52w_atr": -3.0, "c_drop20_atr": -3.0, "rally_atr": 1.2, "dry_min": 0.05, "dry_max": 0.50, "dist_min_atr": -0.8, "dist_max_atr": 2.0, "undercut_atr": -3.0, "rsi_div": 0.0},
        ]

        results = []
        total = len(grid)
        for idx, p in enumerate(grid):
            res = self.run_backtest(p, capital=10000.0, leverage=2.0, risk_pct=10.0, start_yr=2004, end_yr=2026)
            if res and not res.get("empty", False):
                row = dict(p)
                row.update({
                    "pass_id": idx + 1,
                    "trades": res["total_trades"],
                    "win_rate": res["win_rate"],
                    "profit_factor": res["profit_factor"],
                    "net_profit": res["net_profit"],
                    "total_ret": res["total_return_pct"],
                    "max_dd": res["max_dd_pct"],
                    "expectancy": res["expectancy_R"],
                    "calmar": res["calmar"],
                    "plateau_score": 0.5 * res["expectancy_R"] + 0.3 * (res["win_rate"] / 100.0)
                })
                results.append(row)

            if progress_callback:
                progress_callback((idx + 1) / total)

        return results


class CTraderApp(ctk.CTk):
    """Interfaz gráfica principal estilo cTrader."""

    def __init__(self):
        super().__init__()

        self.title("cTrader Studio | Wyckoff Institutional Backtester & Optimizer (Russell 1000)")
        self.geometry("1480x920")
        self.minsize(1200, 750)
        self.configure(fg_color=CLR_BG)

        self.engine = WyckoffBacktestEngine()
        self.current_result = None

        self._build_top_bar()
        self._build_main_layout()

        # Ejecutar backtest inicial automáticamente al abrir
        self.after(300, self.on_run_backtest)

    def _build_top_bar(self):
        self.top_frame = ctk.CTkFrame(self, height=54, fg_color=CLR_SURFACE, corner_radius=0)
        self.top_frame.pack(side="top", fill="x")

        # Logo / Título estilo cTrader
        logo_lbl = ctk.CTkLabel(
            self.top_frame,
            text="⬡ cTrader Studio",
            font=ctk.CTkFont(family="Inter", size=18, weight="bold"),
            text_color=CLR_CYAN
        )
        logo_lbl.pack(side="left", padx=18)

        sub_lbl = ctk.CTkLabel(
            self.top_frame,
            text="| Russell 1000 Climax & Wyckoff Re-Test V3",
            font=ctk.CTkFont(family="Inter", size=13),
            text_color=CLR_TEXT_MUTED
        )
        sub_lbl.pack(side="left", padx=5)

        # Botones de Acción Rápidos
        self.btn_export = ctk.CTkButton(
            self.top_frame,
            text="📄 Exportar Reporte",
            fg_color=CLR_CARD,
            hover_color=CLR_BORDER,
            text_color=CLR_TEXT,
            width=130,
            command=self.on_export_report
        )
        self.btn_export.pack(side="right", padx=12, pady=10)

        self.btn_optimize = ctk.CTkButton(
            self.top_frame,
            text="⚡ Optimizar Parámetros",
            fg_color="#0d9488",
            hover_color="#0f766e",
            text_color="#ffffff",
            font=ctk.CTkFont(family="Inter", size=13, weight="bold"),
            width=170,
            command=self.on_run_optimizer
        )
        self.btn_optimize.pack(side="right", padx=6, pady=10)

        self.btn_backtest = ctk.CTkButton(
            self.top_frame,
            text="▶ Ejecutar Backtest",
            fg_color="#0284c7",
            hover_color="#0369a1",
            text_color="#ffffff",
            font=ctk.CTkFont(family="Inter", size=13, weight="bold"),
            width=160,
            command=self.on_run_backtest
        )
        self.btn_backtest.pack(side="right", padx=6, pady=10)

    def _build_main_layout(self):
        self.main_container = ctk.CTkFrame(self, fg_color=CLR_BG, corner_radius=0)
        self.main_container.pack(fill="both", expand=True)

        # Barra lateral izquierda (Parámetros)
        self._build_sidebar()

        # Área central (Tabs)
        self._build_center_area()

    def _build_sidebar(self):
        self.sidebar = ctk.CTkScrollableFrame(
            self.main_container,
            width=340,
            fg_color=CLR_SURFACE,
            border_width=1,
            border_color=CLR_BORDER,
            corner_radius=0
        )
        self.sidebar.pack(side="left", fill="y", padx=0, pady=0)

        title = ctk.CTkLabel(
            self.sidebar,
            text="PARÁMETROS DE ESTRATEGIA",
            font=ctk.CTkFont(family="Inter", size=12, weight="bold"),
            text_color=CLR_TEXT_MUTED
        )
        title.pack(anchor="w", padx=16, pady=(16, 10))

        # Presets Rápidos
        preset_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        preset_frame.pack(fill="x", padx=16, pady=5)

        btn_p1 = ctk.CTkButton(
            preset_frame, text="★ Élite V3", width=95, height=26,
            fg_color=CLR_CARD, hover_color=CLR_BORDER,
            command=self.load_preset_elite
        )
        btn_p1.pack(side="left", padx=(0, 4))

        btn_p2 = ctk.CTkButton(
            preset_frame, text="Cartera A", width=95, height=26,
            fg_color=CLR_CARD, hover_color=CLR_BORDER,
            command=self.load_preset_cartera_a
        )
        btn_p2.pack(side="left", padx=4)

        btn_p3 = ctk.CTkButton(
            preset_frame, text="Reset", width=70, height=26,
            fg_color=CLR_CARD, hover_color=CLR_BORDER,
            command=self.load_preset_elite
        )
        btn_p3.pack(side="left", padx=4)

        # 1. Capital & Riesgo
        self._create_section_label("1. GESTIÓN DE CAPITAL & RIESGO")
        self.in_capital = self._create_input_field("Capital Inicial ($):", "10000")
        self.in_risk_pct = self._create_input_field("Riesgo por Operación (%):", "10.0")
        self.in_leverage = self._create_input_field("Apalancamiento Máx (x):", "2.0")
        self.in_max_pos_bp = self._create_input_field("Máx Exposición/Acción (% Poder Compra):", "25.0")
        self.in_max_open = self._create_input_field("Máx Posiciones Simultáneas:", "10")

        # 2. Filtros Wyckoff Normalizados por ATR
        self._create_section_label("2. FILTRO WYCKOFF (MÚLTIPLOS DE ATR)")
        self.in_c_drop = self._create_input_field("Caída Clímax 20d (<= x ATR):", "-4.5")
        self.in_drop52w = self._create_input_field("Descuento 52s (<= x ATR):", "-6.0")
        self.in_rally = self._create_input_field("Automatic Rally (>= x ATR):", "2.2")
        self.in_dry_min = self._create_input_field("Secado Volumen Mín (%):", "15")
        self.in_dry_max = self._create_input_field("Secado Volumen Máx (%):", "42")
        self.in_dist_min = self._create_input_field("Distancia al Suelo Mín (x ATR):", "-0.2")
        self.in_dist_max = self._create_input_field("Distancia al Suelo Máx (x ATR):", "1.5")
        self.in_undercut = self._create_input_field("Sacudida Máx Undercut (>= x ATR):", "-2.0")
        self.in_rsi_div = self._create_input_field("Divergencia RSI Mín (pts):", "2.0")

        # 3. Periodo
        self._create_section_label("3. PERIODO DE PRUEBA")
        self.opt_period = ctk.CTkOptionMenu(
            self.sidebar,
            values=[
                "Historial Completo (2004-2026)",
                "In-Sample Entrenamiento (2004-2015)",
                "Out-of-Sample 1 Ciego (2016-2020)",
                "Out-of-Sample 2 Ciego (2021-2026)",
                "Total Fuera de Muestra (2016-2026)"
            ],
            fg_color=CLR_CARD,
            button_color=CLR_BORDER,
            text_color=CLR_TEXT
        )
        self.opt_period.pack(fill="x", padx=16, pady=6)
        self.opt_period.set("Historial Completo (2004-2026)")

        ctk.CTkLabel(self.sidebar, text="").pack(pady=10)

    def _create_section_label(self, text):
        lbl = ctk.CTkLabel(
            self.sidebar,
            text=text,
            font=ctk.CTkFont(family="Inter", size=11, weight="bold"),
            text_color=CLR_CYAN
        )
        lbl.pack(anchor="w", padx=16, pady=(18, 6))

    def _create_input_field(self, label_text, default_val):
        row = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=3)

        lbl = ctk.CTkLabel(row, text=label_text, font=ctk.CTkFont(size=12), text_color=CLR_TEXT)
        lbl.pack(side="left")

        entry = ctk.CTkEntry(row, width=80, height=28, fg_color=CLR_CARD, border_color=CLR_BORDER, text_color="#ffffff")
        entry.insert(0, str(default_val))
        entry.pack(side="right")
        return entry

    def _build_center_area(self):
        self.tabview = ctk.CTkTabview(
            self.main_container,
            fg_color=CLR_BG,
            segmented_button_fg_color=CLR_SURFACE,
            segmented_button_selected_color=CLR_BORDER,
            segmented_button_selected_hover_color=CLR_BORDER,
            segmented_button_unselected_color=CLR_SURFACE,
            text_color=CLR_TEXT
        )
        self.tabview.pack(side="right", fill="both", expand=True, padx=12, pady=8)

        self.tab_overview = self.tabview.add("📊 Rendimiento & Gráficos")
        self.tab_trades = self.tabview.add("📋 Historial de Operaciones")
        self.tab_optimizer = self.tabview.add("⚡ Optimizador Cuantitativo")
        self.tab_radar = self.tabview.add("📡 Radar en Vivo")

        self._build_overview_tab()
        self._build_trades_tab()
        self._build_optimizer_tab()
        self._build_radar_tab()

    def _build_overview_tab(self):
        # Panel superior de Métricas (Tiles cTrader)
        self.metrics_frame = ctk.CTkFrame(self.tab_overview, fg_color="transparent")
        self.metrics_frame.pack(fill="x", padx=6, pady=(4, 10))

        self.metric_cards = {}
        metric_defs = [
            ("equidad", "EQUIDAD FINAL", "$10,000.00", "+0.00%"),
            ("net_profit", "NET PROFIT", "$0.00", "0 Trades"),
            ("win_rate", "WIN RATE", "0.0%", "0 G / 0 P"),
            ("profit_factor", "PROFIT FACTOR", "0.00", "E[R]: +0.00R"),
            ("max_dd", "MAX DRAWDOWN", "0.00%", "$0.00"),
            ("cagr", "CAGR / CALMAR", "0.0%", "Calmar: 0.00"),
        ]

        for idx, (m_id, title, val, sub) in enumerate(metric_defs):
            card = ctk.CTkFrame(self.metrics_frame, fg_color=CLR_SURFACE, border_width=1, border_color=CLR_BORDER, corner_radius=10)
            card.pack(side="left", fill="both", expand=True, padx=4)

            lbl_t = ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=10, weight="bold"), text_color=CLR_TEXT_MUTED)
            lbl_t.pack(anchor="w", padx=12, pady=(8, 2))

            lbl_v = ctk.CTkLabel(card, text=val, font=ctk.CTkFont(family="JetBrains Mono", size=18, weight="bold"), text_color="#ffffff")
            lbl_v.pack(anchor="w", padx=12, pady=0)

            lbl_s = ctk.CTkLabel(card, text=sub, font=ctk.CTkFont(size=11), text_color=CLR_GREEN)
            lbl_s.pack(anchor="w", padx=12, pady=(0, 8))

            self.metric_cards[m_id] = (lbl_v, lbl_s)

        # Gráfico Matplotlib embebido estilo cTrader Dark Mode
        self.chart_frame = ctk.CTkFrame(self.tab_overview, fg_color=CLR_SURFACE, border_width=1, border_color=CLR_BORDER, corner_radius=12)
        self.chart_frame.pack(fill="both", expand=True, padx=6, pady=4)

        self.fig, (self.ax_eq, self.ax_dd) = plt.subplots(
            2, 1, figsize=(10, 6), sharex=True,
            gridspec_kw={"height_ratios": [3.2, 1.2]}
        )
        self.fig.patch.set_facecolor(CLR_SURFACE)

        self._style_axes(self.ax_eq)
        self._style_axes(self.ax_dd)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.chart_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

    def _style_axes(self, ax):
        ax.set_facecolor(CLR_CARD)
        ax.tick_params(colors=CLR_TEXT_MUTED, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color(CLR_BORDER)
        ax.grid(True, linestyle="--", alpha=0.3, color=CLR_BORDER)

    def _build_trades_tab(self):
        filter_bar = ctk.CTkFrame(self.tab_trades, fg_color="transparent")
        filter_bar.pack(fill="x", padx=8, pady=6)

        ctk.CTkLabel(filter_bar, text="Filtrar por Ticker:", text_color=CLR_TEXT_MUTED).pack(side="left", padx=5)
        self.ent_search_trade = ctk.CTkEntry(filter_bar, width=120, height=28, fg_color=CLR_CARD, border_color=CLR_BORDER)
        self.ent_search_trade.pack(side="left", padx=5)
        self.ent_search_trade.bind("<KeyRelease>", lambda e: self.filter_trades_table())

        btn_all = ctk.CTkButton(filter_bar, text="Todos", width=70, height=26, fg_color=CLR_CARD, command=lambda: self.filter_trades_by_outcome("ALL"))
        btn_all.pack(side="left", padx=4)

        btn_win = ctk.CTkButton(filter_bar, text="Ganadores", width=80, height=26, fg_color=CLR_CARD, command=lambda: self.filter_trades_by_outcome("WIN"))
        btn_win.pack(side="left", padx=4)

        btn_loss = ctk.CTkButton(filter_bar, text="Perdedores", width=80, height=26, fg_color=CLR_CARD, command=lambda: self.filter_trades_by_outcome("LOSS"))
        btn_loss.pack(side="left", padx=4)

        self.lbl_trade_count = ctk.CTkLabel(filter_bar, text="", text_color=CLR_CYAN, font=ctk.CTkFont(weight="bold"))
        self.lbl_trade_count.pack(side="right", padx=12)

        # Treeview con estilo cTrader
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Treeview",
            background=CLR_SURFACE,
            foreground=CLR_TEXT,
            fieldbackground=CLR_SURFACE,
            rowheight=26,
            font=("Inter", 9)
        )
        style.configure(
            "Treeview.Heading",
            background=CLR_CARD,
            foreground=CLR_TEXT_MUTED,
            font=("Inter", 9, "bold"),
            relief="flat"
        )
        style.map("Treeview", background=[("selected", "#1e3a8a")])

        cols = ("idx", "ticker", "sector", "date_in", "date_out", "price_in", "price_out", "shares", "pos_val", "pnl_usd", "pnl_pct", "r_mult", "days", "reason")
        self.tree_trades = ttk.Treeview(self.tab_trades, columns=cols, show="headings", height=20)

        headers = [
            ("idx", "#", 40),
            ("ticker", "Ticker", 70),
            ("sector", "Sector", 120),
            ("date_in", "Entrada", 90),
            ("date_out", "Salida", 90),
            ("price_in", "Precio In", 80),
            ("price_out", "Precio Out", 80),
            ("shares", "Acciones", 70),
            ("pos_val", "Valor ($)", 90),
            ("pnl_usd", "PnL ($)", 90),
            ("pnl_pct", "PnL (%)", 80),
            ("r_mult", "R-Mult", 70),
            ("days", "Días", 50),
            ("reason", "Motivo Salida", 110)
        ]

        for col_id, col_text, col_w in headers:
            self.tree_trades.heading(col_id, text=col_text)
            self.tree_trades.column(col_id, width=col_w, anchor="center")

        scroll_y = ttk.Scrollbar(self.tab_trades, orient="vertical", command=self.tree_trades.yview)
        self.tree_trades.configure(yscrollcommand=scroll_y.set)

        self.tree_trades.pack(side="left", fill="both", expand=True, padx=(8, 0), pady=8)
        scroll_y.pack(side="right", fill="y", padx=(0, 8), pady=8)

    def _build_optimizer_tab(self):
        info_frame = ctk.CTkFrame(self.tab_optimizer, fg_color=CLR_SURFACE, border_width=1, border_color=CLR_BORDER, corner_radius=10)
        info_frame.pack(fill="x", padx=8, pady=8)

        ctk.CTkLabel(
            info_frame,
            text="Optimizador Cuantitativo Anti-Sobreajuste (Búsqueda de Meseta de Estabilidad)",
            font=ctk.CTkFont(family="Inter", size=13, weight="bold"),
            text_color="#ffffff"
        ).pack(anchor="w", padx=14, pady=(10, 4))

        ctk.CTkLabel(
            info_frame,
            text="Evalúa automáticamente combinaciones de parámetros sobre el historial. Haz DOBLE CLIC en cualquier fila para cargar esos parámetros directamente en el backtest.",
            font=ctk.CTkFont(size=11),
            text_color=CLR_TEXT_MUTED
        ).pack(anchor="w", padx=14, pady=(0, 10))

        # Barra de progreso
        prog_bar_frame = ctk.CTkFrame(self.tab_optimizer, fg_color="transparent")
        prog_bar_frame.pack(fill="x", padx=8, pady=4)

        self.prog_bar = ctk.CTkProgressBar(prog_bar_frame, fg_color=CLR_CARD, progress_color=CLR_CYAN)
        self.prog_bar.pack(side="left", fill="x", expand=True, padx=(4, 10))
        self.prog_bar.set(0)

        self.lbl_opt_status = ctk.CTkLabel(prog_bar_frame, text="Listo", font=ctk.CTkFont(size=11), text_color=CLR_TEXT_MUTED)
        self.lbl_opt_status.pack(side="right", padx=6)

        # Tabla de Resultados de Optimización
        cols_opt = ("pass_id", "name", "drop52w", "c_drop20", "rally", "dry_max", "rsi_div", "trades", "win_rate", "profit_factor", "total_ret", "max_dd", "score")
        self.tree_opt = ttk.Treeview(self.tab_optimizer, columns=cols_opt, show="headings", height=18)

        opt_headers = [
            ("pass_id", "Pass #", 60),
            ("name", "Configuración / Escenario", 200),
            ("drop52w", "52w ATR", 80),
            ("c_drop20", "20d ATR", 80),
            ("rally", "Rally ATR", 80),
            ("dry_max", "Vol Máx", 80),
            ("rsi_div", "RSI Div", 80),
            ("trades", "Trades", 70),
            ("win_rate", "Win Rate %", 90),
            ("profit_factor", "Profit Factor", 90),
            ("total_ret", "Retorno %", 90),
            ("max_dd", "Max DD %", 90),
            ("score", "Puntaje Meseta", 100),
        ]

        for col_id, col_text, col_w in opt_headers:
            self.tree_opt.heading(col_id, text=col_text)
            self.tree_opt.column(col_id, width=col_w, anchor="center")

        scroll_opt_y = ttk.Scrollbar(self.tab_optimizer, orient="vertical", command=self.tree_opt.yview)
        self.tree_opt.configure(yscrollcommand=scroll_opt_y.set)

        self.tree_opt.pack(side="left", fill="both", expand=True, padx=(8, 0), pady=8)
        scroll_opt_y.pack(side="right", fill="y", padx=(0, 8), pady=8)

        self.tree_opt.bind("<Double-1>", self.on_select_optimization_row)

    def _build_radar_tab(self):
        info_frame = ctk.CTkFrame(self.tab_radar, fg_color=CLR_SURFACE, border_width=1, border_color=CLR_BORDER, corner_radius=10)
        info_frame.pack(fill="x", padx=8, pady=8)

        ctk.CTkLabel(
            info_frame,
            text="Radar de Oportunidades en Tiempo Real (Russell 1000)",
            font=ctk.CTkFont(family="Inter", size=13, weight="bold"),
            text_color="#ffffff"
        ).pack(anchor="w", padx=14, pady=(10, 4))

        ctk.CTkLabel(
            info_frame,
            text="Muestra las acciones que cumplen exactamente los parámetros seleccionados en la última fecha registrada en el mercado.",
            font=ctk.CTkFont(size=11),
            text_color=CLR_TEXT_MUTED
        ).pack(anchor="w", padx=14, pady=(0, 10))

        cols_radar = ("ticker", "sector", "date", "price", "stop_loss", "risk_pct", "tp1", "tp2", "dry_pct", "rsi_div", "setup")
        self.tree_radar = ttk.Treeview(self.tab_radar, columns=cols_radar, show="headings", height=18)

        radar_headers = [
            ("ticker", "Ticker", 80),
            ("sector", "Sector", 140),
            ("date", "Fecha Cierre", 100),
            ("price", "Precio Actual", 90),
            ("stop_loss", "Stop Loss", 90),
            ("risk_pct", "Riesgo %", 80),
            ("tp1", "TP1 (1.5R)", 90),
            ("tp2", "TP2 (3.0R)", 90),
            ("dry_pct", "Vol Seco %", 90),
            ("rsi_div", "RSI Div", 80),
            ("setup", "Calidad del Setup", 180)
        ]

        for col_id, col_text, col_w in radar_headers:
            self.tree_radar.heading(col_id, text=col_text)
            self.tree_radar.column(col_id, width=col_w, anchor="center")

        scroll_r_y = ttk.Scrollbar(self.tab_radar, orient="vertical", command=self.tree_radar.yview)
        self.tree_radar.configure(yscrollcommand=scroll_r_y.set)

        self.tree_radar.pack(side="left", fill="both", expand=True, padx=(8, 0), pady=8)
        scroll_r_y.pack(side="right", fill="y", padx=(0, 8), pady=8)

    # ------------------ EVENT HANDLERS & LÓGICA ------------------

    def get_ui_parameters(self):
        try:
            return {
                "drop52w_atr": float(self.in_drop52w.get()),
                "c_drop20_atr": float(self.in_c_drop.get()),
                "rally_atr": float(self.in_rally.get()),
                "dry_min": float(self.in_dry_min.get()) / 100.0,
                "dry_max": float(self.in_dry_max.get()) / 100.0,
                "dist_min_atr": float(self.in_dist_min.get()),
                "dist_max_atr": float(self.in_dist_max.get()),
                "undercut_atr": float(self.in_undercut.get()),
                "rsi_div": float(self.in_rsi_div.get()),
                "day_ret_atr": -1.2
            }
        except Exception:
            return {
                "drop52w_atr": -6.0, "c_drop20_atr": -4.5, "rally_atr": 2.2,
                "dry_min": 0.15, "dry_max": 0.42, "dist_min_atr": -0.2,
                "dist_max_atr": 1.5, "undercut_atr": -2.0, "rsi_div": 2.0,
                "day_ret_atr": -1.2
            }

    def get_period_years(self):
        txt = self.opt_period.get()
        if "In-Sample" in txt:
            return 2004, 2015
        elif "Out-of-Sample 1" in txt:
            return 2016, 2020
        elif "Out-of-Sample 2" in txt:
            return 2021, 2026
        elif "Total Fuera de Muestra" in txt:
            return 2016, 2026
        return 2004, 2026

    def on_run_backtest(self):
        p = self.get_ui_parameters()
        s_yr, e_yr = self.get_period_years()
        cap = float(self.in_capital.get())
        lev = float(self.in_leverage.get())
        rk = float(self.in_risk_pct.get())
        max_pos_bp = float(self.in_max_pos_bp.get())
        max_open = int(self.in_max_open.get())

        res = self.engine.run_backtest(
            p, capital=cap, leverage=lev, risk_pct=rk,
            max_pos_pct_bp=max_pos_bp, max_open_pos=max_open,
            start_yr=s_yr, end_yr=e_yr
        )

        if not res or res.get("empty", False):
            messagebox.showinfo("Sin Operaciones", "Ninguna acción cumplió con los filtros en el periodo seleccionado.")
            return

        self.current_result = res
        self._update_metrics_display(res)
        self._update_charts(res)
        self._update_trades_table(res["trades_df"])
        self._update_radar_table(p)

    def _update_metrics_display(self, res):
        # 1. Equidad
        eq_val = f"${res['final_equity']:,.2f}"
        eq_sub = f"{res['total_return_pct']:+.2f}%"
        self.metric_cards["equidad"][0].configure(text=eq_val)
        self.metric_cards["equidad"][1].configure(
            text=eq_sub,
            text_color=CLR_GREEN if res["total_return_pct"] >= 0 else CLR_RED
        )

        # 2. Net Profit
        np_val = f"${res['net_profit']:+,.2f}"
        np_sub = f"{res['total_trades']} Trades Totales"
        self.metric_cards["net_profit"][0].configure(text=np_val)
        self.metric_cards["net_profit"][1].configure(text=np_sub)

        # 3. Win Rate
        wr_val = f"{res['win_rate']:.1f}%"
        wr_sub = f"{res['win_count']} Ganados / {res['loss_count']} Perdidos"
        self.metric_cards["win_rate"][0].configure(text=wr_val)
        self.metric_cards["win_rate"][1].configure(text=wr_sub)

        # 4. Profit Factor
        pf_val = f"{res['profit_factor']:.2f}"
        pf_sub = f"E[R]: {res['expectancy_R']:+.3f} R"
        self.metric_cards["profit_factor"][0].configure(text=pf_val)
        self.metric_cards["profit_factor"][1].configure(text=pf_sub)

        # 5. Drawdown
        dd_val = f"{res['max_dd_pct']:.2f}%"
        dd_sub = f"-${res['max_dd_usd']:,.2f}"
        self.metric_cards["max_dd"][0].configure(text=dd_val, text_color=CLR_RED if res["max_dd_pct"] < -10 else CLR_TEXT)
        self.metric_cards["max_dd"][1].configure(text=dd_sub)

        # 6. CAGR / Calmar
        cagr_val = f"{res['cagr']:.1f}%"
        cagr_sub = f"Calmar: {res['calmar']:.2f} | Sharpe: {res['sharpe']:.2f}"
        self.metric_cards["cagr"][0].configure(text=cagr_val)
        self.metric_cards["cagr"][1].configure(text=cagr_sub)

    def _update_charts(self, res):
        self.ax_eq.clear()
        self.ax_dd.clear()
        self._style_axes(self.ax_eq)
        self._style_axes(self.ax_dd)

        df_eq = res["equity_curve"]
        df_dd = res["drawdown_curve"]

        # Curva de Equidad
        self.ax_eq.plot(df_eq["date"], df_eq["equity"], color=CLR_CYAN, linewidth=2.0, label="Equidad Neta ($)")
        hwm = df_eq["equity"].cummax()
        self.ax_eq.plot(df_eq["date"], hwm, color=CLR_GOLD, linewidth=1.2, linestyle="--", alpha=0.7, label="High Watermark")
        self.ax_eq.axhline(res["initial_capital"], color=CLR_TEXT_MUTED, linestyle=":", alpha=0.5)

        self.ax_eq.set_title("Curva de Equidad Acumulada ($ USD)", color=CLR_TEXT, fontsize=11, fontweight="bold", pad=8)
        self.ax_eq.legend(loc="upper left", facecolor=CLR_CARD, edgecolor=CLR_BORDER, labelcolor=CLR_TEXT, fontsize=8)

        # Underwater Drawdown (%)
        self.ax_dd.fill_between(df_dd["date"], df_dd["drawdown"], 0, color=CLR_RED, alpha=0.45)
        self.ax_dd.plot(df_dd["date"], df_dd["drawdown"], color=CLR_RED, linewidth=1.2)
        self.ax_dd.set_title("Drawdown Submarino (%)", color=CLR_TEXT_MUTED, fontsize=10, pad=4)
        self.ax_dd.set_ylabel("%", color=CLR_TEXT_MUTED, fontsize=9)

        self.fig.tight_layout()
        self.canvas.draw()

    def _update_trades_table(self, df_trades):
        for item in self.tree_trades.get_children():
            self.tree_trades.delete(item)

        self.all_trades_records = []
        for idx, row in df_trades.iterrows():
            rec = (
                idx + 1,
                row["ticker"],
                row["sector"][:18],
                row["date_entry"],
                row["date_exit"],
                f"${row['entry_price']:.2f}",
                f"${row['exit_price']:.2f}",
                row["shares"],
                f"${row['pos_dollars']:,.0f}",
                f"${row['pnl_usd']:+,.2f}",
                f"{row['pnl_pct']:+.1f}%",
                f"{row['sim_R']:+.2f}R",
                row["days_held"],
                row["outcome"]
            )
            self.all_trades_records.append(rec)
            self.tree_trades.insert("", "end", values=rec)

        self.lbl_trade_count.configure(text=f"Total: {len(df_trades)} operaciones")

    def filter_trades_table(self):
        query = self.ent_search_trade.get().upper().strip()
        for item in self.tree_trades.get_children():
            self.tree_trades.delete(item)

        cnt = 0
        for rec in self.all_trades_records:
            if not query or query in rec[1].upper() or query in rec[2].upper():
                self.tree_trades.insert("", "end", values=rec)
                cnt += 1
        self.lbl_trade_count.configure(text=f"Mostrando: {cnt} de {len(self.all_trades_records)}")

    def filter_trades_by_outcome(self, mode):
        for item in self.tree_trades.get_children():
            self.tree_trades.delete(item)

        cnt = 0
        for rec in self.all_trades_records:
            pnl_val = float(rec[9].replace("$", "").replace(",", ""))
            if mode == "ALL":
                self.tree_trades.insert("", "end", values=rec)
                cnt += 1
            elif mode == "WIN" and pnl_val > 0:
                self.tree_trades.insert("", "end", values=rec)
                cnt += 1
            elif mode == "LOSS" and pnl_val <= 0:
                self.tree_trades.insert("", "end", values=rec)
                cnt += 1
        self.lbl_trade_count.configure(text=f"Filtrados: {cnt} operaciones")

    def _update_radar_table(self, params):
        for item in self.tree_radar.get_children():
            self.tree_radar.delete(item)

        if self.engine.df_v3 is None:
            return

        # Filtrar últimas fechas del dataset (2026)
        recent_df = self.engine.df_v3[self.engine.df_v3["year"] >= 2026].copy()
        mask = (
            (recent_df["drop52w_atr"] <= params["drop52w_atr"]) &
            (recent_df["c_drop20_atr"] <= params["c_drop20_atr"]) &
            (recent_df["rally_atr"] >= params["rally_atr"]) &
            (recent_df["dry_ratio"] >= params["dry_min"]) &
            (recent_df["dry_ratio"] <= params["dry_max"]) &
            (recent_df["dist_floor_atr"] >= params["dist_min_atr"]) &
            (recent_df["dist_floor_atr"] <= params["dist_max_atr"]) &
            (recent_df["undercut_atr"] >= params["undercut_atr"]) &
            (recent_df["rsi_div"] >= params["rsi_div"])
        )
        candidates = recent_df[mask].tail(15)

        for _, r in candidates.iterrows():
            entry_p = float(r["close"])
            stop_p = float(r["stop_loss"])
            rk_pct = float(r["risk_pct"])
            risk_dol = entry_p - stop_p
            tp1 = entry_p + 1.5 * risk_dol
            tp2 = entry_p + 3.0 * risk_dol
            rec = (
                r["ticker"],
                r["sector"][:18],
                r["date"],
                f"${entry_p:.2f}",
                f"${stop_p:.2f}",
                f"{rk_pct:.1f}%",
                f"${tp1:.2f}",
                f"${tp2:.2f}",
                f"{r['dry_ratio']*100:.0f}%",
                f"{r['rsi_div']:+.1f}",
                "★ ÉLITE V3 (Wyckoff Spring)"
            )
            self.tree_radar.insert("", "end", values=rec)

    def on_run_optimizer(self):
        self.tabview.set("⚡ Optimizador Cuantitativo")
        self.lbl_opt_status.configure(text="Ejecutando simulación en malla...")
        self.prog_bar.set(0.05)

        def worker():
            results = self.engine.run_optimization_grid(
                progress_callback=lambda f: self.prog_bar.set(f)
            )
            self.after(0, lambda: self._on_optimization_finished(results))

        threading.Thread(target=worker, daemon=True).start()

    def _on_optimization_finished(self, results):
        for item in self.tree_opt.get_children():
            self.tree_opt.delete(item)

        self.opt_results_cache = results
        for r in results:
            rec = (
                r["pass_id"],
                r["name"],
                f"{r['drop52w_atr']:.1f}",
                f"{r['c_drop20_atr']:.1f}",
                f"{r['rally_atr']:.1f}",
                f"{r['dry_max']*100:.0f}%",
                f"{r['rsi_div']:+.1f}",
                r["trades"],
                f"{r['win_rate']:.1f}%",
                f"{r['profit_factor']:.2f}",
                f"{r['total_ret']:+.1f}%",
                f"{r['max_dd']:.1f}%",
                f"{r['plateau_score']:.3f}"
            )
            self.tree_opt.insert("", "end", values=rec)

        self.lbl_opt_status.configure(text=f"Completado: {len(results)} escenarios evaluados.")
        self.prog_bar.set(1.0)

    def on_select_optimization_row(self, event):
        sel = self.tree_opt.selection()
        if not sel:
            return
        item_vals = self.tree_opt.item(sel[0], "values")
        pass_id = int(item_vals[0])

        target = None
        for r in getattr(self, "opt_results_cache", []):
            if r["pass_id"] == pass_id:
                target = r
                break

        if target:
            self.in_drop52w.delete(0, "end")
            self.in_drop52w.insert(0, str(target["drop52w_atr"]))

            self.in_c_drop.delete(0, "end")
            self.in_c_drop.insert(0, str(target["c_drop20_atr"]))

            self.in_rally.delete(0, "end")
            self.in_rally.insert(0, str(target["rally_atr"]))

            self.in_dry_max.delete(0, "end")
            self.in_dry_max.insert(0, str(int(target["dry_max"] * 100)))

            self.in_rsi_div.delete(0, "end")
            self.in_rsi_div.insert(0, str(target["rsi_div"]))

            self.tabview.set("📊 Rendimiento & Gráficos")
            self.on_run_backtest()

    def load_preset_elite(self):
        self.in_drop52w.delete(0, "end")
        self.in_drop52w.insert(0, "-6.0")

        self.in_c_drop.delete(0, "end")
        self.in_c_drop.insert(0, "-4.5")

        self.in_rally.delete(0, "end")
        self.in_rally.insert(0, "2.2")

        self.in_dry_min.delete(0, "end")
        self.in_dry_min.insert(0, "15")

        self.in_dry_max.delete(0, "end")
        self.in_dry_max.insert(0, "42")

        self.in_dist_min.delete(0, "end")
        self.in_dist_min.insert(0, "-0.2")

        self.in_dist_max.delete(0, "end")
        self.in_dist_max.insert(0, "1.5")

        self.in_undercut.delete(0, "end")
        self.in_undercut.insert(0, "-2.0")

        self.in_rsi_div.delete(0, "end")
        self.in_rsi_div.insert(0, "2.0")

        self.in_risk_pct.delete(0, "end")
        self.in_risk_pct.insert(0, "10.0")

        self.on_run_backtest()

    def load_preset_cartera_a(self):
        self.in_drop52w.delete(0, "end")
        self.in_drop52w.insert(0, "-3.0")

        self.in_c_drop.delete(0, "end")
        self.in_c_drop.insert(0, "-3.0")

        self.in_rally.delete(0, "end")
        self.in_rally.insert(0, "1.2")

        self.in_dry_min.delete(0, "end")
        self.in_dry_min.insert(0, "5")

        self.in_dry_max.delete(0, "end")
        self.in_dry_max.insert(0, "50")

        self.in_dist_min.delete(0, "end")
        self.in_dist_min.insert(0, "-0.8")

        self.in_dist_max.delete(0, "end")
        self.in_dist_max.insert(0, "2.0")

        self.in_undercut.delete(0, "end")
        self.in_undercut.insert(0, "-3.0")

        self.in_rsi_div.delete(0, "end")
        self.in_rsi_div.insert(0, "0.0")

        self.in_risk_pct.delete(0, "end")
        self.in_risk_pct.insert(0, "1.5")

        self.on_run_backtest()

    def on_export_report(self):
        if not self.current_result:
            messagebox.showinfo("Aviso", "Ejecuta un backtest antes de exportar el reporte.")
            return

        fpath = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("Archivo CSV", "*.csv"), ("Todos los archivos", "*.*")],
            initialfile=f"backtest_trades_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )
        if fpath:
            self.current_result["trades_df"].to_csv(fpath, index=False)
            messagebox.showinfo("Éxito", f"Historial de operaciones exportado correctamente a:\n{fpath}")


def main():
    app = CTraderApp()
    app.mainloop()


if __name__ == "__main__":
    main()
