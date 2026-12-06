# 📊 Sistema Clímax Russell 1000 — Wyckoff Studio & Scanner

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#)
[![Domain](https://img.shields.io/badge/Domain-Quantitative%20Trading%20%7C%20Wyckoff-emerald.svg)](#)

## 📌 Visión General

**Sistema Clímax Russell 1000** es una suite de investigación cuantitativa y análisis de volumen/precio basada en la metodología **Wyckoff** (eventos de Clímax de Venta/Compra y absorción institucional) aplicada al universo de acciones del **Russell 1000**, con interfaz de escritorio (`ctrader_wyckoff_studio.py`).

---

## 🏗️ Arquitectura del Pipeline

```text
PROYECTO_CLIMAX_RUSSELL1000/
├── 01_DATA/                   # Descarga y normalización de series históricas
├── 02_FEATURE_ENGINEERING/    # Cálculo de métricas de volumen relativo, ATR y clímax
├── 03_STATISTICAL_ANALYSIS/   # Validación estadística de eventos y retornos
├── 04_SCANNER/                # Escáner de oportunidades en tiempo real
├── 05_PORTFOLIO_SIMULATOR/    # Simulador de cartera y gestión de riesgo
└── ctrader_wyckoff_studio.py  # Aplicación principal de estudio y monitoreo
```

---

## ⚙️ Uso

1. Activar el entorno virtual e instalar dependencias.
2. Ejecutar `python ctrader_wyckoff_studio.py` para abrir la interfaz de análisis y scanner.
