# PROTOCOLO DE VALIDACIÓN CUANTITATIVA V3 (ATR-SCALED): 3 PRUEBAS CONTRA SOBREAJUSTE
**Universo:** 977 acciones del Russell 1000 (2004–2026, 22 años)  
**Eventos Base V3 (Normalizados por Volatilidad Propia `ATR%`):** 11,019 eventos causales de Fase 2.

---

## 1. Prueba 1: Optimización por Meseta de Estabilidad (Sin Sobreajuste) en `2004–2015`

Para eliminar el sesgo entre empresas estables (`Walmart`, `ATR ~ 1.1%`) y empresas hiper-volátiles (`AMD`, `ATR ~ 4.5%`), todas las variables de precio se expresaron en **múltiplos de la volatilidad diaria propia de cada acción (`ATR_14%`)**.

Para evitar el *overfitting* (sobreajuste):
1. **Aislamiento Temporal Estricto:** Se prohibió tocar los datos de `2016 a 2026`. La búsqueda se realizó **únicamente en el bloque `2004–2015` (3,865 eventos)**.
2. **Selección por Meseta (*Plateau Score*), NO por Pico Aislado:** Se evaluaron 2,592 combinaciones y se exigió que el parámetro elegido estuviera en el **centro de una meseta plana**, donde al alterar hacia arriba o hacia abajo los umbrales vecinos el sistema siguiera siendo rentable con $t\text{-stat} > 1.85$.

### Los Parámetros Óptimos Adaptativos (Centro de la Meseta `2004–2015`):
| Regla Adaptativa V3 | Umbral en Unidades de Volatilidad (`ATR`) | Equivalencia en **Walmart** (`ATR = 1.2%`) | Equivalencia en **AMD** (`ATR = 4.5%`) |
| :--- | :---: | :---: | :---: |
| **1. Caída Clímax 20d (`c_drop20_atr`)** | **`<= -4.0 a -4.5 × ATR`** | Caída previa de `-4.8% a -5.4%` | Exige caída previa de **`-18.0% a -20.3%`** |
| **2. Descuento 52 Sem (`drop52w_atr`)** | **`<= -6.0 × ATR`** | Descuento anual `<= -7.2%` | Exige descuento anual **`<= -27.0%`** |
| **3. Automatic Rally (`rally_atr`)** | **`>= +2.2 × ATR`** | Rebote previo `>= +2.6%` | Exige rebote previo **`>= +9.9%`** |
| **4. Distancia al Suelo (`dist_floor_atr`)** | **`-0.2 a +1.5 × ATR`** | Entre `-0.2%` y `+1.8%` del suelo | Entre `-0.9%` y `+6.8%` del suelo |
| **5. Sacudida Máxima (`undercut_atr`)** | **`>= -2.0 × ATR`** | Máx `-2.4%` bajo el soporte | Máx `-9.0%` de mecha intradía |
| **6. Secado de Volumen (`dry_ratio`)** | **`15% a 42%` del clímax** | `15% a 42%` | `15% a 42%` |
| **7. Divergencia RSI (`rsi_div`)** | **`>= +2.0 pts`** | `>= +2.0 pts` | `>= +2.0 pts` |
| **8. Vela del Test (`day_ret_atr`)** | **`>= -1.2 × ATR`** | Caída máx del día `-1.4%` | Caída máx del día `-5.4%` |

---

## 2. Prueba 2: Validación Ciega *Walk-Forward Out-of-Sample* (`2016–2026`)

Congelando los parámetros descubiertos en `2004–2015` sin tocar un solo número, los ejecutamos **a ciegas** sobre los 11 años siguientes (`2016–2020` y `2021–2026`):

| Bloque Temporal | Nº Trades | Win Rate Neto | Tasa Stop Loss | Esperanza ($E[R]$) | Retorno Medio / Acción | Profit Factor | $t\text{-stat}$ | Certeza Estadística ($1 - p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Base V3 Sin Filtro (`2004–2026`)** | 11,019 | 49.9% | 45.5% | +0.196 R | +1.50% | 1.42 | 16.45 | **100.00%** |
| **1. Entrenamiento In-Sample (`2004–2015`)** | 94 | 51.1% | 48.9% | +0.257 R | +1.03% | 1.53 | 1.88 | **96.82%** |
| **2. Prueba Ciega OOS 1 (`2016–2020`)** | 39 | **61.5%** | **30.8%** | **+0.592 R** | **+3.74%** | **2.72** | 2.87 | **99.67%** |
| **3. Prueba Ciega OOS 2 (`2021–2026`)** | 121 | **53.7%** | **43.8%** | **+0.324 R** | **+3.07%** | **1.73** | 2.70 | **99.60%** |
| **4. TOTAL FUERA DE MUESTRA (`2016–2026`)** | **160** | **55.6%** | **40.6%** | **+0.389 R** | **+3.23%** | **1.93** | **3.75** | **99.99%** |
| **5. HISTORIAL COMPLETO (`2004–2026`)** | **254** | **53.9%** | **43.7%** | **+0.340 R** | **+2.42%** | **1.76** | **4.12** | **100.00%** |

### Auditoría de Equilibrio Transversal (`Walmart` vs `AMD`):
Al normalizar por `ATR`, el filtro ya no discrimina a las empresas estables ni se deja engañar por el ruido de las tecnológicas volátiles. **Los 3 segmentos ganan dinero con alta consistencia:**

| Segmento de Volatilidad | Nº Trades | Peso en Cartera | Win Rate Neto | Esperanza ($E[R]$) | Profit Factor | Retorno Medio / Acción |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baja Volatilidad (`ATR < 2.2%`, ej. `WMT`/`KO`)** | 41 | 16.1% | **61.0%** | **+0.540 R** | **2.38** | +2.26% |
| **Media Volatilidad (`ATR 2.2%–3.5%`, ej. `BA`/`BAC`)** | 106 | 41.7% | **52.8%** | **+0.337 R** | **1.73** | +1.92% |
| **Alta Volatilidad (`ATR > 3.5%`, ej. `AMD`/`NVDA`)** | 107 | 42.1% | **52.3%** | **+0.267 R** | **1.59** | **+2.97%** |

---

## 3. Prueba 3: Simulación de Monte Carlo (10,000 Universos Alternativos Out-of-Sample)

Tomando únicamente las operaciones **Fuera de Muestra (`2016–2026`)** e incluyendo un coste de fricción real de `0.10%` por operación, simulamos **10,000 años operativos aleatorios**:

| Perfil de Gestión de Capital | Probabilidad de Año Positivo | Retorno Mediano (1 Año) | Peor 5% de los Años (P5) | Mejor 95% de los Años (P95) | Drawdown Mediano | Drawdown Peor 5% (P95) | Prob. de Drawdown > 30% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Conservador (`1.5%` Riesgo / Trade)** | **88.0%** | +8.0% | -3.0% | +20.3% | -3.4% | -7.3% | **0.0%** |
| **Moderado Élite (`3.5%` Riesgo / Trade)** | **87.8%** | +16.0% | -5.5% | +44.0% | -6.5% | -13.7% | **0.0%** |
| **Agresivo Élite (`5.0%` Riesgo / Trade)** | **87.5%** | +21.5% | -7.3% | +60.9% | -8.3% | -17.7% | **0.1%** |
| **Francotirador `10%` (Tope 25% Poder Compra 2x)** | **87.5%** | **+23.8%** | -9.1% | **+69.2%** | **-9.2%** | **-19.8%** | **0.2%** |
| *Francotirador `10%` Sin Tope de Exposición* | *86.2%* | *+42.9%* | *-16.2%* | *+148.5%* | *-16.5%* | *-32.8%* | *8.1%* |
