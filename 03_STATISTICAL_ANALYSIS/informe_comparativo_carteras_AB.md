# INFORME ESTADÍSTICO Y BACKTEST DE CARTERAS A vs B (20 AÑOS: 2004–2026)
**Objetivo:** Determinar empíricamente si conviene operar **más acciones con parámetros estándar y menor riesgo por operación (Cartera A: 1.5% de riesgo)** o **filtrar únicamente la élite con parámetros ultra-estrictos y concentrar hasta el 10% de riesgo por operación en un máximo de 10 empresas (Cartera B: Modo Francotirador)**.

---

## 1. Descubrimiento de los 6 Parámetros Estrictos (Filtro Élite - Cartera B)

Al auditar los **6,806 eventos causales de Fase 2 (Re-Test Wyckoff)** en las 1,000 acciones del Russell 1000 durante los últimos 20 años bajo la regla exacta de gestión activa (`TP1 = +1.5R` cerrando el 50% y subiendo el Stop a Break-Even, `TP2 = +3.0R` para el 50% restante, y salida máxima a los 40 días), aislamos las **6 variables estructurales** que separan una absorción institucional verdadera de una pausa antes de seguir cayendo:

| # | Variable Cuantitativa | Filtro Estándar (Cartera A) | Filtro Estricto Élite (Cartera B) | Fundamento Institucional (Por qué funciona) |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Descuento Estructural (`drop_52w`)** | Cualquier caída previa (`-10%` en 20d) | **`<= -20.0%` desde el máximo de 52 semanas** | Filtra correcciones superficiales en techos; exige que la acción ya haya purgado al menos un 20% de descuento estructural. |
| **2** | **Automatic Rally Previo (`rally_before_test`)** | Sin mínimo exigido | **`>= +6.0%` de rebote tras el clímax** | Demuestra que en el día del clímax entró dinero institucional real capaz de impulsar el precio un +6% o más antes de volver a testear el suelo. |
| **3** | **Secado de Volumen (`dry_ratio`)** | `<= 50%` del volumen clímax | **`15% a 38%` del volumen clímax** | Si el volumen supera el 38%, aún hay oferta activa presionando. Si es menor al 15%, suele tratarse de valores ilíquidos o sin interés comprador. |
| **4** | **Cierre sobre el Suelo (`dist_floor`)** | `-3.5% a +4.8%` | **`0.0% a +4.5%` (Cierre >= Suelo $L_0$)** | Prohibido comprar si el cierre del Re-Test termina por debajo del mínimo del clímax. Exige recuperación confirmada al cierre (Spring exitoso o Higher Low). |
| **5** | **Límite de Sacudida (`undercut_pct`)** | Hasta `-8.0%` al cierre | **`>= -6.0%` intradía** | El mínimo intradía entre el clímax y el test jamás pudo perforar más de un -6% el suelo original (evita estructuras rotas). |
| **6** | **Divergencia Alcista RSI (`rsi_div`)** | Sin filtro de momento | **`RSI_Test - RSI_Clímax >= +3.0 pts`** | Al volver al mismo nivel de precio que en el clímax, el RSI de 14 días debe estar al menos 3 puntos más alto, confirmando agotamiento vendedor. |

---

## 2. Comparativa Estadística por Operación Individual (2004–2026)

| Métrica por Señal | Cartera A (Filtro Estándar) | Cartera B (6 Reglas Estrictas Élite) | Mejora Relativa |
| :--- | :---: | :---: | :---: |
| **Total de Eventos (20 años)** | 6,806 (~309 / año) | **799 (~36 / año, ~3 al mes)** | Filtra el **88.3%** del ruido |
| **Probabilidad de Tocar TP1 (+1.5R)** | 41.2% | **44.8%** | **+3.6 pts** |
| **Probabilidad de Tocar TP2 (+3.0R)** | 24.4% | **27.9%** | **+3.5 pts** |
| **Win Rate Neto (Operaciones > 0R)** | 47.8% | **50.7%** | **+2.9 pts** |
| **Tasa de Stop Loss Directo (-1.0R)** | 48.5% | **45.6%** | **-2.9 pts menos fallos** |
| **Esperanza Matemática por Trade ($E[R]$)** | **+0.141 R** | **+0.232 R** | **+64.5% más ganancia por unidad de riesgo** |
| **Profit Factor** | **1.26** | **1.46** | **+15.9% más eficiencia** |
| **Retorno Promedio por Acción** | +0.96% | **+1.84%** | **+91.7% (casi el doble por tiro)** |

---

## 3. Simulación de Cartera Compuesta ($10,000 Iniciales, Apalancamiento Máx 2.0x)

¿Qué ocurre cuando simulamos día por día desde 2004 hasta 2026 una cuenta de **$10,000 USD** con apalancamiento máximo de **2.0x** bajo distintos niveles de riesgo por operación?

| Estrategia y Dimensionamiento de Riesgo | Nº Trades Ejecutados | Win Rate Real | Capital Final ($10k iniciales) | Retorno Total | CAGR (Anualizado) | Máximo Drawdown | Ratio Calmar |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cartera A (Estándar - 1.5% Riesgo, ~11 pos)** | 2,198 | 45.9% | **$59,507** | +495.1% | 8.44% | -57.11% | 0.15 |
| *Cartera A (Estándar - 5.0% Riesgo)* | 1,648 | 46.1% | *$42,800* | +328.0% | 6.84% | *-74.51%* | 0.09 |
| *Cartera A (Estándar - 10.0% Riesgo)* | 1,357 | 46.9% | *$53,861* | +438.6% | 7.95% | *-80.99%* | 0.10 |
| **Cartera B (Élite Estricta - 1.5% Riesgo)** | 687 | 49.5% | **$59,088** | +490.9% | 8.41% | **-32.98%** | **0.25** |
| **Cartera B (Élite Estricta - 5.0% Riesgo)** | 561 | 49.4% | **$78,340** | +683.4% | 9.81% | -54.73% | 0.18 |
| **Cartera B (Élite Estricta - 10.0% Riesgo, Top 10 Concentrada)** | 510 | 48.7% | **$63,975 – $90,433** | **+539% a +804%** | **8.80% – 10.53%** | **-53.83%** | **0.16 – 0.20** |

### Conclusiones Clave del Experimento A vs B:
1. **Jamás se debe arriesgar un 10% por operación con parámetros laxos (Cartera A):** Cuando subimos el riesgo al 5% o 10% en la Cartera A sin endurecer el filtro, el *volatility drag* (arrastre por volatilidad en rachas perdedoras) destruye la cuenta, hundiendo el Drawdown al **-80.99%** y ganando menos dinero que arriesgando el 1.5%.
2. **Con los 6 Parámetros Estrictos (Cartera B), menos es mucho más:** Operando únicamente **1 de cada 3 señales** respecto a la Cartera A:
   - Al mismo **1.5% de riesgo**, la Cartera B gana prácticamente lo mismo (**$59,088**) pero **reduce el Drawdown máximo a la mitad (-32.98% vs -57.11%)** y estando invertida mucho menos tiempo.
   - Al concentrar el capital en las mejores oportunidades (**5% a 10% de riesgo por operación, con tope de exposición del 25%–30% del poder de compra 2x por acción, máximo 10 posiciones**), la Cartera B supera ampliamente a la Cartera A en rentabilidad total (**$63,975 a $90,433**) manteniendo incluso un Drawdown ligeramente inferior al de la Cartera A estándar (**-53.8% vs -57.1%**).
