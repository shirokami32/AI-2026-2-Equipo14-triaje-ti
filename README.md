# Agente Inteligente de Triaje de Tickets de Soporte TI con PLN — Equipo 14

**Problema y quién lo sufre.** Los equipos pequeños de Soporte TI (mesas de ayuda universitarias o de pymes con pocos técnicos por turno) reciben avalanchas de tickets diarios. Si atienden por orden de llegada, incidentes críticos (caídas de pagos, base de datos o aula virtual) vencen su SLA y generan pérdidas operativas; pero si escalan cualquier mensaje con palabras como *"urgente"*, las falsas alarmas saturan a los técnicos.

**Modo base.** Cola **FIFO** (orden estricto de llegada, sin priorización ni análisis del contenido).

**Técnicas comparadas.**
- **Parte 1 (Bloque 1):** (1) **Agente Reflejo** con reglas IF-THEN por palabras clave; (2) **Agente Basado en Modelo + Utilidad sobre SQLite**, con memoria deslizante de 30 min por servicio para detectar ráfagas y utilidad WSPT ($E[\text{Multa}] / \text{tiempo}$).
- **Parte 2 (Bloque 2):** Pipeline de **PLN sin *data leakage*** (`TfidfVectorizer` ajustado solo en `train`, split estratificado 80/20 y validación cruzada 5-Fold) comparando **Naive Bayes (`MultinomialNB`)**, **Regresión Logística** y **Red Neuronal MLP (`MLPClassifier`)**, cuyas probabilidades $P(\text{Crítica}), P(\text{Alta}), P(\text{Normal})$ y umbral ajustable en vivo alimentan al **Agente de Utilidad + PLN**.

| Técnica | Costo SLA S/ (media ± d.e.) | SLA Críticos (%) | F1-Macro (Test) | Tiempo / turno | Corridas |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Base — FIFO (orden de llegada)** | 3,178 ± 1,442 | 34.9 % | — | 0.22 ms | 20 |
| **Bloque 1 — Reflejo (palabras clave)** | 2,352 ± 921 | 49.3 % | — | 0.69 ms | 20 |
| **Bloque 1 — Modelo + Utilidad (SQLite)** | 1,588 ± 909 | 70.3 % | — | 0.65 ms | 20 |
| **Bloque 2 — Utilidad + PLN (Naive Bayes)** | **475 ± 585** | **93.4 %** | 0.959 | 1.85 ms | 20 |
| **Bloque 2 — Utilidad + PLN (Regresión Logística)** | 588 ± 762 | 92.1 % | 0.959 | 1.66 ms | 20 |
| **Bloque 2 — Utilidad + PLN (Red Neuronal MLP)** | 550 ± 669 | 91.6 % | 0.950 | 1.69 ms | 20 |

*Métrica principal:* Costo promedio por incumplimiento de SLA en S/ (menor es mejor; Crítica: 45 min / S/ 500, Alta: 120 min / S/ 150, Normal: 480 min / S/ 20). Los datos son sintéticos reproducibles en SQLite (`data/soporte_ti.db`, 1,357 tickets limpios tras Data Wrangling) para evitar exponer datos personales (PII) reales.

**Cómo ejecutarlo.**
- **Enlace público (Streamlit Community Cloud):** `https://TU-USUARIO-triaje-ti.streamlit.app` *(actualizar tras publicar)*
- **Ejecución local:**
```bash
pip install -r requirements.txt
streamlit run app.py
```

**Uso de IA.** Se utilizó IA generativa (Antigravity / Gemini) como asistente para estructurar los módulos iniciales (`data_db.py`, `agentes_b1.py`, `modelos_b2.py`, `simulador.py` y `app.py`) y generar el banco léxico de tickets en español. Validé, revisé y ajusté manualmente los parámetros de SLA/resolución, las trampas lingüísticas entre clases, la prevención de *data leakage* mediante `sklearn.pipeline.Pipeline`, los controles interactivos en vivo y la interpretación de métricas y resultados.

**Roles.**
- **[Coloca aquí tu Apellido, Nombre]** *(trabajo individual — Equipo 14)*: diseño PEAS, base SQLite y Data Wrangling (`data_db.py`), agentes Bloque 1 (`agentes_b1.py`), modelos PLN Bloque 2 (`modelos_b2.py`), simulador (`simulador.py`), interfaz Streamlit (`app.py`) y despliegue en Streamlit Community Cloud. *(Añadir enlace al historial de commits tras subir a GitHub: `https://github.com/TU-USUARIO/AI-2026-2-Equipo14-triaje-ti/commits/main`)*
