"""
app.py — Prototipo web interactivo en Streamlit para el Trabajo Final de Agentes Inteligentes.
Tema: Agente Inteligente de Triaje de Tickets de Soporte TI con PLN (Equipo 14).

Ejecución local:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agentes_b1 import AgenteReflejoPalabras
from data_db import (
    ORDEN_CLASES,
    TODOS_SERVICIOS,
    cargar_tickets_desde_sql,
    inicializar_bd_sqlite,
    resumen_eda_sql,
)
from modelos_b2 import entrenar_y_evaluar_modelos, explicar_ticket_texto
from simulador import ejecutar_comparativa_completa

st.set_page_config(
    page_title="Triaje Inteligente TI — Equipo 14",
    page_icon="🎫",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Caché de datos y entrenamiento para mantener la demo rápida e interactiva
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def cargar_datos_y_auditoria():
    auditoria = inicializar_bd_sqlite(forzar=False)
    df = cargar_tickets_desde_sql()
    sev_df, srv_df = resumen_eda_sql()
    return df, auditoria, sev_df, srv_df


@st.cache_resource(show_spinner="Entrenando modelos PLN (5-Fold CV + Test)...")
def obtener_modelos_entrenados(
    max_features: int,
    alpha_nb: float,
    c_rl: float,
    neuronas_mlp: int,
):
    df, _, _, _ = cargar_datos_y_auditoria()
    return entrenar_y_evaluar_modelos(
        df,
        max_features=max_features,
        alpha_nb=alpha_nb,
        c_rl=c_rl,
        neuronas_mlp=neuronas_mlp,
    )


# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------

st.title("🎫 Agente Inteligente de Triaje de Tickets de Soporte TI")
st.caption(
    "Trabajo Final · Agentes Inteligentes · USIL 2026-2 · Equipo 14 — "
    "Comparativa unificada: Base (FIFO) + Bloque 1 (Reflejo, Modelo+Utilidad sobre SQLite) + "
    "Bloque 2 (PLN: TF-IDF con Naive Bayes, Regresión Logística y MLP)"
)

with st.expander("📌 Problema real y objetivo (resumen en 3 líneas)", expanded=False):
    st.markdown(
        """
        - **Quién lo sufre:** Equipos pequeños de Soporte TI / mesas de ayuda con técnicos limitados que reciben avalanchas de tickets diarios.
        - **El dilema:** Atender por orden de llegada (**FIFO**) hace vencer incidentes críticos fuera de SLA (caídas, multas); priorizar solo por palabras como *"urgente"* genera falsas alarmas que saturan a los técnicos.
        - **Métrica unificada:** **Costo total por incumplimiento de SLA (S/)** (menor es mejor) y **% de SLA Críticos cumplidos**, evaluados sobre las mismas corridas para todos los agentes.
        """
    )

# ---------------------------------------------------------------------------
# Barra lateral: Parámetros editables en vivo (para la demo y examen oral)
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Parámetros en vivo")
    st.subheader("1. Entorno de Mesa de Ayuda")
    n_tecnicos = st.slider("Técnicos disponibles en turno", 1, 4, 2, step=1)
    n_tickets_turno = st.slider("Tickets por turno (8 h)", 35, 80, 55, step=5)
    multa_critica = st.slider("Multa SLA Crítico (S/)", 100, 1500, 500, step=50)
    n_corridas = st.slider("Corridas (semillas distintas)", 5, 40, 20, step=5)

    st.divider()
    st.subheader("2. Modelos PLN y Umbral (Bloque 2)")
    umbral_critico = st.slider(
        "Umbral de escalamiento Crítico",
        min_value=0.15,
        max_value=0.85,
        value=0.40,
        step=0.05,
        help="Probabilidad mínima P(Crítica) para escalar inmediatamente un ticket.",
    )
    max_features = st.select_slider(
        "Vocabulario TF-IDF (max_features)",
        options=[300, 600, 900, 1200, 1800],
        value=1200,
    )
    c_rl = st.select_slider(
        "Regularización C (Reg. Logística)",
        options=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
        value=2.0,
    )
    alpha_nb = st.select_slider(
        "Suavizado alpha (Naive Bayes)",
        options=[0.1, 0.3, 0.5, 1.0, 2.0],
        value=0.5,
    )
    neuronas_mlp = st.select_slider(
        "Neuronas capa oculta (MLP)",
        options=[16, 32, 48, 64, 96],
        value=48,
    )

# Cargar datos, entrenar/recuperar modelos y ejecutar simulación comparativa
df_tickets, auditoria, sev_df, srv_df = cargar_datos_y_auditoria()
res_ml = obtener_modelos_entrenados(max_features, alpha_nb, c_rl, neuronas_mlp)
comp = ejecutar_comparativa_completa(
    modelos_pln=res_ml["modelos"],
    n_corridas=n_corridas,
    n_tecnicos=n_tecnicos,
    n_tickets_turno=n_tickets_turno,
    multa_critica=multa_critica,
    umbral_critico=umbral_critico,
)

tabla_comp = comp["tabla"]
mejor_fila = tabla_comp.loc[tabla_comp["costo_medio"].idxmin()]
base_fila = tabla_comp.loc[tabla_comp["id"] == "base_fifo"].iloc[0]

# ---------------------------------------------------------------------------
# Pestañas principales
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🏆 Comparativa Unificada",
        "🧪 Prueba un Ticket en Vivo",
        "📊 Modelos PLN, Validación y EDA",
        "🧠 Arquitectura PEAS y Código",
    ]
)

# ===== TAB 1: COMPARATIVA UNIFICADA =====
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mejor Agente", mejor_fila["Tecnica"].split("—")[-1].strip())
    c2.metric(
        "Costo SLA Mínimo (media)",
        f"S/ {mejor_fila['costo_medio']:,.0f}",
        delta=f"-S/ {mejor_fila['Ahorro vs Base (S/)']:,.0f} vs FIFO",
        delta_color="normal",
    )
    c3.metric(
        "SLA Críticos Cumplidos",
        f"{mejor_fila['SLA Criticos (%)']:.1f} %",
        delta=f"+{mejor_fila['SLA Criticos (%)'] - base_fila['SLA Criticos (%)']:.1f} pp vs FIFO",
    )
    c4.metric(
        "Espera Prom. Críticos",
        f"{mejor_fila['Espera Criticos (min)']:.1f} min",
        delta=f"{mejor_fila['Espera Criticos (min)'] - base_fila['Espera Criticos (min)']:.1f} min vs FIFO",
        delta_color="inverse",
    )

    st.subheader(f"Tabla comparativa ({n_corridas} corridas · {n_tickets_turno} tickets/turno · {n_tecnicos} técnicos)")
    cols_mostrar = [
        "Bloque",
        "Tecnica",
        "Costo SLA S/ (media ± d.e.)",
        "Ahorro vs Base (S/)",
        "SLA Criticos (%)",
        "Espera Criticos (min)",
        "Falsas Escalaciones",
        "Tiempo (ms)",
        "Corridas",
    ]
    st.dataframe(
        tabla_comp[cols_mostrar].style.highlight_min(
            subset=["Espera Criticos (min)"], color="#d9f2e6"
        ).highlight_max(
            subset=["Ahorro vs Base (S/)", "SLA Criticos (%)"], color="#d9f2e6"
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Todas las técnicas se evalúan sobre los mismos turnos y semillas. "
        "Costo SLA = suma de multas por tickets atendidos fuera de su SLA (Crítica: 45 min, Alta: 120 min, Normal: 480 min)."
    )

    col_g1, col_g2 = st.columns(2)
    color_map = {"Base": "#6c757d", "Bloque 1": "#2b6cb0", "Bloque 2": "#1b7f4b"}
    with col_g1:
        fig_costo = px.bar(
            tabla_comp,
            x="costo_medio",
            y="Tecnica",
            color="Bloque",
            orientation="h",
            text=tabla_comp["costo_medio"].map(lambda v: f"S/ {v:,.0f}"),
            color_discrete_map=color_map,
            title="Costo promedio por incumplimiento SLA (menor es mejor)",
            labels={"costo_medio": "Costo SLA promedio (S/)", "Tecnica": ""},
        )
        fig_costo.update_layout(yaxis={"categoryorder": "total descending"}, height=360)
        st.plotly_chart(fig_costo, width="stretch")

    with col_g2:
        fig_sla = px.bar(
            tabla_comp,
            x="SLA Criticos (%)",
            y="Tecnica",
            color="Bloque",
            orientation="h",
            text=tabla_comp["SLA Criticos (%)"].map(lambda v: f"{v:.1f}%"),
            color_discrete_map=color_map,
            title="% de tickets Críticos resueltos dentro de SLA (mayor es mejor)",
            labels={"SLA Criticos (%)": "% SLA Críticos cumplidos", "Tecnica": ""},
        )
        fig_sla.update_layout(
            xaxis_range=[0, 108], yaxis={"categoryorder": "total ascending"}, height=360
        )
        st.plotly_chart(fig_sla, width="stretch")

    st.subheader("🔍 Traza de ejemplo: dónde falla el Reflejo y acierta el Agente PLN (Turno 1)")
    st.dataframe(comp["muestra"], width="stretch", hide_index=True)
    st.caption(
        "Observa cómo tickets Normales con la palabra 'URGENTE' engañan al Agente Reflejo (Bloque 1), "
        "mientras que los modelos PLN distinguen el contenido técnico real."
    )

# ===== TAB 2: PRUEBA UN TICKET EN VIVO =====
with tab2:
    st.subheader("🧪 Simula un ticket en vivo (escribe cualquier caso real o trampa)")
    st.write(
        "Elige un ejemplo rápido o escribe tu propio texto para ver cómo decide el "
        "**Agente Reflejo (Bloque 1)** frente a los **3 modelos PLN (Bloque 2)** y qué palabras influyeron."
    )

    ejemplos = {
        "🎭 Trampa Normal (alarmista)": (
            "URGENTE ayuda por favor error critico no funciona cambiar mi foto de perfil ni poner firma con logo en el correo",
            "Portal de Usuario",
        ),
        "🔥 Crítico Técnico (calmado)": (
            "Reporte tecnico de monitoreo: la pasarela de pagos devuelve timeout 504 en todas las transacciones online desde las 09:15",
            "Pasarela de Pagos",
        ),
        "⚠️ Incidente Alto (operativo)": (
            "Varios analistas de finanzas sufren desconexion intermitente de la VPN corporativa cada 15 minutos al consultar el ERP",
            "Red y VPN",
        ),
        "💬 Consulta Normal (simple)": (
            "Buenas tardes, quisiera solicitar el manual para exportar la lista de asistencia en Excel del ciclo pasado",
            "Aula Virtual",
        ),
    }

    if "texto_live" not in st.session_state:
        st.session_state["texto_live"] = list(ejemplos.values())[0][0]
        st.session_state["servicio_live"] = list(ejemplos.values())[0][1]

    bcols = st.columns(len(ejemplos))
    for col, (etq, (txt_ej, srv_ej)) in zip(bcols, ejemplos.items()):
        if col.button(etq, width="stretch"):
            st.session_state["texto_live"] = txt_ej
            st.session_state["servicio_live"] = srv_ej

    col_in1, col_in2 = st.columns([3, 1])
    with col_in1:
        texto_usuario = st.text_area(
            "Texto del ticket (Asunto + Descripción):",
            key="texto_live",
            height=95,
        )
    with col_in2:
        servicio_usuario = st.selectbox(
            "Servicio reportado:",
            TODOS_SERVICIOS,
            index=TODOS_SERVICIOS.index(st.session_state["servicio_live"]),
        )
        st.info(f"Umbral Crítico activo: **{umbral_critico:.2f}** (editable en la barra lateral)")

    if texto_usuario.strip():
        # Decisión del Agente Reflejo (Bloque 1)
        ag_ref = AgenteReflejoPalabras()
        perc_ref = ag_ref.percibir({"texto_completo": texto_usuario, "minuto_llegada": 0})
        _, dec_ref = ag_ref.decidir(perc_ref)

        # Predicciones + Explicabilidad de los 3 modelos PLN (Bloque 2)
        exp = explicar_ticket_texto(
            texto_usuario, res_ml["modelos"], umbral_critico=umbral_critico
        )

        st.markdown("#### Resultado comparativo en tiempo real")
        r1, r2 = st.columns([1, 2])
        with r1:
            st.markdown("**Bloque 1 — Agente Reflejo (palabras clave)**")
            if dec_ref == "Critica":
                st.error(f"Decisión Reflejo: **{dec_ref}** (detectó palabra alarmista/error)")
            elif dec_ref == "Alta":
                st.warning(f"Decisión Reflejo: **{dec_ref}**")
            else:
                st.success(f"Decisión Reflejo: **{dec_ref}**")
            st.caption(
                "El agente reflejo no entiende contexto: si lee 'urgente' o 'error', escala aunque sea una foto de perfil."
            )

        with r2:
            st.markdown("**Bloque 2 — Clasificadores PLN (TF-IDF)**")
            st.dataframe(exp["predicciones"], width="stretch", hide_index=True)

        # Gráfico de probabilidades + Explicabilidad de palabras
        g_prob, g_xai = st.columns(2)
        with g_prob:
            df_melt = exp["predicciones"].melt(
                id_vars=["Modelo", "Decision"],
                value_vars=["P(Critica)", "P(Alta)", "P(Normal)"],
                var_name="Clase",
                value_name="Probabilidad",
            )
            fig_p = px.bar(
                df_melt,
                x="Modelo",
                y="Probabilidad",
                color="Clase",
                barmode="group",
                color_discrete_map={
                    "P(Critica)": "#c53030",
                    "P(Alta)": "#d69e2e",
                    "P(Normal)": "#2f855a",
                },
                title="Probabilidades predichas por cada modelo PLN",
            )
            fig_p.add_hline(
                y=umbral_critico,
                line_dash="dash",
                line_color="#c53030",
                annotation_text=f"Umbral Crítico ({umbral_critico:.2f})",
            )
            fig_p.update_layout(yaxis_range=[0, 1.05], height=340)
            st.plotly_chart(fig_p, width="stretch")

        with g_xai:
            terminos = exp["terminos_influyentes"]
            if terminos:
                df_t = pd.DataFrame(terminos, columns=["Termino", "Aporte a Critica"])
                df_t["Direccion"] = df_t["Aporte a Critica"].apply(
                    lambda v: "Empuja a Critica" if v >= 0 else "Aleja de Critica"
                )
                fig_xai = px.bar(
                    df_t.sort_values("Aporte a Critica"),
                    x="Aporte a Critica",
                    y="Termino",
                    color="Direccion",
                    orientation="h",
                    color_discrete_map={
                        "Empuja a Critica": "#c53030",
                        "Aleja de Critica": "#2b6cb0",
                    },
                    title="Explicabilidad (XAI): términos TF-IDF más influyentes (Reg. Logística)",
                )
                fig_xai.update_layout(height=340)
                st.plotly_chart(fig_xai, width="stretch")
            else:
                st.info("Escribe palabras relacionadas con soporte TI para ver el aporte de términos TF-IDF.")

# ===== TAB 3: MODELOS PLN, VALIDACIÓN Y EDA =====
with tab3:
    st.subheader(
        f"Evaluación Rigurosa Bloque 2 — Split estratificado 80/20 "
        f"(Train: {res_ml['n_train']} · Test: {res_ml['n_test']}) + 5-Fold CV"
    )
    st.dataframe(
        res_ml["tabla_ml"].drop(columns=["CV_media"]),
        width="stretch",
        hide_index=True,
    )
    st.info(
        "**¿Por qué F1-Macro y Recall Crítica en lugar de solo Accuracy?** "
        "La clase `Critica` es minoritaria (~17%). Un modelo que ignorara los críticos podría tener ~83% de Accuracy "
        "y ser inútil en operación. Además, el `TfidfVectorizer` vive dentro de un `sklearn.Pipeline` para ajustarse solo en `train` "
        "(prevención estricta de *data leakage*)."
    )

    st.subheader("Matrices de Confusión en Test (3 × 3)")
    cm_cols = st.columns(3)
    for col, (nombre_m, cm) in zip(cm_cols, res_ml["matrices_confusion"].items()):
        with col:
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=ORDEN_CLASES,
                    y=ORDEN_CLASES,
                    text=cm,
                    texttemplate="%{text}",
                    colorscale="Blues",
                    showscale=False,
                )
            )
            fig_cm.update_layout(
                title=nombre_m.split("(")[0].strip(),
                xaxis_title="Predicción",
                yaxis_title="Real",
                yaxis_autorange="reversed",
                height=300,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig_cm, width="stretch")

    st.divider()
    st.subheader("🧹 Auditoría de Calidad de Datos (Data Wrangling) y Análisis Exploratorio (EDA en SQLite)")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Filas crudas", auditoria["filas_crudas"])
    a2.metric("Duplicados eliminados", auditoria["duplicados_eliminados"])
    a3.metric("Nulos imputados (canal)", auditoria["nulos_canal_imputados"])
    a4.metric("Filas limpias en SQLite", auditoria["filas_limpias"])

    e1, e2 = st.columns(2)
    with e1:
        st.markdown("**Distribución de clases (consulta SQL `GROUP BY severidad`)**")
        fig_sev = px.bar(
            sev_df,
            x="severidad",
            y="cantidad",
            color="severidad",
            text="cantidad",
            color_discrete_map={"Critica": "#c53030", "Alta": "#d69e2e", "Normal": "#2f855a"},
            labels={"severidad": "Severidad", "cantidad": "Tickets históricos"},
        )
        fig_sev.update_layout(showlegend=False, height=310)
        st.plotly_chart(fig_sev, width="stretch")

    with e2:
        st.markdown("**Tickets por servicio (consulta SQL `GROUP BY servicio`)**")
        srv_melt = srv_df.melt(
            id_vars=["servicio"],
            value_vars=["criticos", "altos", "normales"],
            var_name="Severidad",
            value_name="Cantidad",
        )
        fig_srv = px.bar(
            srv_melt,
            x="Cantidad",
            y="servicio",
            color="Severidad",
            orientation="h",
            color_discrete_map={"criticos": "#c53030", "altos": "#d69e2e", "normales": "#2f855a"},
        )
        fig_srv.update_layout(yaxis={"categoryorder": "total ascending"}, height=310)
        st.plotly_chart(fig_srv, width="stretch")

# ===== TAB 4: ARQUITECTURA PEAS Y MAPA DE CÓDIGO =====
with tab4:
    st.subheader("Especificación PEAS / REAS del Agente")
    peas_df = pd.DataFrame(
        [
            ("P — Medida de desempeño", "Minimizar Costo total por incumplimiento de SLA (S/) y maximizar % de SLA Críticos cumplidos; en ML: F1-Macro y Recall Crítico."),
            ("E — Entorno", "Mesa de ayuda TI en SQLite con llegadas estocásticas, ráfagas de incidentes masivos y técnicos limitados (parcialmente observable, estocástico, secuencial, dinámico)."),
            ("A — Actuadores", "Asignar puntaje de prioridad en la cola de atención y registrar auditoría de decisiones en SQLite (SQL INSERT / TELL)."),
            ("S — Sensores", "Texto del ticket (asunto + descripción), servicio reportado, minuto de llegada, tiempo estimado y memoria deslizante de ráfagas (últimos 30 min)."),
        ],
        columns=["Componente PEAS", "Definición en este proyecto"],
    )
    st.table(peas_df)

    st.subheader("🗺️ Arquitectura y Mapa de Módulos")
    mapa_df = pd.DataFrame(
        [
            ("data_db.py", "Datos y SQLite", "Genera corpus reproducible, ejecuta limpiar_datos() (duplicados/nulos antes del split), crea soporte_ti.db y provee consultas SQL (SELECT / GROUP BY / INSERT)."),
            ("agentes_b1.py", "Agentes Bloque 1", "Define AgenteBaseFIFO (modo base), AgenteReflejoPalabras (IF-THEN sobre texto) y AgenteModeloUtilidad (memoria de ráfagas 30 min + utilidad WSPT). Métodos percibir() y decidir()."),
            ("modelos_b2.py", "Modelos PLN (Bloque 2)", "Pipelines sin data leakage (TF-IDF + Naive Bayes, Regresión Logística y MLP), 5-Fold CV, matrices de confusión, AgenteUtilidadPLN y explicar_ticket_texto()."),
            ("simulador.py", "Motor de Simulación", "Simula turnos de mesa de ayuda (simular_turno) donde el agente ACTÚA despachando tickets a los técnicos disponibles y mide costo SLA en N corridas."),
            ("app.py", "Interfaz Web", "Aplicación pública en Streamlit con parámetros en vivo, tabla comparativa, prueba de tickets en tiempo real y visualizaciones Plotly."),
        ],
        columns=["Archivo", "Capa del sistema", "Responsabilidad exacta"],
    )
    st.table(mapa_df)
