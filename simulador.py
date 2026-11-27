"""
simulador.py — Motor de simulación discreta de la Mesa de Ayuda TI.

Evalúa TODOS los agentes (Base FIFO, Bloque 1 y Bloque 2) exactamente sobre
los mismos flujos de tickets a través de múltiples semillas/corridas,
midiendo las mismas métricas de negocio y cómputo.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from agentes_b1 import (
    AgenteBase,
    AgenteBaseFIFO,
    AgenteModeloUtilidad,
    AgenteReflejoPalabras,
)
from data_db import generar_flujo_turno, registrar_decisiones_sql
from modelos_b2 import AgenteUtilidadPLN


def simular_turno(
    agente: AgenteBase,
    flujo: list[dict[str, Any]],
    n_tecnicos: int = 2,
    multa_critica: float = 500.0,
    multa_alta: float = 150.0,
    multa_normal: float = 20.0,
    guardar_traza: bool = False,
) -> dict[str, Any]:
    """
    Simula un turno de soporte TI con `n_tecnicos` técnicos en paralelo.
    Cada vez que llega un ticket, el agente ejecuta PERCIBIR -> DECIDIR;
    cuando un técnico queda libre, ACTÚA tomando el ticket con mayor prioridad en cola.
    """
    agente.reiniciar()
    multas_map = {
        "Critica": float(multa_critica),
        "Alta": float(multa_alta),
        "Normal": float(multa_normal),
    }

    t_ini_cpu = time.perf_counter()

    # Pre-cálculo por lotes opcional para agentes PLN (mide inferencia real dentro del cronómetro)
    if isinstance(agente, AgenteUtilidadPLN):
        agente.precalcular_lote([tk["texto_completo"] for tk in flujo])

    # Estado del simulador: tiempos en que cada técnico queda disponible
    tecnicos_libres = [0.0] * max(1, int(n_tecnicos))
    cola: list[dict[str, Any]] = []
    idx = 0
    n = len(flujo)

    costo_sla_total = 0.0
    crit_total = 0
    crit_a_tiempo = 0
    esperas_crit: list[float] = []
    falsas_escalaciones = 0
    traza: list[dict[str, Any]] = []

    def _despachar_hasta(tiempo_limite: float) -> None:
        nonlocal costo_sla_total, crit_total, crit_a_tiempo, falsas_escalaciones
        while cola:
            idx_tec = int(np.argmin(tecnicos_libres))
            t_libre = tecnicos_libres[idx_tec]
            if t_libre > tiempo_limite:
                break
            # Elegir el ticket disponible con mayor prioridad (ACTUAR)
            cola.sort(key=lambda item: item["prioridad"], reverse=True)
            item = cola.pop(0)
            tk = item["ticket"]

            t_inicio = max(t_libre, float(tk["minuto_llegada"]))
            t_espera = t_inicio - float(tk["minuto_llegada"])
            t_fin = t_inicio + float(tk["tiempo_resolucion_min"])
            tecnicos_libres[idx_tec] = t_fin

            tiempo_respuesta_total = t_fin - float(tk["minuto_llegada"])
            cumplio = tiempo_respuesta_total <= float(tk["sla_min"])
            if not cumplio:
                costo_sla_total += multas_map[tk["severidad"]]

            if tk["severidad"] == "Critica":
                crit_total += 1
                esperas_crit.append(t_espera)
                if cumplio:
                    crit_a_tiempo += 1

            if tk["severidad"] == "Normal" and item["est"] == "Critica":
                falsas_escalaciones += 1

            if guardar_traza:
                traza.append(
                    {
                        "ticket_id": tk["ticket_id"],
                        "minuto": tk["minuto_llegada"],
                        "servicio": tk["servicio"],
                        "asunto": tk["asunto"],
                        "severidad_real": tk["severidad"],
                        "severidad_est": item["est"],
                        "prioridad": round(item["prioridad"], 2),
                        "espera_min": round(t_espera, 1),
                        "cumplio_sla": cumplio,
                    }
                )

    while idx < n:
        tk = flujo[idx]
        t_llegada = float(tk["minuto_llegada"])
        # Procesar tickets pendientes que pudieron iniciarse antes de esta llegada
        _despachar_hasta(t_llegada)

        # PERCIBIR -> DECIDIR
        percepcion = agente.percibir(tk)
        prioridad, est = agente.decidir(percepcion)
        cola.append({"ticket": tk, "prioridad": prioridad, "est": est})
        idx += 1

    # Vaciar el resto de la cola al final del turno
    _despachar_hasta(float("inf"))
    elapsed_ms = (time.perf_counter() - t_ini_cpu) * 1000.0

    pct_crit_ok = (100.0 * crit_a_tiempo / crit_total) if crit_total > 0 else 100.0
    espera_crit_prom = float(np.mean(esperas_crit)) if esperas_crit else 0.0

    return {
        "costo_sla": costo_sla_total,
        "pct_crit_sla": pct_crit_ok,
        "espera_crit_min": espera_crit_prom,
        "falsas_escalaciones": falsas_escalaciones,
        "ms": elapsed_ms,
        "traza": traza,
    }


def ejecutar_comparativa_completa(
    modelos_pln: dict[str, Any],
    n_corridas: int = 20,
    n_tecnicos: int = 2,
    n_tickets_turno: int = 55,
    multa_critica: float = 500.0,
    umbral_critico: float = 0.40,
) -> dict[str, Any]:
    """
    Ejecuta la comparativa unificada de los 6 agentes (Base + 2 Bloque 1 + 3 Bloque 2)
    sobre `n_corridas` turnos idénticos (semillas 100..100+n_corridas).
    """
    agentes: list[AgenteBase] = [
        AgenteBaseFIFO(),
        AgenteReflejoPalabras(),
        AgenteModeloUtilidad(multa_critica=multa_critica),
        AgenteUtilidadPLN(
            id_agente="b2_nb",
            nombre="Bloque 2 — Utilidad + PLN (Naive Bayes)",
            pipeline_pln=modelos_pln["Naive Bayes (TF-IDF + NB)"],
            multa_critica=multa_critica,
            umbral_critico=umbral_critico,
        ),
        AgenteUtilidadPLN(
            id_agente="b2_rl",
            nombre="Bloque 2 — Utilidad + PLN (Regresion Logistica)",
            pipeline_pln=modelos_pln["Regresion Logistica (TF-IDF + RL)"],
            multa_critica=multa_critica,
            umbral_critico=umbral_critico,
        ),
        AgenteUtilidadPLN(
            id_agente="b2_mlp",
            nombre="Bloque 2 — Utilidad + PLN (Red Neuronal MLP)",
            pipeline_pln=modelos_pln["Red Neuronal MLP (TF-IDF + MLP)"],
            multa_critica=multa_critica,
            umbral_critico=umbral_critico,
        ),
    ]

    acum: dict[str, dict[str, Any]] = {
        ag.id_agente: {
            "Bloque": ag.bloque,
            "Tecnica": ag.nombre,
            "costos": [],
            "pct_crit": [],
            "espera_crit": [],
            "falsas": [],
            "ms": [],
        }
        for ag in agentes
    }

    trazas_corrida_0: dict[str, list[dict[str, Any]]] = {}
    flujo_muestra: list[dict[str, Any]] = []

    for s in range(int(n_corridas)):
        flujo = generar_flujo_turno(seed=100 + s, n_tickets=int(n_tickets_turno))
        if s == 0:
            flujo_muestra = flujo
        for ag in agentes:
            res = simular_turno(
                ag,
                flujo,
                n_tecnicos=n_tecnicos,
                multa_critica=multa_critica,
                guardar_traza=(s == 0),
            )
            bucket = acum[ag.id_agente]
            bucket["costos"].append(res["costo_sla"])
            bucket["pct_crit"].append(res["pct_crit_sla"])
            bucket["espera_crit"].append(res["espera_crit_min"])
            bucket["falsas"].append(res["falsas_escalaciones"])
            bucket["ms"].append(res["ms"])
            if s == 0:
                trazas_corrida_0[ag.id_agente] = res["traza"]

    costo_base_medio = float(np.mean(acum["base_fifo"]["costos"]))

    filas = []
    for ag in agentes:
        b = acum[ag.id_agente]
        media_c = float(np.mean(b["costos"]))
        sd_c = float(np.std(b["costos"]))
        ahorro = costo_base_medio - media_c
        filas.append(
            {
                "id": ag.id_agente,
                "Bloque": b["Bloque"],
                "Tecnica": b["Tecnica"],
                "Costo SLA S/ (media ± d.e.)": f"{media_c:,.0f} ± {sd_c:,.0f}",
                "costo_medio": media_c,
                "Ahorro vs Base (S/)": round(ahorro, 0),
                "SLA Criticos (%)": round(float(np.mean(b["pct_crit"])), 1),
                "Espera Criticos (min)": round(float(np.mean(b["espera_crit"])), 1),
                "Falsas Escalaciones": round(float(np.mean(b["falsas"])), 1),
                "Tiempo (ms)": round(float(np.mean(b["ms"])), 2),
                "Corridas": int(n_corridas),
            }
        )

    tabla = pd.DataFrame(filas)

    # Registrar auditoría de decisiones de la corrida 0 en SQLite (TELL - Semana 6)
    logs_sql = []
    for ag_id in ("b1_reflejo", "b1_modelo_utilidad", "b2_rl"):
        for row in trazas_corrida_0.get(ag_id, [])[:25]:
            logs_sql.append(
                (
                    ag_id,
                    int(row["ticket_id"]),
                    str(row["servicio"]),
                    str(row["severidad_real"]),
                    float(row["prioridad"]),
                    1 if row["cumplio_sla"] else 0,
                )
            )
    if logs_sql:
        registrar_decisiones_sql(logs_sql)

    # Construir tabla comparativa ticket por ticket (muestra del turno 1)
    mapa_traza = {
        ag_id: {r["ticket_id"]: r for r in rows}
        for ag_id, rows in trazas_corrida_0.items()
    }
    muestra_filas = []
    for tk in flujo_muestra:
        tid = tk["ticket_id"]
        muestra_filas.append(
            {
                "Min": tk["minuto_llegada"],
                "Servicio": tk["servicio"],
                "Asunto": tk["asunto"],
                "Real": tk["severidad"],
                "Reflejo (B1)": mapa_traza["b1_reflejo"][tid]["severidad_est"],
                "Modelo+Util (B1)": mapa_traza["b1_modelo_utilidad"][tid]["severidad_est"],
                "PLN Reg.Log (B2)": mapa_traza["b2_rl"][tid]["severidad_est"],
                "Espera FIFO (m)": mapa_traza["base_fifo"][tid]["espera_min"],
                "Espera PLN (m)": mapa_traza["b2_rl"][tid]["espera_min"],
            }
        )
    df_muestra = pd.DataFrame(muestra_filas)
    # Seleccionar casos ilustrativos: 6 críticos + 4 trampas normales donde Reflejo falló + 2 normales correctos
    crit_rows = df_muestra[df_muestra["Real"] == "Critica"].head(6)
    trampas = df_muestra[(df_muestra["Real"] == "Normal") & (df_muestra["Reflejo (B1)"] == "Critica")].head(4)
    norm_ok = df_muestra[(df_muestra["Real"] == "Normal") & (df_muestra["Reflejo (B1)"] != "Critica")].head(2)
    df_muestra_filtrada = pd.concat([crit_rows, trampas, norm_ok]).sort_values("Min").reset_index(drop=True)

    return {
        "tabla": tabla,
        "muestra": df_muestra_filtrada,
    }
