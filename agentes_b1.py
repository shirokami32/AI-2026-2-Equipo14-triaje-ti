"""
agentes_b1.py — Modo Base y Agentes del Bloque 1 (Semanas 1, 2, 5 y 6).

Todos los agentes siguen la misma interfaz explícita:
    percepcion = agente.percibir(ticket)
    prioridad, etiqueta_est = agente.decidir(percepcion)
    # Mayor prioridad = se atiende antes cuando se libera un técnico (ACTUAR en simulador.py).
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from typing import Any

from data_db import SERVICIOS_CRITICOS

# Palabras clave que usa el Agente Reflejo (regla simple sin contexto ni memoria)
PALABRAS_CRITICAS = (
    "urgente",
    "emergencia",
    "critico",
    "critica",
    "caido",
    "caida",
    "bloqueado",
    "bloqueada",
    "error",
    "ayuda",
    "no funciona",
)

PALABRAS_ALTAS = (
    "lento",
    "lentitud",
    "desconexion",
    "retraso",
    "permisos",
    "impresora",
    "vpn",
    "factura",
    "prioridad",
)


def _normalizar(texto: str) -> str:
    """Normaliza minúsculas y tildes básicas para reglas léxicas."""
    t = texto.lower()
    for a, b in (("á", "a"), ("é", "e"), ("í", "i"), ("ó", "o"), ("ú", "u")):
        t = t.replace(a, b)
    return re.sub(r"\s+", " ", t)


class AgenteBase:
    """Clase base que define el ciclo PERCIBIR -> DECIDIR -> ACTUAR (Semana 2)."""

    id_agente: str = "base"
    nombre: str = "Base"
    bloque: str = "Base"

    def reiniciar(self) -> None:
        """Reinicia la memoria interna entre corridas de simulación."""
        pass

    def percibir(self, ticket: dict[str, Any]) -> dict[str, Any]:
        """PERCIBIR: extrae las señales visibles del ticket actual."""
        return ticket

    def decidir(self, percepcion: dict[str, Any]) -> tuple[float, str]:
        """DECIDIR: devuelve (puntaje_prioridad, severidad_estimada)."""
        raise NotImplementedError


class AgenteBaseFIFO(AgenteBase):
    """
    Modo Base (regla de una línea): orden estricto de llegada (First-In, First-Out).
    Representa una mesa de ayuda sin ningún sistema de triaje.
    """

    id_agente = "base_fifo"
    nombre = "Base — FIFO (orden de llegada)"
    bloque = "Base"

    def decidir(self, percepcion: dict[str, Any]) -> tuple[float, str]:
        # Negativo del minuto de llegada: el que llegó antes tiene mayor prioridad
        return -float(percepcion["minuto_llegada"]), "Normal"


class AgenteReflejoPalabras(AgenteBase):
    """
    Bloque 1 — Técnica 1: Agente Reactivo Simple / Reglas Lógicas (Semanas 2 y 5).
    Solo percibe el texto del ticket actual y aplica reglas IF-THEN por palabras clave.
    Debilidad real: cae en falsas alarmas ('¡URGENTE! cambiar foto') y omite fallos
    graves redactados en tono técnico sin la palabra 'urgente'.
    """

    id_agente = "b1_reflejo"
    nombre = "Bloque 1 — Reflejo (palabras clave)"
    bloque = "Bloque 1"

    def percibir(self, ticket: dict[str, Any]) -> dict[str, Any]:
        # PERCIBIR: solo lee el texto actual (sin memoria ni historial de servicios)
        return {
            "texto_norm": _normalizar(ticket["texto_completo"]),
            "minuto_llegada": ticket["minuto_llegada"],
        }

    def decidir(self, percepcion: dict[str, Any]) -> tuple[float, str]:
        # DECIDIR: regla IF-THEN directa sobre palabras clave
        txt = percepcion["texto_norm"]
        hits_crit = sum(1 for p in PALABRAS_CRITICAS if p in txt)
        hits_alta = sum(1 for p in PALABRAS_ALTAS if p in txt)

        if hits_crit >= 1:
            return 300.0 + 10.0 * hits_crit - 0.001 * percepcion["minuto_llegada"], "Critica"
        if hits_alta >= 1:
            return 150.0 + 10.0 * hits_alta - 0.001 * percepcion["minuto_llegada"], "Alta"
        return 20.0 - 0.001 * percepcion["minuto_llegada"], "Normal"


class AgenteModeloUtilidad(AgenteBase):
    """
    Bloque 1 — Técnica 2: Agente Basado en Modelo + Utilidad (Semanas 2 y 6).
    - Modelo interno (memoria): lleva un contador deslizante de tickets por servicio en
      los últimos 30 minutos para detectar ráfagas / caídas masivas.
    - Utilidad: estima la penalización esperada ponderando criticidad del servicio,
      ráfaga activa y tiempo de resolución estimado (regla WSPT).
    """

    id_agente = "b1_modelo_utilidad"
    nombre = "Bloque 1 — Modelo + Utilidad (SQLite)"
    bloque = "Bloque 1"

    def __init__(self, multa_critica: float = 500.0, multa_alta: float = 150.0, multa_normal: float = 20.0):
        self.multa_critica = float(multa_critica)
        self.multa_alta = float(multa_alta)
        self.multa_normal = float(multa_normal)
        self.memoria_servicios: dict[str, deque[int]] = defaultdict(deque)

    def reiniciar(self) -> None:
        self.memoria_servicios = defaultdict(deque)

    def percibir(self, ticket: dict[str, Any]) -> dict[str, Any]:
        # PERCIBIR + ACTUALIZAR-ESTADO (ventana de 30 min por servicio)
        serv = ticket["servicio"]
        t_actual = int(ticket["minuto_llegada"])
        cola = self.memoria_servicios[serv]
        while cola and (t_actual - cola[0]) > 30:
            cola.popleft()
        cola.append(t_actual)

        return {
            "servicio": serv,
            "es_servicio_critico": serv in SERVICIOS_CRITICOS,
            "rafaga_30min": len(cola),
            "texto_norm": _normalizar(ticket["texto_completo"]),
            "tiempo_est": max(5.0, float(ticket.get("tiempo_resolucion_min", 15))),
            "minuto_llegada": t_actual,
        }

    def decidir(self, percepcion: dict[str, Any]) -> tuple[float, str]:
        # DECIDIR: función de utilidad esperada sobre el estado interno (pesos manuales)
        txt = percepcion["texto_norm"]
        rafaga = percepcion["rafaga_30min"]
        es_crit = percepcion["es_servicio_critico"]

        # Señales heurísticas manuales (en Bloque 2 se reemplazan por probabilidades PLN)
        tiene_termino_tecnico = any(
            w in txt for w in ("500", "502", "503", "504", "timeout", "deadlock", "ransomware", "servidor", "produccion")
        )
        tiene_palabra_alta = any(w in txt for w in PALABRAS_ALTAS)

        if rafaga >= 2 and es_crit:
            # Incidente masivo detectado gracias a la memoria interna
            p_crit, p_alta, p_norm = 0.85, 0.12, 0.03
            est = "Critica"
        elif es_crit and tiene_termino_tecnico:
            p_crit, p_alta, p_norm = 0.72, 0.20, 0.08
            est = "Critica"
        elif es_crit or tiene_palabra_alta:
            p_crit, p_alta, p_norm = 0.22, 0.55, 0.23
            est = "Alta"
        else:
            p_crit, p_alta, p_norm = 0.05, 0.20, 0.75
            est = "Normal"

        costo_esperado = (
            p_crit * self.multa_critica
            + p_alta * self.multa_alta
            + p_norm * self.multa_normal
        )
        # Utilidad WSPT: mayor costo esperado por minuto de técnico invertido
        utilidad = (costo_esperado / percepcion["tiempo_est"]) - 0.001 * percepcion["minuto_llegada"]
        return float(utilidad), est
