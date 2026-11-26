"""
data_db.py — Generación reproducible, limpieza (Data Wrangling) y base SQLite
para el sistema de Triaje Inteligente de Tickets de Soporte TI.

Cubre:
- Semana 6: Modelado relacional y consultas SQL sobre SQLite (SELECT, GROUP BY, INSERT).
- Semana 7: Data Wrangling con pandas (auditoría de calidad, nulos, duplicados, limpieza).
- Semana 8: EDA y distribución de clases desbalanceadas (~15% Crítica, ~30% Alta, ~55% Normal).
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "soporte_ti.db"

# Configuración de SLA por severidad real (minutos límite y multa por defecto en S/)
# En soporte TI (ITIL), un ticket Crítico debe resolverse en <= 45 min (trabajo típico: 12-24 min).
SLA_CONFIG: dict[str, dict[str, int]] = {
    "Critica": {"sla_min": 45, "multa_default": 500, "resolucion_min": 12, "resolucion_max": 24},
    "Alta": {"sla_min": 120, "multa_default": 150, "resolucion_min": 14, "resolucion_max": 26},
    "Normal": {"sla_min": 480, "multa_default": 20, "resolucion_min": 8, "resolucion_max": 18},
}

ORDEN_CLASES = ["Critica", "Alta", "Normal"]

SERVICIOS_CRITICOS = {"Pasarela de Pagos", "Base de Datos", "Aula Virtual", "Servidor Web"}
TODOS_SERVICIOS = [
    "Pasarela de Pagos",
    "Base de Datos",
    "Aula Virtual",
    "Servidor Web",
    "Red y VPN",
    "Correo Corporativo",
    "ERP / Facturacion",
    "Accesos y Cuentas",
    "Hardware y Perifericos",
    "Portal de Usuario",
]

CANALES = ["Web", "Correo", "Chat", "Telefono"]

# ---------------------------------------------------------------------------
# Generador composicional realista en español:
# Produce miles de tickets distintos con:
# 1) Trampas alarmistas en tickets Normal ("URGENTE", "error", "ayuda").
# 2) Redacción técnica calmada en tickets Crítica (sin la palabra "urgente").
# 3) Casos limítrofes realistas entre Alta y Crítica / Alta y Normal.
# ---------------------------------------------------------------------------

_SEDES = ["sede La Molina", "oficina central", "pabellon B", "campus norte", "sucursal Surco", "sede Miraflores", "centro de datos"]
_AREAS = ["finanzas", "admision", "academico", "operaciones", "cobranzas", "tesoreria", "matriculas", "recursos humanos", "ventas"]

_CRITICA_ESCENARIOS = [
    ("Pasarela de Pagos", "Fallo en cobros online", [
        "la pasarela de pagos devuelve error {cod} y timeout en todas las transacciones",
        "el gateway de tarjetas y billeteras rechaza todos los pagos en linea",
        "el modulo de cobranza digital quedo completamente detenido para los clientes",
    ]),
    ("Base de Datos", "Caida de base de datos en produccion", [
        "el cluster principal de base de datos dejo de aceptar conexiones por deadlock",
        "el motor SQL en produccion suspendio escrituras con disco de logs al 100 por ciento",
        "las consultas criticas arrojan corrupcion de indices y caida masiva de sesiones",
    ]),
    ("Aula Virtual", "Interrupcion total del campus digital", [
        "el aula virtual muestra error {cod} en pleno examen parcial para cientos de alumnos",
        "la plataforma academica dejo de cargar cursos y desconecto a todos los docentes",
        "el servidor de evaluaciones en linea no responde peticiones HTTPS desde las {hora}",
    ]),
    ("Servidor Web", "Portal institucional fuera de servicio", [
        "el servidor web principal no responde ping ni trafico externo tras caida del balanceador",
        "el certificado SSL expiro en produccion y bloquea el acceso de todos los usuarios",
        "alerta de seguridad por posible ransomware cifrando carpetas compartidas en el servidor central",
    ]),
    ("Red y VPN", "Corte general de red en sede", [
        "toda la {sede} perdio enlace de internet y conectividad interna en los switches core",
        "el firewall perimetral reinicia en bucle y dejo incomunicadas a todas las areas",
    ]),
    ("ERP / Facturacion", "Emision de boletas paralizada", [
        "el servicio de facturacion electronica perdio enlace con SUNAT y detuvo todas las cajas",
        "el servidor transaccional del ERP colapso y ninguna caja puede emitir comprobantes",
    ]),
    ("Accesos y Cuentas", "Fallo masivo de autenticacion SSO", [
        "el directorio activo rechaza credenciales validas de toda la organizacion en el inicio de sesion",
        "el servicio de autenticacion unica SSO cayo y nadie puede ingresar a los sistemas internos",
    ]),
]

_CRITICA_IMPACTOS = [
    "afectando a toda la organizacion desde las {hora}.",
    "con mas de {n_usr} usuarios desconectados simultaneamente.",
    "paralizando completamente la operacion en {sede}.",
    "sin posibilidad de contingencia manual en el area de {area}.",
    "requiriendo restablecimiento inmediato de produccion.",
]

_ALTA_ESCENARIOS = [
    ("Red y VPN", "Inestabilidad en VPN corporativa", [
        "varios analistas de {area} sufren desconexiones de la VPN cada {mins} minutos",
        "el punto de acceso wifi del {sede} tiene señal pero no resuelve DNS interno",
        "la velocidad de red en la oficina de {area} impide subir expedientes al servidor",
    ]),
    ("ERP / Facturacion", "Lentitud y error en reportes ERP", [
        "el modulo de cierre mensual del ERP tarda demasiado al exportar balances contables",
        "al registrar pedidos mayoristas el ERP aplica un descuento distinto al tarifario vigente",
        "el generador de ordenes de compra muestra advertencia de memoria para el equipo de {area}",
    ]),
    ("Correo Corporativo", "Retraso en servidor de correo", [
        "los correos enviados a proveedores tardan casi una hora en salir de la cola SMTP",
        "el buzon compartido de {area} no sincroniza mensajes nuevos en Outlook desde la mañana",
        "algunos adjuntos PDF rebotan con error de cuota en las cuentas del area de {area}",
    ]),
    ("Accesos y Cuentas", "Cuenta bloqueada o permisos faltantes", [
        "un docente tiene la cuenta institucional bloqueada minutos antes de iniciar su clase",
        "tras la actualizacion el equipo de {area} perdio permisos de escritura en la carpeta compartida",
        "el token de doble factor falla al validar el ingreso de dos coordinadores de {area}",
    ]),
    ("Hardware y Perifericos", "Fallo en impresora de atencion", [
        "la ticketera fiscal de caja en {sede} presenta atasco persistente y luz de error",
        "el escaner de mesa de partes dejo de digitalizar documentos en el puesto principal",
    ]),
    ("Aula Virtual", "Error al subir rubricas en un curso", [
        "en dos secciones de ingenieria el aula virtual rechaza archivos PDF menores a 5 MB",
        "el reporte de calificaciones de un curso no sincroniza con el registro academico",
    ]),
    ("Servidor Web", "Modulo de reportes desactualizado", [
        "el tablero gerencial no actualiza las cifras de hoy desde las {hora}, aunque el portal carga",
        "la pagina de consultas de {area} tarda mas de 30 segundos en responder busquedas",
    ]),
    ("Pasarela de Pagos", "Retraso en constancia de pago", [
        "el cobro con tarjeta se procesa correctamente pero la constancia PDF no llega al correo",
        "las conciliaciones bancarias del turno mañana muestran un desfase de dos registros",
    ]),
]

_ALTA_IMPACTOS = [
    "impactando al equipo de {area} durante el turno actual.",
    "obligando a trabajar con un procedimiento alterno temporal en {sede}.",
    "retrasando entregas programadas para hoy a las {hora}.",
    "y afecta a {n_usr_p} personas de la oficina.",
]

_NORMAL_ESCENARIOS = [
    ("Portal de Usuario", "Actualizacion de perfil y preferencias", [
        "quisiera cambiar la foto de perfil institucional y corregir una tilde en mi nombre",
        "donde encuentro la opcion para activar el modo oscuro y agrandar la letra del portal",
        "por favor actualizar mi numero de anexo telefonico en el directorio de intranet",
    ]),
    ("Correo Corporativo", "Configuracion de firma y carpetas", [
        "necesito orientacion para colocar la nueva firma corporativa con logo en mi correo",
        "quiero crear una regla automatica para mover boletines semanales a una carpeta",
        "como programar una respuesta automatica de vacaciones para la proxima semana",
    ]),
    ("Hardware y Perifericos", "Solicitud de perifericos o software opcional", [
        "la rueda de mi mouse esta un poco dura y solicito un repuesto cuando haya stock",
        "podrian autorizar e instalar una herramienta gratuita para dibujar diagramas de flujo",
        "solicito evaluar la asignacion de un segundo monitor para revisar hojas de calculo",
        "requiero un adaptador HDMI adicional para la sala de reuniones de {sede}",
    ]),
    ("Accesos y Cuentas", "Alta programada para la proxima semana", [
        "el lunes ingresa un nuevo practicante en {area} y solicitamos crear su correo basico",
        "solicito acceso de solo lectura al tablero historico de {area} cuando tengan disponibilidad",
    ]),
    ("Aula Virtual", "Consulta sobre manual y exportacion", [
        "me pueden enviar la guia paso a paso para exportar la lista de asistencia en Excel",
        "consulta sobre como archivar cursos de ciclos anteriores en mi vista docente",
    ]),
    ("ERP / Facturacion", "Capacitacion en filtros y vistas", [
        "deseo programar una induccion breve para guardar filtros personalizados de clientes",
        "consulta sobre el significado de una columna opcional en el reporte historico de {area}",
    ]),
    ("Red y VPN", "Consulta sobre red de invitados", [
        "quisiera saber como conectar una tablet personal a la red de invitados en sala de juntas",
        "consulta sobre requisitos para solicitar VPN antes de un viaje programado el proximo mes",
    ]),
    # Casos con vocabulario técnico compartido (sin caída real) -> desafían a Naive Bayes vs RL/MLP
    ("Pasarela de Pagos", "Consulta sobre horario de pasarela de pagos", [
        "consulta informativa sobre el calendario de mantenimiento de la pasarela de pagos sin incidentes activos",
        "deseo el manual de conciliacion de transacciones de tarjetas para nuevos analistas de {area}",
    ]),
    ("Base de Datos", "Solicitud de copia de base de datos de pruebas", [
        "necesito un respaldo anonimizado de la base de datos en ambiente de pruebas sin afectar produccion",
        "consulta tecnica sobre permisos de solo lectura en el servidor SQL de desarrollo para {area}",
    ]),
    ("Servidor Web", "Consulta de renovacion futura de certificado", [
        "recordatorio preventivo: el certificado SSL del servidor web vence recien en dos meses en {sede}",
        "solicito guia para publicar un banner informativo en el portal institucional la proxima semana",
    ]),
    ("Aula Virtual", "Consulta de aula virtual sin afectacion", [
        "el aula virtual funciona bien pero quiero aprender a configurar cuestionarios de practica para {area}",
        "consulta sobre almacenamiento disponible en el campus digital para subir videos el proximo ciclo",
    ]),
]

_NORMAL_CIERRES = [
    "No hay apuro, pueden revisarlo cuando tengan disponibilidad.",
    "Quedo atento a su respuesta por correo o chat.",
    "Es una consulta preventiva para el area de {area}.",
    "Adjunto referencia de mi usuario en {sede}.",
    "Muchas gracias de antemano por el apoyo.",
]

# Frases trampa (claves para diferenciar Agente Reflejo vs. Bloque 2 PLN)
_PREFIJOS_ALARMISTAS = [
    "¡URGENTE! Ayuda por favor, error: ",
    "URGENTE no funciona, necesito ayuda ya: ",
    "Emergencia por favor bloqueado, revisar urgente: ",
    "Error critico urgente por favor: ",
]
_PREFIJOS_TECNICOS = [
    "Bitacora de monitoreo: ",
    "Reporte operativo: ",
    "Observacion tecnica: ",
    "Registro de consola: ",
]


def _generar_ticket_sintetico(
    rng: np.random.Generator,
    severidad: str,
    idx: int,
    servicio_forzado: str | None = None,
) -> dict[str, Any]:
    """Genera un ticket realista y variado con trampas lingüísticas controladas."""
    if severidad == "Critica":
        pool = _CRITICA_ESCENARIOS
    elif severidad == "Alta":
        pool = _ALTA_ESCENARIOS
    else:
        pool = _NORMAL_ESCENARIOS

    if servicio_forzado is not None:
        cand = [p for p in pool if p[0] == servicio_forzado]
        if cand:
            pool = cand

    servicio, asunto_base, frases = pool[int(rng.integers(0, len(pool)))]
    frase = frases[int(rng.integers(0, len(frases)))]

    ctx = {
        "hora": f"{int(rng.integers(7, 21)):02d}:{int(rng.choice([0, 10, 15, 20, 30, 45])):02d}",
        "cod": int(rng.choice([500, 502, 503, 504])),
        "mins": int(rng.integers(5, 35)),
        "sede": _SEDES[int(rng.integers(0, len(_SEDES)))],
        "area": _AREAS[int(rng.integers(0, len(_AREAS)))],
        "n_usr": int(rng.integers(80, 450)),
        "n_usr_p": int(rng.integers(2, 9)),
    }

    cuerpo = frase.format(**ctx)
    if severidad == "Critica":
        cierre = _CRITICA_IMPACTOS[int(rng.integers(0, len(_CRITICA_IMPACTOS)))].format(**ctx)
    elif severidad == "Alta":
        cierre = _ALTA_IMPACTOS[int(rng.integers(0, len(_ALTA_IMPACTOS)))].format(**ctx)
    else:
        cierre = _NORMAL_CIERRES[int(rng.integers(0, len(_NORMAL_CIERRES)))].format(**ctx)

    asunto = f"{asunto_base} ({ctx['area']})"
    descripcion = f"{cuerpo.capitalize()}, {cierre}"

    # Trampas lingüísticas:
    # - 28% de Normal usa lenguaje alarmista ("URGENTE", "error") -> engaña al Reflejo
    # - 50% de Crítica usa redacción técnica calmada (sin "urgente") -> el Reflejo no la ve
    if severidad == "Normal" and rng.random() < 0.28:
        pref = _PREFIJOS_ALARMISTAS[int(rng.integers(0, len(_PREFIJOS_ALARMISTAS)))]
        asunto = f"URGENTE - {asunto}"
        descripcion = pref + descripcion
    elif severidad == "Critica" and rng.random() < 0.50:
        pref = _PREFIJOS_TECNICOS[int(rng.integers(0, len(_PREFIJOS_TECNICOS)))]
        descripcion = pref + descripcion
    elif severidad == "Alta" and rng.random() < 0.20:
        descripcion = "Prioridad media-alta: " + descripcion

    # ~5% de ambigüedad natural en la frontera entre clases (evita 100% artificial en ML)
    severidad_etiqueta = severidad
    if rng.random() < 0.05:
        if severidad == "Alta":
            severidad_etiqueta = str(rng.choice(["Critica", "Normal"], p=[0.35, 0.65]))
        elif severidad == "Critica":
            severidad_etiqueta = "Alta"
        elif severidad == "Normal":
            severidad_etiqueta = "Alta"

    cfg = SLA_CONFIG[severidad_etiqueta]
    resolucion = int(rng.integers(cfg["resolucion_min"], cfg["resolucion_max"] + 1))
    canal = str(rng.choice(CANALES, p=[0.45, 0.30, 0.15, 0.10]))

    return {
        "ticket_id": idx,
        "servicio": servicio,
        "canal": canal,
        "asunto": asunto,
        "descripcion": descripcion,
        "severidad": severidad_etiqueta,
        "tiempo_resolucion_min": resolucion,
        "sla_min": cfg["sla_min"],
        "multa_sla": cfg["multa_default"],
    }


def generar_dataset_crudo(n_muestras: int = 1500, seed: int = 42) -> pd.DataFrame:
    """
    Genera el dataset histórico crudo (~1,500 tickets únicos) con desbalanceo realista
    (~15% Crítica, ~30% Alta, ~55% Normal) y defectos leves de calidad (nulos en canal,
    espacios extra y 2% duplicados) para auditar y limpiar en Semana 7.
    """
    rng = np.random.default_rng(seed)
    severidades = rng.choice(ORDEN_CLASES, size=n_muestras, p=[0.15, 0.30, 0.55])
    filas = [
        _generar_ticket_sintetico(rng, str(sev), i + 1)
        for i, sev in enumerate(severidades)
    ]
    df = pd.DataFrame(filas)

    # Inyectar defectos controlados de calidad (Semana 7)
    n_nulos = max(1, int(0.025 * len(df)))
    idx_nulos = rng.choice(df.index, size=n_nulos, replace=False)
    df.loc[idx_nulos, "canal"] = None

    idx_espacios = rng.choice(df.index, size=max(1, int(0.04 * len(df))), replace=False)
    df.loc[idx_espacios, "descripcion"] = "   " + df.loc[idx_espacios, "descripcion"] + "  "

    n_dups = max(1, int(0.02 * len(df)))
    dups = df.sample(n=n_dups, random_state=seed)
    return pd.concat([df, dups], ignore_index=True)


def limpiar_datos(df_crudo: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Pipeline de Data Wrangling (Semana 7):
    1. Copia sin alterar el crudo (.copy()).
    2. Normaliza espacios en columnas de texto.
    3. Elimina duplicados exactos ANTES de la partición train/test (anti data leakage).
    4. Imputa nulos en 'canal' con la moda y crea bandera de trazabilidad.
    5. Ingeniería de atributos: 'texto_completo' y 'longitud_palabras' (Semana 8).
    """
    df = df_crudo.copy()
    filas_iniciales = len(df)
    nulos_canal = int(df["canal"].isna().sum())

    for col in ["asunto", "descripcion", "servicio"]:
        df[col] = df[col].astype(str).apply(lambda s: re.sub(r"\s+", " ", s).strip())

    df = df.drop_duplicates(subset=["asunto", "descripcion", "servicio"]).reset_index(drop=True)

    moda_canal = str(df["canal"].mode(dropna=True).iloc[0])
    df["canal_imputado"] = df["canal"].isna().astype(int)
    df["canal"] = df["canal"].fillna(moda_canal)

    df["texto_completo"] = df["asunto"] + ". " + df["descripcion"]
    df["longitud_palabras"] = df["texto_completo"].str.split().str.len()
    df["ticket_id"] = np.arange(1, len(df) + 1)

    auditoria = {
        "filas_crudas": filas_iniciales,
        "duplicados_eliminados": filas_iniciales - len(df),
        "nulos_canal_imputados": nulos_canal,
        "moda_usada": moda_canal,
        "filas_limpias": len(df),
    }
    return df, auditoria


def inicializar_bd_sqlite(db_path: Path = DB_PATH, forzar: bool = False) -> dict[str, Any]:
    """Crea y puebla la base de datos SQLite (Semana 6) con tablas relacionales."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df_crudo = generar_dataset_crudo(n_muestras=1500, seed=42)
    df_limpio, auditoria = limpiar_datos(df_crudo)

    if forzar or not db_path.exists():
        with sqlite3.connect(db_path) as conn:
            df_limpio.to_sql("tickets_historicos", conn, if_exists="replace", index=False)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS decisiones_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agente TEXT NOT NULL,
                    ticket_id INTEGER NOT NULL,
                    servicio TEXT NOT NULL,
                    severidad_real TEXT NOT NULL,
                    prioridad_asignada REAL NOT NULL,
                    cumplio_sla INTEGER NOT NULL
                )
                """
            )
            conn.commit()
    return auditoria


def cargar_tickets_desde_sql(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Sensor SQL (ASK): lee el histórico limpio desde SQLite con pandas."""
    if not db_path.exists():
        inicializar_bd_sqlite(db_path)
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM tickets_historicos", conn)


def resumen_eda_sql(db_path: Path = DB_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Consultas SQL con GROUP BY (Semana 6) para el tablero EDA."""
    if not db_path.exists():
        inicializar_bd_sqlite(db_path)
    with sqlite3.connect(db_path) as conn:
        por_severidad = pd.read_sql_query(
            """
            SELECT severidad,
                   COUNT(*) AS cantidad,
                   ROUND(AVG(tiempo_resolucion_min), 1) AS resolucion_prom_min,
                   ROUND(AVG(longitud_palabras), 1) AS palabras_prom,
                   MIN(sla_min) AS sla_min,
                   MIN(multa_sla) AS multa_base_s
            FROM tickets_historicos
            GROUP BY severidad
            """,
            conn,
        )
        por_servicio = pd.read_sql_query(
            """
            SELECT servicio,
                   COUNT(*) AS total,
                   SUM(CASE WHEN severidad = 'Critica' THEN 1 ELSE 0 END) AS criticos,
                   SUM(CASE WHEN severidad = 'Alta' THEN 1 ELSE 0 END) AS altos,
                   SUM(CASE WHEN severidad = 'Normal' THEN 1 ELSE 0 END) AS normales
            FROM tickets_historicos
            GROUP BY servicio
            ORDER BY criticos DESC, total DESC
            """,
            conn,
        )
    return por_severidad, por_servicio


def registrar_decisiones_sql(registros: list[tuple[Any, ...]], db_path: Path = DB_PATH) -> None:
    """Actuador SQL (TELL): guarda una muestra auditable de decisiones en SQLite."""
    if not db_path.exists():
        inicializar_bd_sqlite(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM decisiones_log")
        conn.executemany(
            """
            INSERT INTO decisiones_log
                (agente, ticket_id, servicio, severidad_real, prioridad_asignada, cumplio_sla)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            registros,
        )
        conn.commit()


def generar_flujo_turno(
    seed: int,
    n_tickets: int = 55,
    duracion_turno_min: int = 480,
) -> list[dict[str, Any]]:
    """
    Genera un turno laboral simulado (8 horas = 480 min) con picos de demanda
    y 1 a 2 ráfagas de incidentes masivos sobre un mismo servicio crítico.
    """
    rng = np.random.default_rng(seed)
    flujo: list[dict[str, Any]] = []
    tid = 1

    n_rafagas = int(rng.integers(1, 3))
    n_en_rafagas = n_rafagas * 3
    n_regulares = max(20, n_tickets - n_en_rafagas)

    sevs = rng.choice(ORDEN_CLASES, size=n_regulares, p=[0.10, 0.30, 0.60])
    for sev in sevs:
        if rng.random() < 0.65:
            minuto = int(rng.choice([rng.integers(45, 175), rng.integers(240, 380)]))
        else:
            minuto = int(rng.integers(0, duracion_turno_min - 35))
        tk = _generar_ticket_sintetico(rng, str(sev), tid)
        tk["minuto_llegada"] = minuto
        tk["en_rafaga"] = False
        tk["texto_completo"] = tk["asunto"] + ". " + tk["descripcion"]
        flujo.append(tk)
        tid += 1

    for _ in range(n_rafagas):
        serv_caido = str(rng.choice(sorted(SERVICIOS_CRITICOS)))
        t0 = int(rng.integers(45, duracion_turno_min - 90))
        for k in range(3):
            tk = _generar_ticket_sintetico(rng, "Critica", tid, servicio_forzado=serv_caido)
            tk["severidad"] = "Critica"
            tk["sla_min"] = SLA_CONFIG["Critica"]["sla_min"]
            tk["multa_sla"] = SLA_CONFIG["Critica"]["multa_default"]
            tk["minuto_llegada"] = t0 + k * int(rng.integers(2, 7))
            tk["en_rafaga"] = True
            tk["texto_completo"] = tk["asunto"] + ". " + tk["descripcion"]
            flujo.append(tk)
            tid += 1

    flujo.sort(key=lambda x: (x["minuto_llegada"], x["ticket_id"]))
    return flujo
