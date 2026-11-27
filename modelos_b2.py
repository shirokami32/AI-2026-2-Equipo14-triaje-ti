"""
modelos_b2.py — Pipeline de PLN sin Data Leakage, 3 modelos del Bloque 2
(Naive Bayes, Regresión Logística, Red Neuronal MLP) y Agente Híbrido Utilidad + PLN.

Cubre:
- Semana 7 y 9: Prevención de data leakage (Pipeline), split estratificado 80/20, 5-fold CV.
- Semana 10: Regresión Logística, Matriz de Confusión, Precision, Recall, F1-Score, umbral ajustable.
- Semana 13: Red Neuronal Artificial (MLP) con ReLU/Adam y diagnóstico de sobreajuste.
- Semana 14: PLN con TF-IDF + MultinomialNB y explicabilidad de términos influyentes.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from agentes_b1 import AgenteBase
from data_db import ORDEN_CLASES, SERVICIOS_CRITICOS

# Stopwords básicos en español (evita descargar paquetes externos en Streamlit Cloud)
STOPWORDS_ES = [
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por", "un",
    "para", "con", "su", "al", "lo", "como", "mas", "pero", "sus", "le", "ya", "o",
    "este", "ha", "me", "si", "sin", "sobre", "entre", "cuando", "muy", "mi", "mis",
    "nos", "una", "uno", "unos", "unas", "es", "son", "esta", "estan", "desde", "hace",
    "favor", "hola", "buenas", "tardes",
]


def construir_pipelines_pln(
    max_features: int = 1200,
    alpha_nb: float = 0.5,
    c_rl: float = 2.0,
    neuronas_mlp: int = 48,
) -> dict[str, Pipeline]:
    """
    Construye los 3 pipelines del Bloque 2.
    Usar sklearn.pipeline.Pipeline garantiza que TfidfVectorizer se ajuste (fit)
    SOLO sobre los datos de entrenamiento en cada fold y en el split final (cero data leakage).
    """
    def _vec() -> TfidfVectorizer:
        return TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            max_features=int(max_features),
            stop_words=STOPWORDS_ES,
            sublinear_tf=True,
        )

    return {
        "Naive Bayes (TF-IDF + NB)": Pipeline(
            [
                ("tfidf", _vec()),
                ("clf", MultinomialNB(alpha=float(alpha_nb))),
            ]
        ),
        "Regresion Logistica (TF-IDF + RL)": Pipeline(
            [
                ("tfidf", _vec()),
                (
                    "clf",
                    LogisticRegression(
                        C=float(c_rl),
                        max_iter=600,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Red Neuronal MLP (TF-IDF + MLP)": Pipeline(
            [
                ("tfidf", _vec()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(int(neuronas_mlp), max(16, int(neuronas_mlp) // 2)),
                        activation="relu",
                        solver="adam",
                        alpha=0.01,
                        learning_rate_init=0.005,
                        max_iter=120,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=10,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def entrenar_y_evaluar_modelos(
    df_tickets: pd.DataFrame,
    max_features: int = 1200,
    alpha_nb: float = 0.5,
    c_rl: float = 2.0,
    neuronas_mlp: int = 48,
) -> dict[str, Any]:
    """
    Entrena y valida los 3 clasificadores PLN con:
    - Split estratificado 80/20 (mantiene proporción de clases desbalanceadas).
    - Validación Cruzada Estratificada 5-Fold (F1-Macro media ± d.e.).
    - Diagnóstico de sobreajuste (F1 Train vs. F1 Test).
    - Matriz de confusión 3x3 y métricas específicas para la clase minoritaria 'Critica'.
    """
    X = df_tickets["texto_completo"].astype(str)
    y = df_tickets["severidad"].astype(str)

    # Split estratificado 80/20 ANTES de cualquier vectorización
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipelines = construir_pipelines_pln(
        max_features=max_features,
        alpha_nb=alpha_nb,
        c_rl=c_rl,
        neuronas_mlp=neuronas_mlp,
    )

    modelos_entrenados: dict[str, Pipeline] = {}
    resultados_filas: list[dict[str, Any]] = []
    matrices_confusion: dict[str, np.ndarray] = {}

    for nombre, pipe in pipelines.items():
        # Validación cruzada 5-fold SOLO sobre X_train (sin tocar X_test)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")

        # ENTRENAR: ajuste final en todo X_train
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        tiempo_train_ms = (time.perf_counter() - t0) * 1000.0

        # PREDECIR: evaluación en Train (sobreajuste) y Test (generalización)
        y_pred_train = pipe.predict(X_train)
        t1 = time.perf_counter()
        y_pred_test = pipe.predict(X_test)
        tiempo_pred_ms = (time.perf_counter() - t1) * 1000.0

        f1_train = float(f1_score(y_train, y_pred_train, average="macro"))
        f1_test = float(f1_score(y_test, y_pred_test, average="macro"))
        acc_test = float(accuracy_score(y_test, y_pred_test))
        prec_crit = float(
            precision_score(y_test, y_pred_test, labels=["Critica"], average="micro", zero_division=0)
        )
        rec_crit = float(
            recall_score(y_test, y_pred_test, labels=["Critica"], average="micro", zero_division=0)
        )
        f1_crit = float(
            f1_score(y_test, y_pred_test, labels=["Critica"], average="micro", zero_division=0)
        )

        cm = confusion_matrix(y_test, y_pred_test, labels=ORDEN_CLASES)
        matrices_confusion[nombre] = cm
        modelos_entrenados[nombre] = pipe

        resultados_filas.append(
            {
                "Modelo": nombre,
                "CV 5-Fold F1-Macro": f"{cv_scores.mean():.3f} ± {cv_scores.std():.3f}",
                "CV_media": float(cv_scores.mean()),
                "Test F1-Macro": round(f1_test, 3),
                "Train F1-Macro": round(f1_train, 3),
                "Brecha Sobreajuste": round(f1_train - f1_test, 3),
                "Recall Critica": round(rec_crit, 3),
                "Precision Critica": round(prec_crit, 3),
                "F1 Critica": round(f1_crit, 3),
                "Accuracy": round(acc_test, 3),
                "Train (ms)": round(tiempo_train_ms, 1),
                "Pred Test (ms)": round(tiempo_pred_ms, 1),
            }
        )

    tabla_ml = pd.DataFrame(resultados_filas).sort_values("Test F1-Macro", ascending=False).reset_index(drop=True)
    return {
        "modelos": modelos_entrenados,
        "tabla_ml": tabla_ml,
        "matrices_confusion": matrices_confusion,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }


def explicar_ticket_texto(
    texto: str,
    modelos: dict[str, Pipeline],
    umbral_critico: float = 0.40,
) -> dict[str, Any]:
    """
    Evalúa un ticket escrito en vivo por el docente/usuario con los 3 modelos PLN
    y extrae los términos TF-IDF que más empujaron la predicción (Explicabilidad XAI).
    """
    predicciones: list[dict[str, Any]] = []
    for nombre, pipe in modelos.items():
        probs = pipe.predict_proba([texto])[0]
        clases = list(pipe.classes_)
        mapa = {c: float(p) for c, p in zip(clases, probs)}
        p_crit = mapa.get("Critica", 0.0)
        p_alta = mapa.get("Alta", 0.0)
        p_norm = mapa.get("Normal", 0.0)

        # Regla con umbral ajustable en vivo (Semana 10)
        if p_crit >= umbral_critico:
            clase_final = "Critica"
        elif p_alta >= p_norm:
            clase_final = "Alta"
        else:
            clase_final = "Normal"

        predicciones.append(
            {
                "Modelo": nombre,
                "Decision": clase_final,
                "P(Critica)": round(p_crit, 3),
                "P(Alta)": round(p_alta, 3),
                "P(Normal)": round(p_norm, 3),
            }
        )

    # Explicabilidad usando coeficientes de la Regresión Logística para la clase 'Critica'
    palabras_clave: list[tuple[str, float]] = []
    rl_pipe = modelos.get("Regresion Logistica (TF-IDF + RL)")
    if rl_pipe is not None:
        vec: TfidfVectorizer = rl_pipe.named_steps["tfidf"]
        clf: LogisticRegression = rl_pipe.named_steps["clf"]
        x_vec = vec.transform([texto])
        idx_crit = list(clf.classes_).index("Critica")
        pesos_crit = clf.coef_[idx_crit]
        vocab = vec.get_feature_names_out()
        indices_presentes = x_vec.nonzero()[1]
        aportes = [(str(vocab[i]), float(x_vec[0, i] * pesos_crit[i])) for i in indices_presentes]
        aportes.sort(key=lambda kv: abs(kv[1]), reverse=True)
        palabras_clave = aportes[:8]

    return {
        "predicciones": pd.DataFrame(predicciones),
        "terminos_influyentes": palabras_clave,
    }


class AgenteUtilidadPLN(AgenteBase):
    """
    Bloque 2 — Agente Inteligente Híbrido (Utilidad + Memoria + Clasificador PLN).
    Reemplaza las reglas y pesos fijados a mano del Bloque 1 por probabilidades
    calibradas predichas por un modelo entrenado (Naive Bayes, Regresión Logística o MLP),
    incorporando un umbral de escalamiento crítico ajustable en vivo (Semana 10).
    """

    bloque = "Bloque 2"

    def __init__(
        self,
        id_agente: str,
        nombre: str,
        pipeline_pln: Pipeline,
        multa_critica: float = 500.0,
        multa_alta: float = 150.0,
        multa_normal: float = 20.0,
        umbral_critico: float = 0.40,
    ):
        self.id_agente = id_agente
        self.nombre = nombre
        self.pipeline = pipeline_pln
        self.clases = list(pipeline_pln.classes_)
        self.multa_critica = float(multa_critica)
        self.multa_alta = float(multa_alta)
        self.multa_normal = float(multa_normal)
        self.umbral_critico = float(umbral_critico)
        self.memoria_servicios: dict[str, deque[int]] = defaultdict(deque)
        self._cache_probs: dict[str, dict[str, float]] = {}

    def reiniciar(self) -> None:
        self.memoria_servicios = defaultdict(deque)

    def precalcular_lote(self, textos: list[str]) -> None:
        """Predice en lote los textos del flujo para mantener alta velocidad en múltiples corridas."""
        nuevos = [t for t in set(textos) if t not in self._cache_probs]
        if not nuevos:
            return
        matriz_probs = self.pipeline.predict_proba(nuevos)
        for txt, probs in zip(nuevos, matriz_probs):
            self._cache_probs[txt] = {c: float(p) for c, p in zip(self.clases, probs)}

    def percibir(self, ticket: dict[str, Any]) -> dict[str, Any]:
        # PERCIBIR: texto + actualización de memoria de ráfagas por servicio (últimos 30 min)
        serv = ticket["servicio"]
        t_actual = int(ticket["minuto_llegada"])
        cola = self.memoria_servicios[serv]
        while cola and (t_actual - cola[0]) > 30:
            cola.popleft()
        cola.append(t_actual)

        txt = ticket["texto_completo"]
        probs = self._cache_probs.get(txt)
        if probs is None:
            raw = self.pipeline.predict_proba([txt])[0]
            probs = {c: float(p) for c, p in zip(self.clases, raw)}
            self._cache_probs[txt] = probs

        return {
            "probs": probs,
            "rafaga_30min": len(cola),
            "es_servicio_critico": serv in SERVICIOS_CRITICOS,
            "tiempo_est": max(5.0, float(ticket.get("tiempo_resolucion_min", 15))),
            "minuto_llegada": t_actual,
        }

    def decidir(self, percepcion: dict[str, Any]) -> tuple[float, str]:
        # DECIDIR: maximizar utilidad esperada = E[Multa SLA] / tiempo_resolucion
        probs = percepcion["probs"]
        p_crit = probs.get("Critica", 0.0)
        p_alta = probs.get("Alta", 0.0)
        p_norm = probs.get("Normal", 0.0)

        # Refuerzo contextual si el modelo interno detecta ráfaga en servicio crítico
        if percepcion["rafaga_30min"] >= 2 and percepcion["es_servicio_critico"]:
            p_crit = min(0.98, p_crit + 0.20)

        costo_esperado = (
            p_crit * self.multa_critica
            + p_alta * self.multa_alta
            + p_norm * self.multa_normal
        )

        # Escalamiento por umbral crítico ajustable en vivo (Semana 10)
        if p_crit >= self.umbral_critico:
            est = "Critica"
            bono_urgencia = 1.35
        elif p_alta >= p_norm:
            est = "Alta"
            bono_urgencia = 1.0
        else:
            est = "Normal"
            bono_urgencia = 0.85

        utilidad = (bono_urgencia * costo_esperado / percepcion["tiempo_est"]) - 0.001 * percepcion["minuto_llegada"]
        return float(utilidad), est
