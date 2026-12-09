import json
import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from config import RANDOM_SEED, DATA_ML_PATH, MODEL_PATH, RESULTS_DIR


def generar_dataset_incidencias(n_filas: int = 600, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    plantillas = {
        "Baja": [
            "Duda sobre como cambiar la firma del correo corporativo",
            "Solicito acceso a carpeta compartida de lectura",
            "Icono de aplicacion desactualizado en el escritorio",
            "Consulta sobre configuracion de fondo de pantalla y notificaciones",
            "Error menor de visualizacion en reporte mensual no urgente",
        ],
        "Media": [
            "No puedo sincronizar el calendario en el movil desde esta manana",
            "La impresora de planta devuelve error de cola de impresion",
            "El cliente de correo tarda varios minutos en cargar carpetas",
            "Fallo intermitente al abrir archivo compartido en red local",
            "Error de permisos en modulo de consultas del ERP",
        ],
        "Alta": [
            "Caida total de VPN y no puedo conectarme a reunion urgente con cliente",
            "Servidor de facturacion caido y todo el departamento bloqueado",
            "Posible ataque de phishing tras abrir enlace sospechoso en correo",
            "Perdida de conexion de red en toda la oficina con decenas de usuarios afectados",
            "Base de datos del ERP bloqueada en hora de cierre critico",
        ],
    }

    sistemas = ["VPN", "Correo", "ERP", "Hardware", "Red"]

    # Desbalanceo intencionado y realista: Baja (55%), Media (30%), Alta (15%)
    prioridades = rng.choice(["Baja", "Media", "Alta"], size=n_filas, p=[0.55, 0.30, 0.15])

    filas = []
    for prio in prioridades:
        texto_base = rng.choice(plantillas[prio])
        if prio == "Alta":
            sistema = rng.choice(["VPN", "ERP", "Red", "Correo"], p=[0.35, 0.35, 0.20, 0.10])
            usuario_vip = int(rng.choice([0, 1], p=[0.45, 0.55]))
            usuarios_afectados = int(rng.integers(5, 80))
            hora_reporte = int(rng.integers(7, 21))
            extra = rng.choice([" urgente", " critico", " bloqueado", " caido", ""])
        elif prio == "Media":
            sistema = rng.choice(sistemas, p=[0.15, 0.25, 0.25, 0.20, 0.15])
            usuario_vip = int(rng.choice([0, 1], p=[0.80, 0.20]))
            usuarios_afectados = int(rng.integers(1, 10))
            hora_reporte = int(rng.integers(8, 20))
            extra = rng.choice([" intermitente", " error", " lento", ""])
        else:
            sistema = rng.choice(sistemas, p=[0.10, 0.30, 0.15, 0.25, 0.20])
            usuario_vip = int(rng.choice([0, 1], p=[0.92, 0.08]))
            usuarios_afectados = 1
            hora_reporte = int(rng.integers(6, 23))
            extra = rng.choice([" consulta", " duda", ""])

        filas.append({
            "texto_incidencia": f"{texto_base}{extra}",
            "sistema": sistema,
            "usuario_vip": usuario_vip,
            "usuarios_afectados": usuarios_afectados,
            "hora_reporte": hora_reporte,
            "prioridad": prio,
        })

    df = pd.DataFrame(filas)
    os.makedirs(os.path.dirname(DATA_ML_PATH), exist_ok=True)
    df.to_csv(DATA_ML_PATH, index=False, encoding="utf-8")
    return df


def construir_preprocesador() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("tfidf", TfidfVectorizer(max_features=120, ngram_range=(1, 2)), "texto_incidencia"),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["sistema"]),
            ("num", StandardScaler(), ["usuario_vip", "usuarios_afectados", "hora_reporte"]),
        ]
    )


def entrenar_y_evaluar() -> None:
    np.random.seed(RANDOM_SEED)
    df = generar_dataset_incidencias(n_filas=600, seed=RANDOM_SEED)

    X = df[["texto_incidencia", "sistema", "usuario_vip", "usuarios_afectados", "hora_reporte"]]
    y = df["prioridad"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    modelos = {
        "Regresion_Logistica": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        "Arbol_Decision": DecisionTreeClassifier(max_depth=8, random_state=RANDOM_SEED),
        "Random_Forest": RandomForestClassifier(n_estimators=150, random_state=RANDOM_SEED),
        "Red_Neuronal_MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=RANDOM_SEED),
    }

    etiquetas = ["Baja", "Media", "Alta"]
    reporte_global = {
        "seed": RANDOM_SEED,
        "distribucion_clases": y.value_counts().to_dict(),
        "modelos": {},
    }

    mejor_nombre = None
    mejor_f1_macro = -1.0
    mejor_pipeline = None

    print("=== COMPARATIVA DE MODELOS DE CLASIFICACION (TEST SET) ===\n")
    for nombre, estimador in modelos.items():
        pipe = Pipeline([
            ("prep", construir_preprocesador()),
            ("clf", estimador),
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
        f1_alta = f1_score(y_test, y_pred, labels=["Alta"], average=None, zero_division=0)[0]
        cm = confusion_matrix(y_test, y_pred, labels=etiquetas)

        print(f"Modelo: {nombre}")
        print(f"  Accuracy: {acc:.4f} | Precision (macro): {prec_macro:.4f} | Recall (macro): {rec_macro:.4f} | F1 (macro): {f1_macro:.4f} | F1 (Alta): {f1_alta:.4f}")
        print(f"  Matriz confusion {etiquetas}:\n{cm}\n")
        print(classification_report(y_test, y_pred, labels=etiquetas, zero_division=0))

        reporte_global["modelos"][nombre] = {
            "accuracy": round(float(acc), 4),
            "precision_macro": round(float(prec_macro), 4),
            "recall_macro": round(float(rec_macro), 4),
            "f1_macro": round(float(f1_macro), 4),
            "f1_alta": round(float(f1_alta), 4),
            "confusion_matrix_labels": etiquetas,
            "confusion_matrix": cm.tolist(),
        }

        if f1_macro > mejor_f1_macro:
            mejor_f1_macro = f1_macro
            mejor_nombre = nombre
            mejor_pipeline = pipe

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    joblib.dump(mejor_pipeline, MODEL_PATH)
    reporte_global["mejor_modelo"] = mejor_nombre

    ruta_json = os.path.join(RESULTS_DIR, "metricas_ml.json")
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(reporte_global, f, indent=2, ensure_ascii=False)

    print(f"Mejor modelo seleccionado ({mejor_nombre}) guardado en: {MODEL_PATH}")
    print(f"Metricas guardadas en: {ruta_json}")


if __name__ == "__main__":
    entrenar_y_evaluar()
