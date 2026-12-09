import json
import os
import uuid
from datetime import datetime
import joblib
import ollama
import pandas as pd
from qdrant_client import QdrantClient

from config import (
    OLLAMA_BASE_URL,
    EMBEDDING_MODEL,
    QDRANT_HOST,
    QDRANT_PORT,
    COLLECTION_NAME,
    TOP_K,
    MODEL_PATH,
    RESULTS_DIR,
)


def clasificar_prioridad_ml(
    texto_incidencia: str,
    sistema: str = "Red",
    usuario_vip: int = 0,
    usuarios_afectados: int = 1,
    hora_reporte: int = 12,
) -> dict:
    """Ejecuta el modelo clasico de ML entrenado para predecir prioridad (Baja, Media, Alta)."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"No existe el modelo en {MODEL_PATH}. Ejecuta primero src/ml_train.py")

    modelo = joblib.load(MODEL_PATH)
    fila = pd.DataFrame([{
        "texto_incidencia": texto_incidencia,
        "sistema": sistema,
        "usuario_vip": int(usuario_vip),
        "usuarios_afectados": int(usuarios_afectados),
        "hora_reporte": int(hora_reporte),
    }])

    prediccion = modelo.predict(fila)[0]
    probabilidades = {}
    if hasattr(modelo, "predict_proba"):
        probs = modelo.predict_proba(fila)[0]
        probabilidades = {clase: round(float(p), 4) for clase, p in zip(modelo.classes_, probs)}

    return {
        "prioridad_ml": str(prediccion),
        "probabilidades": probabilidades,
        "features_usadas": fila.to_dict(orient="records")[0],
    }


def buscar_manual_rag(consulta: str, top_k: int = TOP_K) -> list[dict]:
    """Busca fragmentos relevantes en Qdrant usando embeddings locales con nomic-embed-text."""
    cliente_ollama = ollama.Client(host=OLLAMA_BASE_URL)
    cliente_qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    emb = cliente_ollama.embeddings(model=EMBEDDING_MODEL, prompt=consulta)["embedding"]
    resultados = cliente_qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=emb,
        limit=top_k,
    )

    fragmentos = []
    for punto in resultados.points:
        payload = punto.payload or {}
        fragmentos.append({
            "fuente": payload.get("fuente", "desconocida"),
            "chunk_id": payload.get("chunk_id", -1),
            "score": round(float(punto.score), 4),
            "texto": payload.get("texto", ""),
        })
    return fragmentos


def registrar_ticket(
    resumen: str,
    prioridad: str,
    sistema: str,
    plan_accion: str,
) -> dict:
    """Registra el ticket resuelto en results/tickets_registrados.json."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ruta_tickets = os.path.join(RESULTS_DIR, "tickets_registrados.json")

    tickets = []
    if os.path.exists(ruta_tickets):
        with open(ruta_tickets, "r", encoding="utf-8") as f:
            try:
                tickets = json.load(f)
            except json.JSONDecodeError:
                tickets = []

    ticket = {
        "id_ticket": f"INC-{str(uuid.uuid4())[:8].upper()}",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "resumen": resumen,
        "prioridad": prioridad,
        "sistema": sistema,
        "plan_accion": plan_accion,
    }
    tickets.append(ticket)

    with open(ruta_tickets, "w", encoding="utf-8") as f:
        json.dump(tickets, f, indent=2, ensure_ascii=False)

    return ticket
