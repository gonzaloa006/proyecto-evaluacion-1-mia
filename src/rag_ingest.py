import glob
import os
import uuid
import ollama
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from config import (
    OLLAMA_BASE_URL,
    EMBEDDING_MODEL,
    QDRANT_HOST,
    QDRANT_PORT,
    COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    DOCS_RAG_DIR,
)


def dividir_en_chunks(texto: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Chunking por caracteres con solapamiento respetando saltos de linea cuando es posible."""
    texto = texto.strip()
    if not texto:
        return []

    chunks = []
    inicio = 0
    longitud = len(texto)

    while inicio < longitud:
        fin = min(inicio + chunk_size, longitud)
        if fin < longitud:
            salto = texto.rfind("\n", inicio, fin)
            if salto > inicio + int(chunk_size * 0.5):
                fin = salto
        fragmento = texto[inicio:fin].strip()
        if fragmento:
            chunks.append(fragmento)
        if fin >= longitud:
            break
        inicio = max(fin - overlap, inicio + 1)

    return chunks


def obtener_embedding(cliente_ollama: ollama.Client, texto: str) -> list[float]:
    respuesta = cliente_ollama.embeddings(model=EMBEDDING_MODEL, prompt=texto)
    return respuesta["embedding"]


def indexar_documentos(chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> None:
    cliente_ollama = ollama.Client(host=OLLAMA_BASE_URL)
    cliente_qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    archivos = sorted(glob.glob(os.path.join(DOCS_RAG_DIR, "*.md")))
    if not archivos:
        raise FileNotFoundError(f"No se encontraron archivos .md en {DOCS_RAG_DIR}")

    # Obtener dimension real del modelo de embeddings local
    vector_prueba = obtener_embedding(cliente_ollama, "prueba de dimension")
    dim = len(vector_prueba)
    print(f"Modelo de embeddings: {EMBEDDING_MODEL} (dimension={dim})")
    print(f"Parametros de chunking: chunk_size={chunk_size}, overlap={overlap}")

    if cliente_qdrant.collection_exists(COLLECTION_NAME):
        cliente_qdrant.delete_collection(COLLECTION_NAME)

    cliente_qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    puntos = []
    for ruta in archivos:
        nombre_archivo = os.path.basename(ruta)
        with open(ruta, "r", encoding="utf-8") as f:
            contenido = f.read()

        fragmentos = dividir_en_chunks(contenido, chunk_size=chunk_size, overlap=overlap)
        print(f"  - {nombre_archivo}: {len(fragmentos)} chunks")

        for idx, frag in enumerate(fragmentos):
            vector = obtener_embedding(cliente_ollama, frag)
            puntos.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={
                        "fuente": nombre_archivo,
                        "chunk_id": idx,
                        "texto": frag,
                    },
                )
            )

    cliente_qdrant.upsert(collection_name=COLLECTION_NAME, points=puntos)
    print(f"\nIndexacion completada: {len(puntos)} chunks almacenados en Qdrant ('{COLLECTION_NAME}').")


if __name__ == "__main__":
    indexar_documentos()
