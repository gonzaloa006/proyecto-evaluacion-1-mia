# Proyecto evaluacion 1 MIA

Gestor de incidencias IT con agente, RAG local (Qdrant) y clasificación ML.

Sistema agéntico de triaje y resolución de incidencias técnicas (Helpdesk IT) que combina:
- **Clasificación ML (`scikit-learn`)**: pipeline con TF-IDF, codificación categórica, escalado numérico y comparativa de modelos (*Regresión Logística*, *Árbol de Decisión*, *Random Forest* y *Red Neuronal MLP*) con semilla fija (`RANDOM_SEED = 42`).
- **RAG local (`Qdrant` + `Ollama`)**: fragmentación (*chunking*) de manuales internos y políticas de SLA, *embeddings* locales con `nomic-embed-text` y recuperación vectorial por similitud coseno.
- **Agente orquestador (`gemma3:4b` en Ollama)**: *system prompt*, ejemplos *few-shot*, salida JSON estructurada, registro de tickets y scripts reproducibles de experimentación y pruebas.

---

## Estructura del proyecto

```text
gestor-incidencias-ia/
├── data/
│   ├── docs_rag/              # Manuales IT y políticas de SLA (.md)
│   └── incidencias_ml.csv     # Dataset etiquetado de incidencias (600 filas)
├── src/
│   ├── config.py              # Parámetros globales (seed, temperature, chunking, rutas)
│   ├── ml_train.py            # Generación/carga de datos, entrenamiento y métricas ML
│   ├── rag_ingest.py          # Chunking, embeddings con nomic-embed-text e ingesta en Qdrant
│   ├── tools.py               # Herramientas: ML, búsqueda RAG y registro de tickets
│   └── agent.py               # Agente con system prompt, few-shot y salida JSON
├── experiments/
│   ├── exp_prompting.py       # Comparativa de seed y temperature (0.0 vs 0.8)
│   └── bateria_tests.py       # Batería reproducible de escenarios de prueba
├── models/                    # Modelo ML serializado (.joblib)
├── results/                   # Salidas JSON de métricas, experimentos y pruebas
├── docs/
│   ├── Decisiones.md          # Justificación técnica de decisiones
│   └── Medicion.md            # Métricas, escenarios y análisis de resultados
├── docker-compose.yml         # Servicio Qdrant en contenedor
└── requirements.txt