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
```

## Montaje desde cero

### Requisitos

- Python 3.10 o superior.
- Docker Desktop con Docker Compose.
- [Ollama](https://ollama.com/) instalado y en ejecución.

### 1. Descargar el proyecto e instalar dependencias

Desde PowerShell:

```powershell
git clone https://github.com/gonzaloa006/proyecto-evaluacion-1-mia.git
cd proyecto-evaluacion-1-mia
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Iniciar los servicios locales

Inicia Qdrant desde la raíz del proyecto:

```powershell
docker compose up -d
```

Descarga los modelos que usa Ollama:

```powershell
ollama pull gemma3:4b
ollama pull nomic-embed-text
ollama list
```

Comprueba que Docker Desktop y Ollama sigan ejecutándose. Qdrant usa `localhost:6333` y Ollama `http://localhost:11434`.

### 3. Entrenar el clasificador y preparar RAG

El entrenamiento genera el dataset sintético de 600 filas con la semilla fija `42`, compara cuatro clasificadores y guarda el mejor modelo y sus métricas:

```powershell
python src\ml_train.py
```

Los archivos se generan en `data\incidencias_ml.csv`, `models\modelo_prioridad.joblib` y `results\metricas_ml.json`.

Indexa los manuales de `data\docs_rag\` en Qdrant:

```powershell
python src\rag_ingest.py
```

### 4. Ejecutar el agente

Ejemplo de consulta:

```powershell
python src\agent.py "Caida total de VPN y no puedo conectarme a reunion urgente con cliente" --sistema VPN --vip 1 --afectados 12 --hora 10
```

El agente combina la predicción ML, los fragmentos recuperados de los manuales y Ollama. Por defecto registra el ticket en `results\tickets_registrados.json`.

### 5. Repetir experimentos y pruebas

```powershell
python experiments\exp_prompting.py
python experiments\bateria_tests.py
```

El experimento compara temperaturas y semillas (`42` y `99`) y escribe `results\exp_prompting.json`. La batería ejecuta cuatro escenarios reproducibles y guarda sus predicciones y resumen en `results\bateria_tests.json`. La consulta individual más reciente se guarda en `results\ultima_prueba.json`.

El dataset, los manuales RAG, el código, el modelo entrenado y los resultados de referencia están incluidos en el repositorio. Los datos locales de Qdrant y los entornos virtuales no se versionan; se regeneran al seguir estos pasos.