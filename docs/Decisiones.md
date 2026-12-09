# Documento de Decisiones Técnicas — Gestor de Incidencias IA

## 1. Estrategia de Chunking y Recuperación RAG
- **Decisión:** Fragmentación por caracteres con `CHUNK_SIZE = 400`, solapamiento `CHUNK_OVERLAP = 50` (12,5 %), corte preferente en saltos de línea (`\n`) tras superar el 50 % del bloque y recuperación de `TOP_K = 3` fragmentos en Qdrant (`src/rag_ingest.py`).
- **Justificación:**
  - Los manuales internos (`data/docs_rag/*.md`) están estructurados en procedimientos y políticas de SLA cortos. Con `400` caracteres por fragmento (4 chunks por documento, 16 en total), cada guía o nivel de SLA queda contenido de forma coherente sin mezclar secciones de distintos sistemas.
  - Un tamaño de bloque excesivo diluiría la similitud semántica al combinar temas dispares en un mismo vector; un tamaño demasiado pequeño fragmentaría los pasos operativos.
  - El solapamiento de `50` caracteres conserva el contexto de borde cuando un procedimiento cruza el límite entre dos fragmentos.
  - Recuperar `TOP_K = 3` permite obtener tanto el procedimiento técnico asociado al sistema/incidencia como la política de SLA aplicable sin saturar la ventana de contexto del modelo local.

## 2. Modelo de Embeddings Local y Base Vectorial
- **Decisión:** Uso de `nomic-embed-text` en Ollama (vectores de **768 dimensiones**) almacenados en Qdrant con distancia **Coseno** (`manuales_incidencias`).
- **Justificación:**
  - Permite una ejecución 100 % local, reproducible y sin dependencia de servicios externos ni costes por consulta.
  - Los 768 dimensiones de `nomic-embed-text` ofrecen mejor discriminación semántica en español técnico que embeddings compactos de menor dimensionalidad.
  - La similitud **Coseno** normaliza la magnitud de los vectores y evita sesgos por diferencia de longitud entre fragmentos breves de SLA y procedimientos más extensos.

## 3. Selección del LLM y Control de Prompting
- **Decisión:** Modelo local `gemma3:4b` en Ollama con `temperature = 0.0`, `seed = 42`, *system prompt* restrictivo, un ejemplo *few-shot* y salida estructurada en JSON (`src/agent.py`).
- **Justificación:**
  - **`gemma3:4b`:** Equilibrio adecuado entre tamaño en memoria (~3,3 GB) y capacidad de seguimiento de instrucciones en español sobre hardware local.
  - **`temperature = 0.0` y `seed = 42`:** En soporte técnico y triaje de incidencias se prioriza el determinismo y la trazabilidad frente a la variación creativa. La temperatura `0.0` y la semilla fija facilitan repetir experimentos y comprobar la estabilidad del sistema.
  - **System prompt + Few-shot + JSON:** Restringe al modelo a usar únicamente la información recuperada en el contexto RAG, obliga a explicitar ausencias o ambigüedades en `aviso_contexto` y estandariza el formato de salida para su consumo automático y registro de tickets.

## 4. Pipeline y Elección del Modelo de Machine Learning
- **Decisión:** Pipeline de `scikit-learn` con `TfidfVectorizer(max_features=120, ngram_range=(1, 2))` para `texto_incidencia`, `OneHotEncoder` para `sistema` y `StandardScaler` para `usuario_vip`, `usuarios_afectados` y `hora_reporte`, seleccionando **`Random_Forest`** (`n_estimators=150`, `random_state=42`) tras comparar *Regresión Logística*, *Árbol de Decisión* y *Red Neuronal MLP* (`src/ml_train.py`).
- **Justificación:**
  - Combinar representación textual TF-IDF (unigramas y bigramas) con variables numéricas y categóricas refleja que la criticidad de una incidencia depende tanto del síntoma como del impacto operativo (`usuarios_afectados`, `usuario_vip`, `sistema`).
  - `Random_Forest` obtuvo `Accuracy = 1,0000` y `F1_Alta = 1,0000` en el conjunto de test estratificado (80/20), evitando los 2 falsos negativos de la clase crítica `Alta` que cometieron *Regresión Logística* y *Árbol de Decisión* (`F1_Alta = 0,9333`).
  - Frente a `MLPClassifier` (que también logró `1,0000` en test), `Random_Forest` aporta agregación por votación de árboles sin sensibilidad a hiperparámetros de optimización iterativa ni escalas de activación.

## 5. Reparto de Responsabilidades entre Herramientas y Agente
- **Decisión:** Dividir la ejecución en tres herramientas especializadas (`clasificar_prioridad_ml`, `buscar_manual_rag` y `registrar_ticket` en `src/tools.py`) coordinadas por `ejecutar_agente` (`src/agent.py`).
- **Justificación:**
  - `clasificar_prioridad_ml` aporta la estimación cuantitativa de prioridad a partir de datos estructurados y texto.
  - `buscar_manual_rag` recupera los fragmentos relevantes de Qdrant usando la consulta enriquecida con la prioridad predicha y el sistema.
  - El LLM redacta el plan de acción y el SLA en formato JSON acotado a los fragmentos recuperados, y `registrar_ticket` persiste el resultado en `results/tickets_registrados.json`.