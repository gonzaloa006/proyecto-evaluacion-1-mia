# Documento de Medición, Experimentación y Evaluación — Gestor de Incidencias IA

## 1. Datos Utilizados en el Modelo de Machine Learning
- **Archivo:** `data/incidencias_ml.csv` (600 registros generados de forma reproducible con `RANDOM_SEED = 42` en `src/ml_train.py`).
- **Variables de entrada (features):**
  - `texto_incidencia` (texto libre): descripción reportada por el usuario, vectorizada con `TfidfVectorizer(max_features=120, ngram_range=(1, 2))`.
  - `sistema` (categórica): `VPN`, `Correo`, `ERP`, `Hardware`, `Red`, codificada mediante `OneHotEncoder`.
  - `usuario_vip` (binaria `0/1`), `usuarios_afectados` (entero) y `hora_reporte` (entero `0–23`), escaladas mediante `StandardScaler`.
- **Variable objetivo (`prioridad`):** Clasificación multiclase con tres niveles (`Baja`, `Media`, `Alta`).
- **Partición Train / Test:** División estratificada **80 % entrenamiento (480 filas) / 20 % test (120 filas)** (`stratify=y`, `random_state=42`) para garantizar que el conjunto de evaluación esté completamente separado y mantenga la proporción de clases.

### Análisis de Desbalanceo de Clases
La distribución del dataset reproduce el desbalanceo habitual de un servicio Helpdesk real:
- **Baja:** 325 registros (**54,2 %**) — 65 en test.
- **Media:** 195 registros (**32,5 %**) — 39 en test.
- **Alta:** 80 registros (**13,3 %**) — 16 en test.

**Impacto en las métricas:** Dado que la clase crítica `Alta` representa solo el 13,3 % de los casos, un clasificador trivial que ignorase las incidencias críticas obtendría igualmente un `86,7 %` de *accuracy*. Por ello, la selección del modelo no se basa únicamente en *accuracy*, sino en **F1-Score macro** y especialmente en el **Recall y F1 de la clase `Alta`**, ya que un falso negativo en una incidencia crítica (clasificarla como `Media` o `Baja`) incumpliría el SLA de 15 minutos y dejaría bloqueada la operación.

---

## 2. Evaluación de Modelos de Clasificación (Conjunto de Test, n = 120)

| Modelo | Accuracy | Precision (macro) | Recall (macro) | F1-Score (macro) | F1 Clase `Alta` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Regresión Logística** | 0,9833 | 0,9837 | 0,9583 | 0,9694 | 0,9333 |
| **Árbol de Decisión (`max_depth=8`)** | 0,9833 | 0,9837 | 0,9583 | 0,9694 | 0,9333 |
| **Random Forest (`n_estimators=150`)** | **1,0000** | **1,0000** | **1,0000** | **1,0000** | **1,0000** |
| **Red Neuronal (`MLPClassifier 64x32`)** | 1,0000 | 1,0000 | 1,0000 | 1,0000 | 1,0000 |

### Matrices de Confusión (Orden: `['Baja', 'Media', 'Alta']`)

**Regresión Logística y Árbol de Decisión:**
```text
              Pred: Baja   Pred: Media   Pred: Alta
Real: Baja         65            0            0
Real: Media         0           39            0
Real: Alta          0            2           14