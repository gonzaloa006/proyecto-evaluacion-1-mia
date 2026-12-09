# Guía de Montaje y Ejecución desde Cero (Windows PowerShell)

## 1. Requisitos previos del entorno
- **Python 3.10 o superior** (comprobado con Python 3.13).
- **Docker Desktop** activo en Windows para ejecutar Qdrant en `localhost:6333`.
- **Ollama** instalado y en ejecución (`http://localhost:11434`).

Descarga los modelos locales necesarios en Ollama:
```powershell
ollama pull gemma3:4b
ollama pull nomic-embed-text
ollama list