import argparse
import json
import sys
import ollama

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from config import (
    OLLAMA_BASE_URL,
    LLM_MODEL,
    LLM_TEMPERATURE,
    RANDOM_SEED,
    TOP_K,
)
from tools import (
    clasificar_prioridad_ml,
    buscar_manual_rag,
    registrar_ticket,
)

SYSTEM_PROMPT = """Eres un agente de soporte tecnico (Helpdesk IT).
Tu trabajo es analizar incidencias, apoyarte en la clasificacion del modelo ML y en los fragmentos recuperados del manual (RAG), y responder SIEMPRE en JSON valido con esta estructura exacta:
{
  "prioridad_final": "Baja | Media | Alta",
  "sistema_detectado": "VPN | Correo | ERP | Hardware | Red",
  "sla_resumen": "tiempo de respuesta y resolucion segun manual",
  "pasos_resolucion": ["paso 1", "paso 2"],
  "requiere_escalado": true,
  "aviso_contexto": "indica si falta informacion en los manuales o si hay ambiguedad"
}

Reglas estrictas:
- No inventes pasos ni politicas que no aparezcan en los fragmentos RAG proporcionados.
- Si los fragmentos RAG no cubren el problema o son ambiguos, reflejalo en 'aviso_contexto' y se prudente.
- Responde unicamente con el objeto JSON, sin bloques markdown ni texto adicional.
"""

FEW_SHOT_EXAMPLES = [
    {
        "role": "user",
        "content": (
            "Incidencia: 'No puedo sincronizar el calendario en el movil desde esta manana'\n"
            "Prediccion ML: {'prioridad_ml': 'Media', 'probabilidades': {'Baja': 0.05, 'Media': 0.88, 'Alta': 0.07}}\n"
            "Contexto RAG:\n[03_manual_correo_seguridad.md] Lentitud o fallo de sincronizacion de correo: "
            "Comprobar estado del servidor, limpiar cache OST y si es movil, eliminar y volver a anadir cuenta."
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps({
            "prioridad_final": "Media",
            "sistema_detectado": "Correo",
            "sla_resumen": "Primera respuesta en 2 horas; resolucion objetivo en 8 horas laborables.",
            "pasos_resolucion": [
                "Comprobar el estado del servicio de correo.",
                "Si ocurre en el dispositivo movil, eliminar y volver a anadir la cuenta corporativa."
            ],
            "requiere_escalado": False,
            "aviso_contexto": "Contexto encontrado en manual de correo."
        }, ensure_ascii=False),
    },
]


def _extraer_json(texto: str) -> dict:
    limpio = texto.replace("\ufeff", "").strip()
    if limpio.startswith("`"):
        lineas = [l for l in limpio.splitlines() if not l.strip().startswith("`")]
        limpio = "\n".join(lineas).strip()
    inicio = limpio.find("{")
    fin = limpio.rfind("}")
    if inicio != -1 and fin != -1 and fin > inicio:
        limpio = limpio[inicio:fin + 1]
    return json.loads(limpio)


def ejecutar_agente(
    consulta: str,
    sistema: str = "Red",
    usuario_vip: int = 0,
    usuarios_afectados: int = 1,
    hora_reporte: int = 12,
    temperature: float = LLM_TEMPERATURE,
    seed: int = RANDOM_SEED,
    top_k: int = TOP_K,
    guardar_ticket: bool = True,
) -> dict:
    resultado_ml = clasificar_prioridad_ml(
        texto_incidencia=consulta,
        sistema=sistema,
        usuario_vip=usuario_vip,
        usuarios_afectados=usuarios_afectados,
        hora_reporte=hora_reporte,
    )

    query_rag = f"{consulta} | prioridad {resultado_ml['prioridad_ml']} | sistema {sistema}"
    fragmentos_rag = buscar_manual_rag(consulta=query_rag, top_k=top_k)

    contexto_texto = "\n".join(
        f"[{f['fuente']} | score={f['score']}] {f['texto']}" for f in fragmentos_rag
    ) or "Sin fragmentos recuperados."

    mensaje_usuario = (
        f"Incidencia: '{consulta}'\n"
        f"Sistema indicado: {sistema} | VIP: {usuario_vip} | Afectados: {usuarios_afectados} | Hora: {hora_reporte}\n"
        f"Prediccion ML: {json.dumps(resultado_ml, ensure_ascii=False)}\n"
        f"Contexto RAG:\n{contexto_texto}"
    )

    cliente = ollama.Client(host=OLLAMA_BASE_URL)
    mensajes = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *FEW_SHOT_EXAMPLES,
        {"role": "user", "content": mensaje_usuario},
    ]

    respuesta = cliente.chat(
        model=LLM_MODEL,
        messages=mensajes,
        options={
            "temperature": temperature,
            "seed": seed,
        },
    )

    contenido_raw = respuesta["message"]["content"].replace("\ufeff", "")
    try:
        salida_estructurada = _extraer_json(contenido_raw)
    except json.JSONDecodeError:
        salida_estructurada = {
            "prioridad_final": resultado_ml["prioridad_ml"],
            "sistema_detectado": sistema,
            "sla_resumen": "Revisar politica SLA manualmente.",
            "pasos_resolucion": [contenido_raw.strip()],
            "requiere_escalado": resultado_ml["prioridad_ml"] == "Alta",
            "aviso_contexto": "El modelo no devolvio JSON estricto; se encapsulo la respuesta raw.",
        }

    ticket = None
    if guardar_ticket:
        ticket = registrar_ticket(
            resumen=consulta,
            prioridad=salida_estructurada.get("prioridad_final", resultado_ml["prioridad_ml"]),
            sistema=salida_estructurada.get("sistema_detectado", sistema),
            plan_accion="; ".join(salida_estructurada.get("pasos_resolucion", [])),
        )

    return {
        "consulta": consulta,
        "ml": resultado_ml,
        "rag_top_k": fragmentos_rag,
        "respuesta_agente": salida_estructurada,
        "raw_llm": contenido_raw,
        "ticket": ticket,
        "parametros_llm": {"model": LLM_MODEL, "temperature": temperature, "seed": seed},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Agente de soporte tecnico con ML y RAG.")
    parser.add_argument("consulta", type=str, help="Descripcion de la incidencia")
    parser.add_argument("--sistema", type=str, default="VPN")
    parser.add_argument("--vip", type=int, default=1)
    parser.add_argument("--afectados", type=int, default=1)
    parser.add_argument("--hora", type=int, default=10)
    parser.add_argument("--temp", type=float, default=LLM_TEMPERATURE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    salida = ejecutar_agente(
        consulta=args.consulta,
        sistema=args.sistema,
        usuario_vip=args.vip,
        usuarios_afectados=args.afectados,
        hora_reporte=args.hora,
        temperature=args.temp,
        seed=args.seed,
    )
    print(json.dumps(salida, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
