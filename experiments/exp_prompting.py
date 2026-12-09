import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from agent import ejecutar_agente
from config import RESULTS_DIR


def main() -> None:
    consulta = "Caida total de VPN y no puedo conectarme a reunion urgente con cliente"
    configuraciones = [
        {"nombre": "temp0_seed42_run1", "temperature": 0.0, "seed": 42},
        {"nombre": "temp0_seed42_run2", "temperature": 0.0, "seed": 42},
        {"nombre": "temp08_seed42", "temperature": 0.8, "seed": 42},
        {"nombre": "temp08_seed99", "temperature": 0.8, "seed": 99},
    ]

    resultados = []
    for cfg in configuraciones:
        out = ejecutar_agente(
            consulta=consulta,
            sistema="VPN",
            usuario_vip=1,
            usuarios_afectados=12,
            hora_reporte=10,
            temperature=cfg["temperature"],
            seed=cfg["seed"],
            guardar_ticket=False,
        )
        resultados.append({
            "configuracion": cfg["nombre"],
            "temperature": cfg["temperature"],
            "seed": cfg["seed"],
            "respuesta_agente": out["respuesta_agente"],
        })
        print(f"[{cfg['nombre']}] prioridad={out['respuesta_agente'].get('prioridad_final')} | escalado={out['respuesta_agente'].get('requiere_escalado')}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    ruta_out = os.path.join(RESULTS_DIR, "exp_prompting.json")
    with open(ruta_out, "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)
    print(f"Experimento de prompting guardado en: {ruta_out}")


if __name__ == "__main__":
    main()
