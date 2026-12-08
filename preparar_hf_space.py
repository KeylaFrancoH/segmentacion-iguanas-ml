"""Copia a hf_space/ lo que necesita la interfaz en Hugging Face y, si se pide, lo sube.

Uso (entorno iguanas-ml, después de la fase B del cuaderno 03):
    python preparar_hf_space.py                       # solo prepara la carpeta hf_space/
    python preparar_hf_space.py usuario/nombre-space  # además la sube al Space

Para subir hace falta haber iniciado sesión una vez con:  hf auth login
"""
import shutil
import sys
from pathlib import Path

import funciones as F

DESTINO = F.PROYECTO / "hf_space"

ARCHIVOS = [
    F.PROYECTO / "funciones.py",
    F.PROYECTO / "interfaz.py",
    F.MODELO_FINAL,
    F.CONFIG_FINAL,
    F.CATALOGO,                          # para avisar si una foto subida ya está en el dataset
    F.RUTA_PRUEBA / "registro.json",     # solo si ya se hizo la prueba final
    F.RUTA_PRUEBA / "resumen.csv",
]


def preparar():
    if not F.MODELO_FINAL.exists():
        sys.exit("Falta BIOS_resultados/modelo_final.joblib: ejecuta la fase B del cuaderno 03.")
    for origen in ARCHIVOS:
        if not origen.exists():
            continue
        destino = DESTINO / origen.relative_to(F.PROYECTO)
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origen, destino)
        print(f"copiado {origen.relative_to(F.PROYECTO)}")
    print(f"\nCarpeta lista: {DESTINO}")


def subir(repo_id):
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(folder_path=str(DESTINO), repo_id=repo_id, repo_type="space",
                      commit_message="Actualizar interfaz y modelo final")
    print(f"Subido a https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    preparar()
    if len(sys.argv) > 1:
        subir(sys.argv[1])
