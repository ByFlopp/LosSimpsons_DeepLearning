"""Deja listo `notebooks/Identificar_personaje.ipynb` en un equipo que no entrenó los modelos.

1. **Modelos.** Descarga los modelos finales (`cnn_final.*` y `mlp_final.*`) del Release de GitHub del repositorio
   a `CNN/models_gpu/newDataset/` y `PMC/models_gpu/newDataset/`. No pide cuenta: el repositorio es público. Los
   mismos archivos están en Kaggle Models (`diegopyll/los-simpsons-clasificador`). Si ya están, no los toca.
2. **Muestra de test (opcional, `--muestra N`).** Descarga del dataset de Kaggle las N imágenes originales de test
   que elegiría la galería del notebook con el dataset completo (semilla 42), con la estructura `<personaje>/<archivo>`.
   Así el prototipo compara con la carpeta y el conjunto sin bajar los 6,6 GB. Necesita la CLI de Kaggle con sesión
   iniciada (`kaggle auth login`).

Uso, desde la raíz del repositorio:
    .venv-gpu/Scripts/python.exe scripts/newDataset/preparar_prototipo.py
    .venv-gpu/Scripts/python.exe scripts/newDataset/preparar_prototipo.py --muestra 12

Después, si se bajó la muestra, el notebook la usa con la variable de entorno `SIMPSONS_DATASET` apuntando a la
carpeta que indica el script. Si Windows bloquea `kaggle.exe` («Una directiva de Control de aplicaciones bloqueó
este archivo»), `--kaggle-python` usa el intérprete que tiene instalado el paquete `kaggle` (en pipx,
`%LOCALAPPDATA%/pipx/pipx/venvs/kaggle/Scripts/python.exe`).
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
REPOSITORIO = "ByFlopp/LosSimpsons_DeepLearning"
ETIQUETA_RELEASE = "modelos-v1"
DATASET_KAGGLE = "diegopyll/los-simpsons-dataset"
MODELOS = {"CNN": "cnn_final", "PMC": "mlp_final"}
SUFIJOS = (".keras", ".json", "_entrada.py", "_particion.csv")


def archivos_de_modelo():
    """(carpeta de destino, nombre del archivo) de cada archivo de los dos modelos finales."""
    return [
        (RAIZ / carpeta / "models_gpu" / "newDataset", nombre + sufijo)
        for carpeta, nombre in MODELOS.items()
        for sufijo in SUFIJOS
    ]


def descargar_modelos(etiqueta=ETIQUETA_RELEASE, forzar=False):
    for destino, nombre in archivos_de_modelo():
        ruta = destino / nombre
        if ruta.is_file() and not forzar:
            print(f"Ya está    : {ruta.relative_to(RAIZ)}")
            continue
        destino.mkdir(parents=True, exist_ok=True)
        url = f"https://github.com/{REPOSITORIO}/releases/download/{etiqueta}/{nombre}"
        temporal = ruta.with_name(ruta.name + ".parcial")
        with urllib.request.urlopen(url, timeout=120) as respuesta, open(temporal, "wb") as archivo:
            shutil.copyfileobj(respuesta, archivo)
        temporal.replace(ruta)
        print(f"Descargado : {ruta.relative_to(RAIZ)} ({ruta.stat().st_size / 1e6:.1f} MB)")


def leer_particion(ruta):
    with open(ruta, newline="", encoding="utf-8") as archivo:
        return {(fila["personaje"], fila["archivo"]): fila["conjunto"] for fila in csv.DictReader(archivo)}


def muestra_de_test(particion, n, semilla=42):
    """Las `n` primeras originales de test en el orden en que las recorre `identificacion.imagenes_de_test` con
    esa semilla: con el dataset completo, son las que elige la galería del notebook."""
    candidatas = sorted(clave for clave, conjunto in particion.items() if conjunto == "test")
    orden = np.random.default_rng(semilla).permutation(len(candidatas))
    return [candidatas[i] for i in orden[:n]]


def comando_kaggle(python_kaggle=None):
    if python_kaggle:
        return [str(python_kaggle), "-m", "kaggle.cli"]
    ejecutable = shutil.which("kaggle")
    if ejecutable is None:
        sys.exit("No se encontró la CLI de Kaggle: instálala con `pipx install kaggle` o usa --kaggle-python.")
    return [ejecutable]


def descargar_muestra(n, destino, python_kaggle=None, semilla=42):
    particion = leer_particion(RAIZ / "CNN" / "models_gpu" / "newDataset" / "cnn_final_particion.csv")
    kaggle = comando_kaggle(python_kaggle)
    for personaje, archivo in muestra_de_test(particion, n, semilla):
        carpeta = destino / personaje
        if (carpeta / archivo).is_file():
            print(f"Ya está    : {personaje}/{archivo}")
            continue
        carpeta.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(
                [*kaggle, "datasets", "download", DATASET_KAGGLE, "-f", f"{personaje}/{archivo}", "-p", str(carpeta), "-q"],
                check=True, capture_output=True, text=True,
            )
        except OSError as error:
            sys.exit(f"No se pudo ejecutar la CLI de Kaggle ({error}). Prueba con --kaggle-python.")
        # La CLI conserva la subcarpeta del archivo dentro del dataset
        anidado = carpeta / personaje / archivo
        if anidado.is_file():
            anidado.replace(carpeta / archivo)
            (carpeta / personaje).rmdir()
        print(f"Descargado : {personaje}/{archivo}")
    print(f"\nMuestra lista en {destino}. Para que el notebook la use:")
    print(f'  PowerShell: $env:SIMPSONS_DATASET = "{destino}"')
    print(f'  bash      : export SIMPSONS_DATASET="{destino}"')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sin-modelos", action="store_true", help="no descargar los modelos")
    parser.add_argument("--forzar", action="store_true", help="descargar los modelos aunque ya estén")
    parser.add_argument("--etiqueta", default=ETIQUETA_RELEASE, help="etiqueta del Release de GitHub")
    parser.add_argument("--muestra", type=int, default=0, help="cuántas originales de test bajar de Kaggle")
    parser.add_argument(
        "--destino", type=Path,
        default=Path(os.environ.get("SIMPSONS_DATASET", Path.home() / "Desktop" / "simpsons_muestra_test")),
        help="carpeta de la muestra (por defecto SIMPSONS_DATASET o ~/Desktop/simpsons_muestra_test)",
    )
    parser.add_argument("--kaggle-python", type=Path, help="intérprete con el paquete kaggle, si kaggle.exe no corre")
    args = parser.parse_args()

    if not args.sin_modelos:
        descargar_modelos(args.etiqueta, args.forzar)
    if args.muestra > 0:
        descargar_muestra(args.muestra, args.destino, args.kaggle_python)


if __name__ == "__main__":
    main()
