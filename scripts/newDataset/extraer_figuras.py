"""Extrae a `docs/figuras/` figuras que solo existen en las salidas guardadas de los notebooks de entrenamiento.

El informe y la presentación del EFT necesitan la matriz de confusión de cada red y ejemplos de predicción sobre
imágenes de test, pero esas figuras están embebidas en base64 en las salidas de los notebooks. Este script las
copia tal cual, **sin ejecutar nada** y sin modificar los notebooks. Busca cada celda por su `id` (no por su
posición) y comprueba la primera línea de su código, así que se puede repetir después de otra corrida.

Uso, desde la raíz del repositorio:
    .venv-gpu/Scripts/python.exe scripts/newDataset/extraer_figuras.py
"""

import base64
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
DESTINO = RAIZ / "docs" / "figuras"
CNN = RAIZ / "CNN" / "notebooks" / "LosSimpsons_GPU_4060M.ipynb"
MLP = RAIZ / "PMC" / "notebooks" / "LosSimpsons_GPU_4060M.ipynb"

# (notebook, id de la celda, primera línea esperada, número de figura dentro de la celda, archivo de destino)
FIGURAS = [
    (CNN, "cnn-ea7c5b56", "from sklearn.metrics import confusion_matrix", 0, "matriz_confusion_cnn.png"),
    (MLP, "ea7c5b56", "from sklearn.metrics import confusion_matrix", 0, "matriz_confusion_mlp.png"),
    (CNN, "cnn-8ac5ce95", "def mostrar_ejemplos(indices, titulo, filas=2, columnas=5):", 0, "aciertos_cnn.png"),
    (CNN, "cnn-8d809ece", "# Errores según el criterio de acierto", 0, "errores_cnn.png"),
    (CNN, "cnn-d04c933d", "# Muestra aleatoria sin seleccionar", 0, "muestra_test_cnn.png"),
]


def figuras_de_celda(celda):
    return [
        salida["data"]["image/png"]
        for salida in celda.get("outputs", [])
        if "image/png" in salida.get("data", {})
    ]


def main():
    DESTINO.mkdir(parents=True, exist_ok=True)
    cuadernos = {}
    for cuaderno, id_celda, primera_linea, numero, archivo in FIGURAS:
        if cuaderno not in cuadernos:
            cuadernos[cuaderno] = {
                c.get("id"): (i, c) for i, c in enumerate(json.loads(cuaderno.read_text(encoding="utf-8"))["cells"])
            }
        posicion, celda = cuadernos[cuaderno][id_celda]
        codigo = "".join(celda["source"]).lstrip()
        if not codigo.startswith(primera_linea):
            raise ValueError(f"La celda {id_celda} de {cuaderno.relative_to(RAIZ)} ya no empieza con «{primera_linea}»")
        figuras = figuras_de_celda(celda)
        if numero >= len(figuras):
            raise ValueError(f"La celda {id_celda} tiene {len(figuras)} figuras guardadas: ¿se ejecutó el notebook?")
        datos = base64.b64decode("".join(figuras[numero]) if isinstance(figuras[numero], list) else figuras[numero])
        (DESTINO / archivo).write_bytes(datos)
        print(f"{archivo:26} <- {cuaderno.relative_to(RAIZ)}, celda {posicion} ({id_celda}), {len(datos) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
