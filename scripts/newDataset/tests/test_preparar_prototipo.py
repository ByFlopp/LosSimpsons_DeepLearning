"""Pruebas de preparar_prototipo.py: la muestra de test que baja de Kaggle es la que elegiría el notebook.

No necesitan red, GPU ni el dataset: usan una partición de juguete.
    .venv-gpu/Scripts/python.exe -m pytest scripts/newDataset/tests/test_preparar_prototipo.py -q
"""

import os
import sys
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"

import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import preparar_prototipo as P  # noqa: E402

pytest.importorskip("torch")
from pipeline_comun import identificacion  # noqa: E402


def particion_de_juguete():
    # «lou» es prefijo de «louie»: el orden tiene que ser el de las rutas, no el del texto
    personajes = ["lou", "louie", "bart_simpson", "rod_flanders", "rod"]
    conjuntos = ["train", "val", "test", "test", "train", "test"]
    return {
        (p, f"{p}_{i:04d}.jpg"): conjuntos[(i + j) % len(conjuntos)]
        for j, p in enumerate(personajes)
        for i in range(1, 13)
    }


@pytest.mark.parametrize("semilla", [42, 7])
def test_muestra_coincide_con_imagenes_de_test(tmp_path, semilla):
    particion = particion_de_juguete()
    for personaje, archivo in particion:
        (tmp_path / personaje).mkdir(exist_ok=True)
        (tmp_path / personaje / archivo).touch()
    modelo = {"particion": particion}
    n = 9

    esperadas = identificacion.imagenes_de_test(modelo, tmp_path, n, semilla)
    muestra = P.muestra_de_test(particion, n, semilla)

    assert [(r.parent.name, r.name) for r in esperadas] == muestra
    assert all(particion[clave] == "test" for clave in muestra)


def test_archivos_de_modelo_son_los_que_carga_el_prototipo():
    nombres = {nombre for _, nombre in P.archivos_de_modelo()}
    for modelo in identificacion.MODELOS.values():
        assert f"{modelo['nombre']}.keras" in nombres
        assert f"{modelo['nombre']}_particion.csv" in nombres
    assert {destino.parent.parent.name for destino, _ in P.archivos_de_modelo()} == {
        m["carpeta"] for m in identificacion.MODELOS.values()
    }
