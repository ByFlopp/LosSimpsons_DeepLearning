"""Identificar al personaje de una imagen con los modelos finales y explicar qué tan confiable es la respuesta.

Lo usa `notebooks/Identificar_personaje.ipynb`. Reúne en un solo lugar lo que deja cada corrida:

- el modelo final y su preparación de la entrada (`models_gpu/newDataset/<nombre>.*`, que escribe la celda
  «Selección del modelo final» de cada notebook);
- el umbral de revisión elegido en validación y las cifras de test (`resultados/newDataset/GPU/*.json`);
- las métricas por personaje y las confusiones más frecuentes en test (`metricas_por_clase_test.csv` y
  `confusiones_test.csv`, tomadas de las salidas de esos mismos notebooks).

El preprocesamiento es el del entrenamiento: la imagen completa en RGB, redimensionada con interpolación bilineal
a la resolución del modelo; el resto lo hace `<nombre>_entrada.py` (la CNN recibe la imagen tal cual y el MLP sus
descriptores de color).
"""

import csv
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageOps

from .prediccion import nombre_legible, rotulo

EXTENSIONES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MARCAS_VARIANTE = ("__alterada", "__parecida")
COLOR_ACEPTADA = "#1b7f3b"
COLOR_REVISION = "#d68910"
COLOR_BAJA = "#c0392b"
# Bajo este margen entre la primera y la segunda candidata, el modelo duda entre las dos
MARGEN_DUDA = 0.15
# Bajo esta confianza la respuesta no sirve ni como sugerencia: el softmax casi no distingue entre personajes
CONFIANZA_BAJA = 0.25

MODELOS = {
    "cnn": {"carpeta": "CNN", "nombre": "cnn_final", "titulo": "CNN"},
    "mlp": {"carpeta": "PMC", "nombre": "mlp_final", "titulo": "MLP"},
}


# --- Carga -----------------------------------------------------------------------------------------------------

def _modulo(ruta):
    especificacion = importlib.util.spec_from_file_location(ruta.stem, ruta)
    modulo = importlib.util.module_from_spec(especificacion)
    especificacion.loader.exec_module(modulo)
    return modulo


def cargar_modelo(raiz, clave):
    """El modelo final de la CNN (`clave='cnn'`) o del MLP (`'mlp'`) con todo lo que hace falta para usarlo y para
    interpretar su respuesta. Devuelve None si el modelo no está en `models_gpu/newDataset/`.

    El modelo queda en el dispositivo que elige Keras (la GPU con CUDA, si la hay) y las entradas se mandan a ese
    mismo dispositivo: moverlo a mano deja las constantes de capas como `Rescaling` en otro."""
    import keras

    datos = MODELOS[clave]
    directorio = Path(raiz) / datos["carpeta"] / "models_gpu" / "newDataset"
    ruta_modelo = directorio / f"{datos['nombre']}.keras"
    if not ruta_modelo.is_file():
        return None

    metadatos = json.loads((directorio / f"{datos['nombre']}.json").read_text(encoding="utf-8"))
    ruta_preparacion = directorio / metadatos.get("preparacion", f"{datos['nombre']}_entrada.py")
    if ruta_preparacion.is_file():
        preparar = _modulo(ruta_preparacion).preparar
    elif metadatos.get("representacion", "rgb") in ("rgb", "gris"):
        preparar = lambda lote: lote  # noqa: E731 - la imagen RGB entra tal cual
    else:
        raise FileNotFoundError(f"Falta {ruta_preparacion}: lo escribe la celda «Selección del modelo final».")

    # compile=False: solo se predice. El optimizador guardado está vacío (el entrenamiento usa uno de PyTorch)
    modelo = keras.models.load_model(ruta_modelo, compile=False)
    dispositivo = next(modelo.parameters()).device

    resultados = Path(raiz) / datos["carpeta"] / "resultados" / "newDataset" / "GPU"
    rendimiento = json.loads((resultados / "rendimiento_gpu_128x128.json").read_text(encoding="utf-8"))
    ruta_por_clase = resultados / "metricas_por_clase_test.csv"
    ruta_confusiones = resultados / "confusiones_test.csv"
    por_clase = pd.read_csv(ruta_por_clase).set_index("personaje") if ruta_por_clase.is_file() else None
    confusiones = pd.read_csv(ruta_confusiones) if ruta_confusiones.is_file() else None

    ruta_particion = directorio / metadatos.get("particion", f"{datos['nombre']}_particion.csv")
    particion = None
    if ruta_particion.is_file():
        with open(ruta_particion, newline="", encoding="utf-8") as archivo:
            particion = {(fila["personaje"], fila["archivo"]): fila["conjunto"] for fila in csv.DictReader(archivo)}

    return {
        "clave": clave,
        "titulo": datos["titulo"],
        "modelo": modelo,
        "dispositivo": dispositivo,
        "metadatos": metadatos,
        "clases": metadatos["clases"],
        "alto": int(metadatos["alto"]),
        "ancho": int(metadatos["ancho"]),
        "preparar": preparar,
        "rendimiento": rendimiento,
        "umbral": float(rendimiento["umbral_revision"]),
        "por_clase": por_clase,
        "confusiones": confusiones,
        "particion": particion,
    }


def abrir_imagen(ruta):
    """La imagen en RGB, como en el entrenamiento. Solo se endereza si la foto trae la rotación en sus EXIF
    (fotos de celular); las del dataset no la traen."""
    ruta = Path(str(ruta).strip().strip('"').strip("'"))
    if not ruta.is_file():
        raise FileNotFoundError(f"No se encontró la imagen: {ruta}")
    with Image.open(ruta) as archivo:
        return ImageOps.exif_transpose(archivo).convert("RGB")


def lo_que_ve_el_modelo(m, imagen):
    """La imagen como la recibe el modelo: redimensionada con interpolación bilineal, en uint8."""
    return np.array(imagen.resize((m["ancho"], m["alto"]), Image.Resampling.BILINEAR), dtype=np.uint8)


def probabilidades(m, imagenes):
    """Las probabilidades de los personajes, (n, clases), para una lista de imágenes PIL en RGB."""
    lote = np.stack([lo_que_ve_el_modelo(m, imagen) for imagen in imagenes])
    entrada = np.ascontiguousarray(m["preparar"](lote))
    if entrada.dtype.kind == "f":
        entrada = entrada.astype(np.float32)
    return np.asarray(m["modelo"].predict(torch.as_tensor(entrada).to(m["dispositivo"]), verbose=0))


# --- Contexto de la imagen -------------------------------------------------------------------------------------

def contexto_imagen(m, ruta):
    """Si la imagen es del dataset: su personaje (el nombre de la carpeta) y a qué conjunto fue su original.
    Una imagen de train la vio el modelo al entrenar y no sirve como evidencia de generalización."""
    ruta = Path(ruta)
    carpeta = ruta.parent.name if ruta.parent.name in m["clases"] else None
    conjunto = None
    if carpeta is not None and m["particion"] is not None:
        tallo = ruta.stem
        for marca in MARCAS_VARIANTE:
            tallo = tallo.removesuffix(marca)
        conjunto = m["particion"].get((carpeta, tallo + ruta.suffix))
    return {"carpeta": carpeta, "conjunto": conjunto}


def imagenes_de_test(m, dataset, n=1, semilla=None):
    """`n` imágenes originales de test al azar, distintas, que el modelo no vio al entrenar ni al elegir
    hiperparámetros. Lista vacía si no hay partición o dataset."""
    if m["particion"] is None or dataset is None or not Path(dataset).is_dir():
        return []
    candidatas = sorted(
        Path(dataset) / personaje / archivo
        for (personaje, archivo), conjunto in m["particion"].items()
        if conjunto == "test"
    )
    generador = np.random.default_rng(semilla)
    elegidas = []
    for indice in generador.permutation(len(candidatas)):
        if candidatas[indice].is_file():
            elegidas.append(candidatas[indice])
            if len(elegidas) == n:
                break
    return elegidas


# --- Diagnóstico de la confianza -------------------------------------------------------------------------------

def nivel_de_confianza(m, confianza, margen):
    """Cómo se usa la respuesta, según el umbral de revisión elegido en validación (al menos un 90 % de acierto
    en lo aceptado) y la distancia a la segunda candidata."""
    r = m["rendimiento"]
    if confianza >= m["umbral"]:
        return {
            "nivel": "ALTA",
            "decision": "Se acepta sin revisión humana",
            "color": COLOR_ACEPTADA,
            "explicacion": (
                f"Confianza ≥ {m['umbral']:.3f}, el umbral elegido en validación. En test, las imágenes que lo superan "
                f"son el {r['cobertura_umbral_test']:.1%} y el modelo acierta el {r['accuracy_umbral_test']:.1%} de ellas."
            ),
        }
    if confianza >= CONFIANZA_BAJA:
        duda = " y la segunda candidata está cerca" if margen < MARGEN_DUDA else ""
        return {
            "nivel": "MEDIA",
            "decision": "Sugerencia: va a revisión humana",
            "color": COLOR_REVISION,
            "explicacion": (
                f"Confianza bajo el umbral de {m['umbral']:.3f}{duda}. En test, el "
                f"{1 - r['cobertura_umbral_test']:.1%} de las imágenes cae aquí: el modelo propone y una persona confirma."
            ),
        }
    return {
        "nivel": "BAJA",
        "decision": "No es confiable: probablemente fuera de lo que conoce",
        "color": COLOR_BAJA,
        "explicacion": (
            f"Confianza menor que {CONFIANZA_BAJA:.0%}: el modelo reparte la probabilidad entre varios personajes. "
            "Puede ser un personaje que no está entre los 64, varios personajes a la vez o una imagen muy distinta "
            "a las de entrenamiento."
        ),
    }


def diagnosticar(m, probs, ruta=None, top=5):
    """Todo lo necesario para leer una predicción: candidatas, nivel de confianza, margen, entropía,
    fiabilidad del personaje predicho en test, confusiones conocidas y, si la imagen es del dataset, si acertó."""
    clases = m["clases"]
    orden = np.argsort(-probs)
    primero, segundo = int(orden[0]), int(orden[1])
    confianza = float(probs[primero])
    margen = confianza - float(probs[segundo])
    # Entropía normalizada: 0 si toda la probabilidad está en un personaje, 1 si se reparte igual entre los 64
    entropia = float(-(probs * np.log(np.clip(probs, 1e-12, 1))).sum() / np.log(len(clases)))

    candidatas = pd.DataFrame(
        [
            {
                "puesto": puesto,
                "personaje": nombre_legible(clases[i]),
                "probabilidad": round(float(probs[i]), 4),
                "rotulo": rotulo(clases[i], probs[i]),
            }
            for puesto, i in enumerate(orden[:top], start=1)
        ]
    )

    prediccion = clases[primero]
    fiabilidad = None
    if m["por_clase"] is not None and prediccion in m["por_clase"].index:
        fila = m["por_clase"].loc[prediccion]
        fiabilidad = {
            "precision": float(fila["precision"]),
            "recall": float(fila["recall"]),
            "f1": float(fila["f1"]),
            "n_test": int(fila["n_test"]),
        }

    confusiones_conocidas = []
    if m["confusiones"] is not None:
        tabla = m["confusiones"]
        relacionadas = tabla[(tabla["real"] == prediccion) | (tabla["predicho"] == prediccion)]
        for _, fila in relacionadas.iterrows():
            confusiones_conocidas.append(
                f"{nombre_legible(fila['real'])} → {nombre_legible(fila['predicho'])}: {int(fila['casos'])} imágenes "
                f"de test ({fila['porcentaje_clase_real']:.1f} % de {nombre_legible(fila['real'])})"
            )
    par = {prediccion, clases[segundo]}
    par_conocido = m["confusiones"] is not None and any(
        {fila["real"], fila["predicho"]} == par for _, fila in m["confusiones"].iterrows()
    )

    contexto = contexto_imagen(m, ruta) if ruta is not None else {"carpeta": None, "conjunto": None}
    puesto_real = None
    if contexto["carpeta"] is not None:
        puesto_real = int(np.flatnonzero(orden == clases.index(contexto["carpeta"]))[0]) + 1

    return {
        "modelo": m["titulo"],
        "prediccion": prediccion,
        "personaje": nombre_legible(prediccion),
        "confianza": confianza,
        "segunda": nombre_legible(clases[segundo]),
        "probabilidad_segunda": float(probs[segundo]),
        "margen": margen,
        "entropia": entropia,
        "candidatas": candidatas,
        "nivel": nivel_de_confianza(m, confianza, margen),
        "fiabilidad": fiabilidad,
        "confusiones_conocidas": confusiones_conocidas,
        "par_conocido": par_conocido,
        "carpeta": contexto["carpeta"],
        "conjunto": contexto["conjunto"],
        "acierto": None if contexto["carpeta"] is None else prediccion == contexto["carpeta"],
        "puesto_real": puesto_real,
    }


def informe_texto(d, m):
    """El diagnóstico en palabras, para leerlo en la presentación."""
    r = m["rendimiento"]
    lineas = [
        f"=== {d['modelo']}: {d['personaje']} · {round(100 * d['confianza'])} % ===",
        f"Nivel de confianza : {d['nivel']['nivel']} -> {d['nivel']['decision']}",
        f"  {d['nivel']['explicacion']}",
        f"Segunda candidata  : {d['segunda']} ({d['probabilidad_segunda']:.1%}); margen de {d['margen']:.1%}"
        + ("  <- par que el modelo confunde en test" if d["par_conocido"] else ""),
        f"Entropía           : {d['entropia']:.2f} (0 = decidido por un personaje, 1 = reparte igual entre los "
        f"{len(m['clases'])})",
    ]
    if d["fiabilidad"] is not None:
        f = d["fiabilidad"]
        lineas.append(
            f"Con {d['personaje']} en test: cuando lo nombra acierta el {f['precision']:.1%} (precision), "
            f"encuentra el {f['recall']:.1%} de sus imágenes (recall); F1 {f['f1']:.3f} sobre {f['n_test']} imágenes."
        )
    if d["confusiones_conocidas"]:
        lineas.append("Confusiones frecuentes en test que involucran a este personaje:")
        lineas.extend(f"  - {texto}" for texto in d["confusiones_conocidas"])
    if d["carpeta"] is not None:
        estado = "ACIERTO" if d["acierto"] else f"ERROR (el personaje real quedó en el puesto {d['puesto_real']})"
        conjunto = {
            "test": "test: el modelo no la vio al entrenar ni al elegir hiperparámetros",
            "val": "validación: se usó para elegir hiperparámetros, no para ajustar pesos",
            "train": "entrenamiento: el modelo la vio, no sirve como evidencia de generalización",
        }.get(d["conjunto"], "sin partición registrada")
        lineas.append(f"Imagen del dataset : carpeta {nombre_legible(d['carpeta'])} -> {estado}")
        lineas.append(f"  Conjunto: {conjunto}.")
    lineas.append(
        f"Contexto del modelo: accuracy en test {r['accuracy_test']:.3f}, top-3 {r['top3_test']:.3f}, ECE "
        f"{r['ece_test']:.3f}; acierta {r['accuracy_kaggle_test']:.1%} en imágenes de Kaggle y "
        f"{r['accuracy_episodio_test']:.1%} en fotogramas de episodio."
    )
    return "\n".join(lineas)


# --- Estabilidad ante cambios pequeños ------------------------------------------------------------------------

def variantes(imagen):
    """Cambios pequeños que no cambian al personaje: si la respuesta cambia con ellos, la decisión es frágil."""
    ancho, alto = imagen.size
    recorte = imagen.crop((int(0.08 * ancho), int(0.08 * alto), int(0.92 * ancho), int(0.92 * alto)))
    return {
        "original": imagen,
        "espejo": ImageOps.mirror(imagen),
        "recorte central 84 %": recorte,
        "más brillo (+20 %)": ImageEnhance.Brightness(imagen).enhance(1.2),
        "menos brillo (-20 %)": ImageEnhance.Brightness(imagen).enhance(0.8),
        "rotación 7°": imagen.rotate(7, resample=Image.Resampling.BILINEAR, expand=False),
        "menos color (-40 %)": ImageEnhance.Color(imagen).enhance(0.6),
    }


def estabilidad(m, imagen):
    """La predicción del modelo en cada variante. Devuelve la tabla y la fracción de variantes que coinciden con
    la predicción de la imagen original."""
    vistas = variantes(imagen)
    probs = probabilidades(m, list(vistas.values()))
    original = int(np.argmax(probs[0]))
    filas = []
    for nombre, p in zip(vistas, probs):
        mejor = int(np.argmax(p))
        filas.append(
            {
                "variante": nombre,
                "prediccion": nombre_legible(m["clases"][mejor]),
                "confianza": round(float(p[mejor]), 3),
                f"prob. de {nombre_legible(m['clases'][original])}": round(float(p[original]), 3),
                "coincide": mejor == original,
            }
        )
    tabla = pd.DataFrame(filas)
    return tabla, float(tabla["coincide"].iloc[1:].mean()), vistas


# --- Grad-CAM -------------------------------------------------------------------------------------------------

def _capa_mapas(modelo):
    """El índice siguiente a la última activación antes del último MaxPooling2D: los mapas del último bloque
    convolucional, que aún conservan la posición. Es la misma capa que usa el notebook de la CNN."""
    from keras import layers

    capas = list(modelo.layers)
    ultima_activacion, corte = None, None
    for indice, capa in enumerate(capas):
        if isinstance(capa, (layers.Activation, layers.ReLU)):
            ultima_activacion = indice
        elif isinstance(capa, layers.MaxPooling2D) and ultima_activacion is not None:
            corte = ultima_activacion + 1
    if corte is None:
        raise ValueError("El modelo no tiene bloques convolucionales: Grad-CAM solo se aplica a la CNN")
    return capas, corte


def grad_cam(m, imagen, clases_objetivo):
    """Mapas Grad-CAM (n, alto, ancho) en [0, 1] de la imagen para cada clase de `clases_objetivo` (índices).

    El gradiente de la probabilidad de la clase respecto de los mapas del último bloque dice cuánto empuja cada
    filtro hacia ella; los mapas ponderados por ese peso, sin los valores negativos, marcan las zonas de la imagen
    que más aumentan la probabilidad de esa clase (Selvaraju et al., 2017)."""
    from keras import layers

    capas, corte = _capa_mapas(m["modelo"])
    entrada = lo_que_ve_el_modelo(m, imagen)
    lote = torch.as_tensor(np.repeat(entrada[np.newaxis], len(clases_objetivo), axis=0)).to(m["dispositivo"])
    with torch.no_grad():
        mapas = lote
        for capa in capas[:corte]:
            if not isinstance(capa, layers.InputLayer):
                mapas = capa(mapas, training=False)
    mapas = mapas.detach().requires_grad_(True)
    salida = mapas
    for capa in capas[corte:]:
        salida = capa(salida, training=False)
    objetivo = torch.as_tensor(np.asarray(clases_objetivo), dtype=torch.long, device=salida.device)
    (gradientes,) = torch.autograd.grad(salida.gather(1, objetivo.unsqueeze(1)).sum(), mapas)
    pesos = gradientes.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((pesos * mapas).sum(dim=-1))
    cam = F.interpolate(cam.unsqueeze(1), size=(m["alto"], m["ancho"]), mode="bilinear", align_corners=False)[:, 0]
    cam = cam / cam.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    return cam.detach().cpu().numpy()


def concentracion(cam):
    """Parte del Grad-CAM en el 10 % de píxeles más cálidos (0,10 si mirara toda la imagen por igual; en test
    la CNN promedia 0,727)."""
    plano = cam.ravel()
    return float(plano[plano >= np.quantile(plano, 0.90)].sum() / max(plano.sum(), 1e-8))


def ampliar(cam, imagen):
    """El mapa de Grad-CAM llevado al tamaño original de la imagen, para dibujarlo encima."""
    return np.asarray(
        Image.fromarray(np.uint8(255 * cam)).resize(imagen.size, Image.Resampling.BILINEAR), dtype=np.float32
    ) / 255


# --- Ficha final ----------------------------------------------------------------------------------------------

def ficha(imagen, d, m, cam=None, nombre_archivo="", destino=None):
    """Una figura con todo: la imagen con su rótulo, Grad-CAM (si lo hay), las candidatas frente al umbral de
    revisión y el diagnóstico en texto. Si `destino`, la guarda como evidencia de funcionamiento."""
    color = d["nivel"]["color"]
    columnas = 3 if cam is not None else 2
    figura = plt.figure(figsize=(5.2 * columnas, 7.4), layout="constrained")
    rejilla = figura.add_gridspec(
        2, columnas, height_ratios=[3.2, 1.25], width_ratios=[1.0, 1.0, 1.35][-columnas:]
    )

    eje = figura.add_subplot(rejilla[0, 0])
    eje.imshow(imagen)
    eje.set_title(f"{d['personaje']} · {round(100 * d['confianza'])} %", fontsize=15, fontweight="bold", color=color)
    eje.set_xlabel(nombre_archivo, fontsize=8)
    eje.set_xticks([])
    eje.set_yticks([])
    for lado in eje.spines.values():
        lado.set_edgecolor(color)
        lado.set_linewidth(5)

    if cam is not None:
        eje = figura.add_subplot(rejilla[0, 1])
        eje.imshow(imagen)
        eje.imshow(ampliar(cam, imagen), cmap="jet", alpha=0.45, vmin=0, vmax=1)
        eje.set_title("Grad-CAM: dónde mira para decidir", fontsize=10)
        eje.set_xlabel(f"Concentración en el 10 % más cálido: {concentracion(cam):.2f} (0,10 = uniforme)", fontsize=8)
        eje.set_xticks([])
        eje.set_yticks([])

    eje = figura.add_subplot(rejilla[0, columnas - 1])
    tabla = d["candidatas"].iloc[::-1]
    colores = ["#9aa5b1"] * (len(tabla) - 1) + [color]
    eje.barh(tabla["personaje"], tabla["probabilidad"], color=colores)
    eje.axvline(m["umbral"], color="black", linestyle="--", linewidth=1.2,
                label=f"umbral de revisión {m['umbral']:.3f}\n(elegido en validación: ≥ 90 % de acierto)")
    for posicion, valor in enumerate(tabla["probabilidad"]):
        eje.text(min(valor + 0.01, 0.9), posicion, f"{valor:.1%}", va="center", fontsize=9)
    eje.set_xlim(0, 1)
    eje.set_xlabel("Probabilidad")
    eje.set_title(f"{d['modelo']}: las {len(tabla)} candidatas más probables", fontsize=10)
    eje.legend(fontsize=8, loc="lower right")
    eje.grid(axis="x", alpha=0.3)

    eje = figura.add_subplot(rejilla[1, :])
    eje.axis("off")
    texto = [
        f"Nivel de confianza: {d['nivel']['nivel']}  →  {d['nivel']['decision']}",
        d["nivel"]["explicacion"],
        f"Segunda candidata: {d['segunda']} ({d['probabilidad_segunda']:.1%}) · margen {d['margen']:.1%} · "
        f"entropía {d['entropia']:.2f}" + ("  · par que confunde en test" if d["par_conocido"] else ""),
    ]
    if d["fiabilidad"] is not None:
        f = d["fiabilidad"]
        texto.append(
            f"Cuando nombra a {d['personaje']} en test acierta el {f['precision']:.1%}; encuentra el {f['recall']:.1%} "
            f"de sus imágenes (F1 {f['f1']:.3f}, {f['n_test']} imágenes)."
        )
    if d["carpeta"] is not None:
        texto.append(
            f"Carpeta: {nombre_legible(d['carpeta'])} → {'ACIERTO' if d['acierto'] else 'ERROR'}"
            f" · conjunto: {d['conjunto'] or 'sin partición'}"
        )
    eje.text(0.0, 1.0, "\n".join(texto), va="top", ha="left", fontsize=10.5, linespacing=1.7, wrap=True)
    eje.add_patch(plt.Rectangle((-0.01, -0.05), 1.02, 1.1, transform=eje.transAxes, fill=False,
                                edgecolor=color, linewidth=2))

    if destino is not None:
        Path(destino).parent.mkdir(parents=True, exist_ok=True)
        figura.savefig(destino, dpi=130, bbox_inches="tight")
    plt.show()
    return figura


def resumen_json(d):
    """El diagnóstico sin el DataFrame, listo para guardarlo como JSON."""
    salida = {clave: valor for clave, valor in d.items() if clave != "candidatas"}
    salida["candidatas"] = d["candidatas"].to_dict(orient="records")
    return salida
