"""Dibuja el ciclo CRISP-DM del proyecto: las seis fases, qué se hizo en cada una y la iteración EP1 → EFT.

Deja `docs/figuras/crisp_dm.png`, que usan el README, el informe y la presentación del EFT. Las cifras son las de las
corridas del 14-11-2026 (CNN) y del 15-11-2026 (MLP), como en `CNN/` y `PMC/resultados/newDataset/GPU/`.

Uso, desde la raíz del repositorio:
    .venv-gpu/Scripts/python.exe scripts/newDataset/figura_crisp_dm.py
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
DESTINO = RAIZ / "docs" / "figuras" / "crisp_dm.png"

TINTA = "#1f2430"
GRIS = "#5b6170"

# (número, nombre, color, qué se hizo, dónde está)
FASES = [
    (1, "Comprensión del negocio", "#7b4fa0",
     ["Archivo audiovisual que hay que catalogar:", "el modelo propone, una persona valida",
      "5 KPIs con umbral fijado antes de entrenar"],
     "notebooks: «Problema de negocio»"),
    (2, "Comprensión de los datos", "#1f8a70",
     ["64 personajes · 56.268 originales", "desbalance 20:1 · 61 % son fotogramas",
      "escenas compartidas y casi duplicados"],
     "pipeline_comun/datos.py · eda_origen"),
    (3, "Preparación de los datos", "#b7791f",
     ["Partición 70/20/10 estratificada, semilla 42", "alteradas y parecidas junto a su original",
      "128 × 128 bilineal · pesos por clase"],
     "generar_imagenes_alteradas.py"),
    (4, "Modelado", "#2f6db5",
     ["MLP base → GS01 (Grid Search de 36)", "CNN base → G4 (aumento en línea)",
      "Random Search · 80 configuraciones"],
     "pipeline_comun/experimentacion.py"),
    (5, "Evaluación", "#c0392b",
     ["Test una sola vez: CNN 0,775 · MLP 0,556", "ROC-AUC, calibración, umbral, sesgos",
      "Grad-CAM y SHAP · se elige la CNN"],
     "evaluacion.py · auditoria.py"),
    (6, "Despliegue", "#1b7f3b",
     ["Modelos en Release y Kaggle Models", "prototipo Identificar_personaje.ipynb",
      "71,6 % sin revisión, con 90,4 % de acierto"],
     "notebooks/ · preparar_prototipo.py"),
]

ITERACIONES = [
    ("EP1 · sep 2026", "MLP sobre 25 personajes,\npartición de Kaggle · acc. 0,517"),
    ("EP2 · oct 2026", "Dataset propio de 64 personajes\ny primera CNN"),
    ("EP3 · nov 2026", "Optimización y auditoría\nCNN 0,775 · MLP 0,556"),
    ("EFT · dic 2026", "Prototipo con nivel de confianza\ny modelos publicados"),
]

CENTRO = (8.0, 5.75)
RADIOS = (5.6, 3.15)
ANGULOS = [120, 60, 0, -60, -120, 180]
ANCHO, ALTO = 4.7, 1.85


def centro_fase(i):
    a = math.radians(ANGULOS[i])
    return CENTRO[0] + RADIOS[0] * math.cos(a), CENTRO[1] + RADIOS[1] * math.sin(a)


def borde(origen, destino, holgura=0.12):
    """Punto del borde de la caja centrada en `origen` en dirección a `destino`."""
    dx, dy = destino[0] - origen[0], destino[1] - origen[1]
    escala = min(
        (ANCHO / 2 + holgura) / abs(dx) if dx else math.inf,
        (ALTO / 2 + holgura) / abs(dy) if dy else math.inf,
    )
    return origen[0] + dx * escala, origen[1] + dy * escala


def flecha(eje, a, b, color, rad, estilo="-", ancho=2.2):
    eje.add_patch(FancyArrowPatch(
        a, b, arrowstyle="-|>", mutation_scale=18, color=color, lw=ancho, linestyle=estilo,
        connectionstyle=f"arc3,rad={rad}", zorder=2,
    ))


def caja_fase(eje, i):
    numero, nombre, color, lineas, donde = FASES[i]
    x, y = centro_fase(i)
    izquierda, abajo = x - ANCHO / 2, y - ALTO / 2
    eje.add_patch(FancyBboxPatch(
        (izquierda, abajo), ANCHO, ALTO, boxstyle="round,pad=0,rounding_size=0.18",
        facecolor="white", edgecolor=color, lw=2.2, zorder=3,
    ))
    eje.add_patch(FancyBboxPatch(
        (izquierda, abajo + ALTO - 0.5), ANCHO, 0.5, boxstyle="round,pad=0,rounding_size=0.18",
        facecolor=color, edgecolor=color, lw=2.2, zorder=4,
    ))
    eje.text(izquierda + 0.18, abajo + ALTO - 0.25, f"{numero}. {nombre}", color="white", fontsize=12.5,
             fontweight="bold", va="center", ha="left", zorder=5)
    for j, linea in enumerate(lineas):
        eje.text(izquierda + 0.18, abajo + ALTO - 0.75 - 0.31 * j, linea, color=TINTA, fontsize=10.2,
                 va="center", ha="left", zorder=5)
    eje.text(izquierda + 0.18, abajo + 0.19, donde, color=GRIS, fontsize=8.6, family="monospace",
             va="center", ha="left", zorder=5)


def main():
    figura, eje = plt.subplots(figsize=(16, 10.6), dpi=130)
    eje.set_xlim(-0.2, 16.2)
    eje.set_ylim(0.0, 10.55)
    eje.set_aspect("equal")
    eje.axis("off")

    eje.text(8, 10.3, "CRISP-DM aplicado al clasificador de 64 personajes de Los Simpson", ha="center",
             va="center", fontsize=17, fontweight="bold", color=TINTA)
    eje.text(8, 9.85, "Qué se hizo en cada fase y dónde está en el repositorio · MLP frente a CNN con el mismo pipeline",
             ha="center", va="center", fontsize=11, color=GRIS)

    # Centro: los datos, que comparten todas las fases
    eje.add_patch(Circle(CENTRO, 1.12, facecolor="#f3efe2", edgecolor="#b9ad86", lw=1.8, zorder=1))
    eje.text(CENTRO[0], CENTRO[1] + 0.4, "Datos", ha="center", va="center", fontsize=14, fontweight="bold",
             color=TINTA)
    eje.text(CENTRO[0], CENTRO[1] - 0.28, "64 personajes\n56.268 originales\n70.345 de trabajo", ha="center",
             va="center", fontsize=9.8, color=GRIS, linespacing=1.35)

    # Avance del ciclo y vueltas atrás (las flechas dobles de CRISP-DM)
    centros = [centro_fase(i) for i in range(len(FASES))]
    for i in range(len(FASES)):
        a, b = centros[i], centros[(i + 1) % len(FASES)]
        flecha(eje, borde(a, b), borde(b, a), "#3d4350", rad=-0.18)
    for i, j in ((1, 0), (3, 2)):
        a, b = centros[i], centros[j]
        flecha(eje, borde(a, b, 0.2), borde(b, a, 0.2), "#9aa0ad", rad=-0.25, estilo="--", ancho=1.6)
    # Evaluación → negocio: si no se cumplen los KPIs, se vuelve a empezar
    eval_x = centros[4][0] + 0.55
    flecha(eje, (eval_x, centros[4][1] + ALTO / 2 + 0.1), (eval_x, centros[0][1] - ALTO / 2 - 0.1), "#9aa0ad",
           rad=0.0, estilo="--", ancho=1.6)
    eje.text(eval_x - 0.12, CENTRO[1], "nueva\niteración", fontsize=8.8, color=GRIS, va="center",
             ha="right", style="italic")

    for i in range(len(FASES)):
        caja_fase(eje, i)

    # La iteración entre evaluaciones
    eje.text(0.0, 1.55, "El ciclo, recorrido cuatro veces", fontsize=11.5, fontweight="bold", color=TINTA,
             va="center")
    ancho_pildora, paso = 3.55, 4.05
    for k, (titulo, texto) in enumerate(ITERACIONES):
        x = 0.0 + k * paso
        final = k == len(ITERACIONES) - 1
        eje.add_patch(FancyBboxPatch(
            (x, 0.2), ancho_pildora, 0.95, boxstyle="round,pad=0,rounding_size=0.15",
            facecolor="#e8f3ec" if final else "#f4f5f8", edgecolor="#1b7f3b" if final else "#c9ccd5", lw=1.4,
        ))
        eje.text(x + 0.15, 0.92, titulo, fontsize=10, fontweight="bold", color=TINTA, va="center")
        eje.text(x + 0.15, 0.48, texto, fontsize=8.8, color=GRIS, va="center", linespacing=1.25)
        if not final:
            flecha(eje, (x + ancho_pildora + 0.05, 0.67), (x + paso - 0.05, 0.67), "#3d4350", rad=0.0, ancho=1.6)

    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(DESTINO, dpi=130, bbox_inches="tight", facecolor="white")
    print(f"Guardada: {DESTINO.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
