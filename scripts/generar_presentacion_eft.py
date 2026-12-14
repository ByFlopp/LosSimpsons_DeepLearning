"""Genera `presentacion_EFT.html`, la presentación de la defensa del EFT, a partir de la de la EP3.

`presententacion_resultados_ep3.html` no se toca: queda como historial. De ella se reutilizan el `<head>` con su CSS
(variables y temas claro y oscuro), los componentes (`hoja`, `cifra`, `req`, tablas), las hojas de modelos,
regularización, optimización, evaluación, XAI y sesgos, sus gráficos SVG, el JS con `DATOS` (curvas y F1 por
personaje) y las imágenes ya embebidas en base64. Se agregan las hojas propias del EFT —rúbrica y entregables,
CRISP-DM, negocio, preparación, prototipo, preguntas de la defensa, limitaciones y conclusiones—, la matriz de
confusión y la ficha del prototipo recomprimidas en JPEG, y un modo «Presentar» que muestra una hoja a la vez.

Uso, desde la raíz del repositorio:
    .venv-gpu/Scripts/python.exe scripts/generar_presentacion_eft.py

La rúbrica, los entregables y las 8 preguntas orientadoras (RUBRICA, ENTREGABLES y PREGUNTAS) son los de la pauta
oficial, en `docs/EFT_TLY1102_Instrucciones y Pauta_Presentación_Estudiante.pdf`.
"""

import base64
import io
import math
import re
from pathlib import Path

from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
ORIGEN = RAIZ / "presententacion_resultados_ep3.html"
DESTINO = RAIZ / "presentacion_EFT.html"
FIGURAS = RAIZ / "docs" / "figuras"

OK = ('<svg class="icono-ok" viewBox="0 0 16 16" aria-hidden="true"><circle class="fondo" cx="8" cy="8" r="8"/>'
      '<path class="marca" d="M4.6 8.3l2.2 2.2 4.6-4.8"/></svg>')

# Rúbrica oficial del EFT (docs/EFT_TLY1102_Instrucciones y Pauta_Presentación_Estudiante.pdf): criterio, peso,
# lo que pide para «Muy buen desempeño», cómo se cumple y la hoja que lo muestra
RUBRICA = [
    ("Planteamiento integral del problema", "15 %",
     "Problema, dataset, variante propia, alcance, clases seleccionadas y propósito, definidos con total claridad.",
     "Catálogo asistido de un archivo audiovisual, KPIs fijados antes de entrenar, la variante frente a las opciones "
     "de la pauta, el alcance y las 64 clases.", "negocio"),
    ("Preparación y trazabilidad de datos", "15 %",
     "Datos preparados, divididos y documentados, con semilla, particiones, transformaciones y criterios explícitos.",
     "Semilla 42; partición 70/20/10 antes de leer píxeles; cada transformación con su comprobación; anexo con "
     "fechas y commits.", "preparacion"),
    ("Implementación de modelos", "20 %",
     "Al menos dos enfoques (modelo base y mejorado) justificados, con código funcional y coherente.",
     "MLP y CNN, base y mejorado en las dos, con el mismo pipeline; notebooks ejecutados sin errores.", "modelos"),
    ("Validación, métricas y análisis comparativo", "20 %",
     "Métricas pertinentes, matriz de confusión, curvas, análisis de errores y una comparación sólida entre modelos.",
     "Test usado una vez, ROC-AUC, matrices de confusión, curvas de aprendizaje y ROC, errores confiados, Grad-CAM y "
     "SHAP; MLP frente a CNN.", "evaluacion"),
    ("Regularización, mejora y generalización", "15 %",
     "Mejoras pertinentes, su impacto en la generalización y las limitaciones del modelo final.",
     "Seis técnicas medidas con y sin ellas; brecha de 0,033; validación y test coinciden; limitaciones medidas.",
     "regularizacion"),
    ("Informe, presentación y defensa técnica", "15 %",
     "Informe impecable, notebook ejecutable, evidencia clara de funcionamiento y defensa con dominio individual.",
     "Informe en Markdown con las 10 secciones de la pauta, notebooks con salidas, prototipo probado y las 8 "
     "preguntas orientadoras preparadas.", "preguntas"),
]

# Entregables de la pauta: qué piden y dónde están
ENTREGABLES = [
    ("Notebook ejecutable con el desarrollo completo",
     "<code>CNN/</code> y <code>PMC/notebooks/</code>, ejecutados de principio a fin, con la celda «Metodología CRISP-DM»"),
    ("Informe técnico en Markdown", "<code>docs/Informe_EFT.md</code>, con las 10 secciones mínimas de la pauta (y su PDF)"),
    ("Presentación oral", "Este archivo, con las fases de CRISP-DM y el modo «Presentar»"),
    ("Evidencia de funcionamiento", "Predicciones sobre imágenes de test en <code>notebooks/Identificar_personaje.ipynb</code>, ejecutado con los modelos reales"),
    ("Anexo de trazabilidad", "Anexo A del informe: decisiones, pruebas y cambios con fecha y commit"),
    ("Datos y carpeta reproducibles", "Dataset en Kaggle, modelos en el Release <code>modelos-v1</code>, carpetas <code>notebooks/</code>, <code>models_gpu/</code> e <code>images/</code> y el README"),
]

# Las 8 preguntas orientadoras de la pauta: pregunta, respuesta corta, cifra, qué es la cifra, hoja
PREGUNTAS = [
    ("¿Por qué escogieron ese dataset?",
     "Es el que trabajamos desde la EP1, tiene un caso de negocio concreto (catalogar un archivo) y sus personajes "
     "comparten trazo y paleta: ponen a prueba la diferencia entre combinar colores (MLP) y aprender la forma (CNN).",
     "64", "personajes: la versión de Kaggle trae 42 y la ampliamos con fotogramas de episodio", "datos"),
    ("¿Qué variante propia del problema definieron?",
     "Los 64 personajes sin tope, semilla 42, imágenes alteradas y fotogramas para subir la dificultad, clases "
     "parecidas auditadas aparte y dos preprocesamientos: descriptores para el MLP e imagen para la CNN.",
     "5 de 7", "opciones de variante de la pauta aplicadas", "datos"),
    ("¿Qué preprocesamiento aplicaron y por qué?",
     "Partición antes de leer píxeles, para no filtrar el test; la imagen completa a 128 × 128 bilineal, porque los "
     "tamaños van de 28 a 2.700 px; descriptores de color para el MLP, que no ve vecindad; y pesos por clase por el "
     "desbalance.", "20,6 : 1", "desbalance que compensan los pesos por clase (0,55 a 2,48)", "preparacion"),
    ("¿Qué diferencias observaron entre el modelo base y el mejorado?",
     "En la CNN, solo el aumento de datos en línea: más F1 y casi sin brecha. En el MLP, la entrada de solo color, una "
     "capa más y menos dropout.", "+3,8 · +10,5", "puntos de F1 macro de validación (CNN · MLP)", "modelos"),
    ("¿Qué evidencias muestran que el modelo generaliza correctamente?",
     "El test se abrió una sola vez y repite la validación; la brecha es mínima; con imágenes alteradas apenas pierde "
     "y tiene pocos errores confiados.", "0,752 → 0,755", "F1 macro de la CNN, de validación a test (brecha de 0,033)",
     "generalizacion"),
    ("¿Qué errores cometió el modelo y cómo los interpretan?",
     "Confunde a personajes dibujados casi iguales y a los que salen juntos; sus errores más confiados nombran a "
     "alguien que sí está en la escena, y algunos son etiquetas mal puestas. Rinde menos en fotogramas de episodio.",
     "42,2 %", "de las imágenes de Selma predichas como Patty", "errores"),
    ("¿Qué técnica de regularización fue más efectiva?",
     "El aumento de datos en línea: mejora la validación y casi elimina la brecha. El dropout es imprescindible y L2 "
     "no aportó en ninguna red.", "0,142 → 0,033", "brecha entre entrenamiento y validación de la CNN",
     "regularizacion"),
    ("¿Qué cambiarían si tuvieran más tiempo o recursos?",
     "Transfer learning, más épocas (G4 seguía mejorando), una caja por personaje, limpieza de etiquetas, partición "
     "por episodio y varias semillas.", "0,67", "accuracy en fotogramas de episodio: lo primero que mejoraríamos",
     "limitaciones"),
]

# Ciclo CRISP-DM: fase, hoja, dos líneas de lo que se hizo y ángulo en el anillo
FASES = [
    ("Comprensión del negocio", "negocio", "Catalogar un archivo audiovisual", "5 KPIs fijados antes de entrenar", 120),
    ("Comprensión de los datos", "datos", "64 personajes · 56.268 originales", "desbalance 20:1 · 61 % fotogramas", 60),
    ("Preparación de los datos", "preparacion", "70/20/10 estratificada, semilla 42", "128 × 128 bilineal · pesos por clase", 0),
    ("Modelado", "modelos", "MLP → GS01 · CNN → G4", "80 configuraciones · un factor a la vez", -60),
    ("Evaluación", "evaluacion", "Test una vez: CNN 0,775 · MLP 0,556", "ROC-AUC, sesgos, Grad-CAM y SHAP", -120),
    ("Despliegue", "prototipo", "Prototipo con nivel de confianza", "Modelos en Release y Kaggle", 180),
]
ITERACIONES = [
    ("EP1", "sep 2026", "MLP sobre 25 personajes y la partición de Kaggle: 0,517"),
    ("EP2", "oct 2026", "Dataset propio de 64 personajes y primera CNN"),
    ("EP3", "nov 2026", "Optimización y auditoría: CNN 0,775 · MLP 0,556"),
    ("EFT", "dic 2026", "Prototipo con nivel de confianza y modelos publicados"),
]

CSS_EFT = r"""
/* ---------- EFT: CRISP-DM, prototipo, preguntas y modo Presentar ---------- */
:root { --media: #b86e00; --baja: #c0392b; }
:root[data-theme="dark"] { --media: #f0a640; --baja: #ef6f61; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --media: #f0a640; --baja: #ef6f61; } }
.tarjeta-portada { background: var(--hoja); color: var(--tinta); border-radius: 14px; box-shadow: var(--sombra);
  padding: 20px 22px; display: grid; gap: 16px; width: 100%; margin-top: 10px; }
.tarjeta-portada h2 { font-size: clamp(21px, 2.4vw, 27px); max-width: none; }
.tarjeta-portada .cifras { grid-template-columns: repeat(4, minmax(0, 1fr)); }
@container (max-width: 760px) { .tarjeta-portada .cifras { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.cielo .marco { container-type: inline-size; }
.req.con-peso { grid-template-rows: auto auto auto 1fr auto; }
.req-peso { font-family: var(--f-display); font-weight: 800; font-size: 26px; line-height: 1; color: var(--acento); }
.ciclo svg { display: block; width: 100%; height: auto; }
.ciclo .anillo-fase { fill: var(--hoja); stroke: var(--acento); stroke-width: 2; }
.ciclo .fase-6 .anillo-fase { stroke: var(--bueno); stroke-width: 3; }
.ciclo .num { fill: var(--acento); }
.ciclo .fase-6 .num { fill: var(--bueno); }
.ciclo .t-num { font-family: var(--f-dato); font-size: 14px; font-weight: 700; fill: var(--hoja); }
.ciclo .t-fase { font-family: var(--f-display); font-size: 16px; font-weight: 700; fill: var(--tinta); }
.ciclo .t-hecho { font-family: var(--f-texto); font-size: 12.5px; fill: var(--tinta-2); }
.ciclo .t-centro { font-family: var(--f-display); font-size: 20px; font-weight: 700; fill: var(--tinta); }
.ciclo .t-centro-det { font-family: var(--f-texto); font-size: 12.5px; fill: var(--tinta-2); }
.ciclo .t-vuelta { font-family: var(--f-texto); font-size: 12px; font-style: italic; fill: var(--tinta-3); }
.ciclo .centro { fill: var(--plano); stroke: var(--eje); stroke-width: 1.5; }
.ciclo .avance { fill: none; stroke: var(--tinta-2); stroke-width: 2.2; }
.ciclo .vuelta { fill: none; stroke: var(--tinta-3); stroke-width: 1.6; stroke-dasharray: 6 5; }
.ciclo .punta { fill: var(--tinta-2); }
.ciclo .punta-vuelta { fill: var(--tinta-3); }
.ciclo a:hover .anillo-fase, .ciclo a:focus-visible .anillo-fase { fill: var(--plano); }
.iteracion { list-style: none; padding: 0; display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
@container (max-width: 760px) { .iteracion { grid-template-columns: minmax(0, 1fr); } }
.iteracion li { display: grid; gap: 4px; padding: 12px 14px; border-radius: 10px; background: var(--plano); position: relative; }
.iteracion li b { font-family: var(--f-display); font-size: 18px; }
.iteracion li span { font-size: 14px; color: var(--tinta-2); }
.iteracion li .cuando { font-family: var(--f-dato); font-size: 11.5px; color: var(--tinta-3); }
.iteracion li.ahora { background: var(--hoja); box-shadow: inset 0 0 0 2px var(--bueno); }
.niveles { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
@container (max-width: 760px) { .niveles { grid-template-columns: minmax(0, 1fr); } }
.nivel { display: grid; gap: 6px; align-content: start; padding: 14px 16px; border-radius: 10px; border-top: 4px solid; background: var(--plano); }
.nivel.alta { border-color: var(--bueno); }
.nivel.media { border-color: var(--media); }
.nivel.baja { border-color: var(--baja); }
.nivel h3 { font-size: 17px; }
.nivel .regla { font-family: var(--f-dato); font-size: 13px; color: var(--tinta-2); }
.nivel p { font-size: 14.5px; color: var(--tinta-2); }
.demo { padding: 14px 18px; border-radius: 10px; border: 1px dashed var(--eje); font-size: 15px; }
.preguntas { list-style: none; padding: 0; counter-reset: pregunta; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px 30px; }
@container (max-width: 820px) { .preguntas { grid-template-columns: minmax(0, 1fr); } }
.preguntas li { counter-increment: pregunta; display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 4px 18px;
  border-top: 2px solid var(--tinta); padding-top: 10px; }
.preguntas h3 { font-size: 16.5px; grid-column: 1 / -1; }
.preguntas h3::before { content: counter(pregunta) ". "; color: var(--acento); }
.preguntas p { font-size: 14px; color: var(--tinta-2); }
.preguntas .respaldo { text-align: right; min-width: 9ch; }
.preguntas .respaldo b { display: block; font-family: var(--f-display); font-size: 22px; line-height: 1.05; white-space: nowrap; }
.preguntas .respaldo span { display: block; font-size: 12px; color: var(--tinta-3); max-width: 22ch; margin-left: auto; }
.preguntas a { font-size: 12.5px; font-weight: 700; text-decoration: none; }
.columnas { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 18px 30px; }
@container (max-width: 900px) { .columnas { grid-template-columns: minmax(0, 1fr); } }
.columnas .bloque > h3 { border-bottom: 2px solid var(--tinta); padding-bottom: 6px; }

/* Botón y controles del modo Presentar */
.indice .marco { align-items: center; }
.boton-presentar { flex: none; margin-left: auto; position: sticky; right: 0; box-shadow: -14px 0 10px -2px var(--plano); border: 0; border-radius: 999px; padding: 6px 14px; cursor: pointer;
  font: inherit; font-size: 13px; font-weight: 700; background: var(--tinta); color: var(--hoja); }
.boton-presentar:hover { background: var(--acento); }
.controles { display: none; position: fixed; right: 16px; bottom: 12px; z-index: 40; gap: 6px; align-items: center;
  font-size: 13.5px; color: var(--tinta-2); }
.controles button { border: 1px solid var(--eje); background: var(--hoja); color: var(--tinta); border-radius: 999px;
  padding: 5px 12px; font: inherit; font-weight: 700; cursor: pointer; }
.controles button:hover { border-color: var(--tinta-2); }
.controles .contador { font-family: var(--f-dato); font-weight: 600; min-width: 7ch; text-align: center; }
/* La diapositiva activa se escala con transform (no cambia su caja, así los gráficos y el ResizeObserver no se
   alteran); el script fija sus márgenes para centrarla y, si es más alta que la pantalla, para poder recorrerla. */
body.presentando .indice, body.presentando .pie { display: none; }
body.presentando main.marco { display: block; padding: 0; margin: 0; max-width: none; }
body.presentando [data-diapositiva] { display: none; }
body.presentando [data-diapositiva].activa {
  display: grid; width: 1160px; max-width: none; margin-right: 0;
  transform: scale(var(--escala, 1)); transform-origin: top left;
}
body.presentando header[data-diapositiva].activa { display: block; border-radius: 14px; box-shadow: var(--sombra); }
body.presentando .controles { display: flex; }
@media (prefers-reduced-motion: no-preference) {
  body.presentando [data-diapositiva].activa { animation: aparecer 0.22s ease-out; }
  @keyframes aparecer { from { opacity: 0; } to { opacity: 1; } }
}
@media print { .boton-presentar, .controles { display: none !important; } }
"""

JS_PRESENTAR = r"""
<script>
/* Modo Presentar: una hoja a la vez, escalada al ancho de la pantalla. ← → Espacio, Inicio / Fin, Esc para salir;
   ↑ ↓ recorren una hoja más alta que la pantalla.
   Se abre directo en una diapositiva con #presentar-5 o #presentar-crisp-dm. */
(() => {
  const diapositivas = Array.from(document.querySelectorAll("[data-diapositiva]"));
  const boton = document.getElementById("presentar");
  const contador = document.getElementById("contador");
  let actual = 0, presentando = false;

  const PIE = 84;  // espacio de los controles
  function ajustar() {
    if (!presentando) return;
    const d = diapositivas[actual];
    const w = d.offsetWidth, h = d.offsetHeight;  // tamaño sin escalar: transform no lo cambia
    const libreAncho = document.documentElement.clientWidth - 40, libreAlto = window.innerHeight - PIE - 16;
    let escala = Math.min(libreAncho / w, 1.6);
    // Si no cabe a lo alto, se achica, pero no bajo el 85 % del ancho: el resto se recorre con la rueda o las flechas ↑ ↓
    if (h * escala > libreAlto) escala = Math.max(libreAlto / h, Math.min(libreAncho / w, 1) * 0.85);
    d.style.setProperty("--escala", escala.toFixed(4));
    d.style.marginLeft = Math.max(0, (document.documentElement.clientWidth - w * escala) / 2) + "px";
    d.style.marginTop = Math.max(16, (libreAlto - h * escala) / 2 + 8) + "px";
    d.style.marginBottom = (h * (escala - 1) + PIE) + "px";
  }
  function ir(n, conHash = true) {
    actual = Math.max(0, Math.min(diapositivas.length - 1, n));
    diapositivas.forEach((d, i) => d.classList.toggle("activa", i === actual));
    contador.textContent = (actual + 1) + " / " + diapositivas.length;
    if (conHash) history.replaceState(null, "", "#presentar-" + (actual + 1));
    ajustar();
    window.scrollTo(0, 0);
  }
  function entrar(n) {
    presentando = true;
    document.body.classList.add("presentando");
    boton.setAttribute("aria-pressed", "true");
    ir(n);
    boton.blur();
  }
  function salir() {
    const d = diapositivas[actual];
    presentando = false;
    document.body.classList.remove("presentando");
    boton.setAttribute("aria-pressed", "false");
    diapositivas.forEach(x => {
      x.classList.remove("activa");
      ["--escala", "margin-left", "margin-top", "margin-bottom"].forEach(p => x.style.removeProperty(p));
    });
    history.replaceState(null, "", d.id ? "#" + d.id : location.pathname + location.search);
    d.scrollIntoView();
  }
  function desdeHash() {
    const m = location.hash.match(/^#presentar(?:-(.+))?$/);
    if (m) {
      const clave = decodeURIComponent(m[1] || "1");
      const n = /^\d+$/.test(clave) ? Number(clave) - 1 : diapositivas.findIndex(d => d.id === clave);
      entrar(Math.max(0, n));
    } else if (presentando && location.hash) {
      const n = diapositivas.findIndex(d => "#" + d.id === location.hash);
      if (n >= 0) ir(n);
    }
  }

  boton.addEventListener("click", () => entrar(0));
  document.getElementById("anterior").addEventListener("click", () => ir(actual - 1));
  document.getElementById("siguiente").addEventListener("click", () => ir(actual + 1));
  document.getElementById("salir").addEventListener("click", salir);
  document.addEventListener("keydown", e => {
    if (!presentando || e.altKey || e.ctrlKey || e.metaKey) return;
    const enControl = e.target.closest && e.target.closest("button, a, input, select, textarea, summary");
    if (enControl && (e.key === " " || e.key === "Enter")) return;
    const acciones = {
      ArrowRight: () => ir(actual + 1), PageDown: () => ir(actual + 1),
      ArrowLeft: () => ir(actual - 1), PageUp: () => ir(actual - 1),
      " ": () => ir(actual + (e.shiftKey ? -1 : 1)), Home: () => ir(0), End: () => ir(diapositivas.length - 1),
      Escape: salir,
    };
    if (acciones[e.key]) { e.preventDefault(); acciones[e.key](); }
  });
  window.addEventListener("resize", ajustar);
  window.addEventListener("hashchange", desdeHash);
  if ("ResizeObserver" in window) {
    const observador = new ResizeObserver(() => ajustar());
    diapositivas.forEach(d => observador.observe(d));
  }
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(ajustar);
  desdeHash();
})();
</script>
"""


def unico(texto, fragmento):
    assert texto.count(fragmento) == 1, f"Se esperaba una sola vez: {fragmento[:80]!r} ({texto.count(fragmento)})"
    return texto.index(fragmento)


def entre(texto, inicio, fin, incluir_fin=False):
    a = unico(texto, inicio)
    b = texto.index(fin, a + len(inicio))
    return texto[a:b + (len(fin) if incluir_fin else 0)]


def reemplazar(texto, viejo, nuevo):
    unico(texto, viejo)
    return texto.replace(viejo, nuevo)


def seccion(html, id_):
    return entre(html, f'<section id="{id_}" ', "</section>", incluir_fin=True)


def jpeg(ruta, ancho, calidad=80):
    imagen = Image.open(ruta).convert("RGB")
    alto = round(imagen.height * ancho / imagen.width)
    imagen = imagen.resize((ancho, alto), Image.Resampling.LANCZOS)
    salida = io.BytesIO()
    imagen.save(salida, "JPEG", quality=calidad, optimize=True, progressive=True)
    return "data:image/jpeg;base64," + base64.b64encode(salida.getvalue()).decode("ascii"), ancho, alto


def cabecera(ojo, titulo, id_titulo, bajada=None):
    html = f'    <div class="cab">\n      <p class="ojo">{ojo}</p>\n      <h2 id="{id_titulo}">{titulo}</h2>\n'
    if bajada:
        html += f'      <p class="bajada">{bajada}</p>\n'
    return html + "    </div>\n"


def hoja(id_, contenido):
    return (f'  <section id="{id_}" class="hoja" aria-labelledby="t-{id_}" data-diapositiva>\n'
            f"{contenido}  </section>\n")


def svg_ciclo():
    cx, cy, rx, ry = 500, 268, 355, 188
    ancho, alto = 282, 100
    centros = []
    for _, _, _, _, angulo in FASES:
        a = math.radians(angulo)
        centros.append((cx + rx * math.cos(a), cy - ry * math.sin(a)))

    def borde(o, d, holgura=8):
        dx, dy = d[0] - o[0], d[1] - o[1]
        escala = min((ancho / 2 + holgura) / abs(dx) if dx else 1e9, (alto / 2 + holgura) / abs(dy) if dy else 1e9)
        return o[0] + dx * escala, o[1] + dy * escala

    partes = ['<svg viewBox="0 0 1000 540" role="img" aria-labelledby="ciclo-titulo ciclo-desc">',
              '<title id="ciclo-titulo">Ciclo CRISP-DM del proyecto</title>',
              '<desc id="ciclo-desc">Seis fases en anillo alrededor de los datos: comprensión del negocio, comprensión '
              'de los datos, preparación, modelado, evaluación y despliegue, con flechas de avance y de vuelta.</desc>',
              '<defs><marker id="punta" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
              'orient="auto-start-reverse"><path class="punta" d="M0,0 L10,5 L0,10 z"/></marker>'
              '<marker id="punta-vuelta" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" '
              'orient="auto-start-reverse"><path class="punta-vuelta" d="M0,0 L10,5 L0,10 z"/></marker></defs>']
    # Avance entre fases consecutivas, curvado hacia afuera del anillo
    for i in range(len(FASES)):
        a, b = centros[i], centros[(i + 1) % len(FASES)]
        p, q = borde(a, b), borde(b, a)
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        ox, oy = mx - cx, my - cy
        norma = (ox ** 2 + oy ** 2) ** 0.5 or 1
        c = (mx + ox / norma * 26, my + oy / norma * 26)
        partes.append(f'<path class="avance" d="M{p[0]:.1f},{p[1]:.1f} Q{c[0]:.1f},{c[1]:.1f} {q[0]:.1f},{q[1]:.1f}" '
                      'marker-end="url(#punta)"/>')
    # Vueltas atrás: datos → negocio, modelado → preparación, evaluación → negocio
    for i, j in ((1, 0), (3, 2)):
        a, b = centros[i], centros[j]
        p, q = borde(a, b, 14), borde(b, a, 14)
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        c = (mx + (cx - mx) * 0.18, my + (cy - my) * 0.18)
        partes.append(f'<path class="vuelta" d="M{p[0]:.1f},{p[1]:.1f} Q{c[0]:.1f},{c[1]:.1f} {q[0]:.1f},{q[1]:.1f}" '
                      'marker-end="url(#punta-vuelta)"/>')
    x_vuelta = centros[4][0] + 80
    partes.append(f'<path class="vuelta" d="M{x_vuelta:.1f},{centros[4][1] - alto / 2 - 6:.1f} '
                  f'L{x_vuelta:.1f},{centros[0][1] + alto / 2 + 8:.1f}" marker-end="url(#punta-vuelta)"/>')
    partes.append(f'<text class="t-vuelta" x="{x_vuelta - 8:.1f}" y="{cy + 4}" text-anchor="end">nueva vuelta</text>')
    # Centro: los datos
    partes.append(f'<circle class="centro" cx="{cx}" cy="{cy}" r="78"/>')
    partes.append(f'<text class="t-centro" x="{cx}" y="{cy - 14}" text-anchor="middle">Datos</text>')
    partes.append(f'<text class="t-centro-det" x="{cx}" y="{cy + 8}" text-anchor="middle">64 personajes</text>')
    partes.append(f'<text class="t-centro-det" x="{cx}" y="{cy + 26}" text-anchor="middle">56.268 originales</text>')
    # Las fases, cada una enlazada a su hoja
    for n, ((nombre, destino, linea1, linea2, _), (x, y)) in enumerate(zip(FASES, centros), start=1):
        izq, arriba = x - ancho / 2, y - alto / 2
        partes.append(f'<a href="#{destino}" class="fase-{n}"><rect class="anillo-fase" x="{izq:.1f}" y="{arriba:.1f}" '
                      f'width="{ancho}" height="{alto}" rx="12"/>'
                      f'<circle class="num" cx="{izq + 24:.1f}" cy="{arriba + 25:.1f}" r="13"/>'
                      f'<text class="t-num" x="{izq + 24:.1f}" y="{arriba + 30:.1f}" text-anchor="middle">{n}</text>'
                      f'<text class="t-fase" x="{izq + 46:.1f}" y="{arriba + 31:.1f}">{nombre}</text>'
                      f'<text class="t-hecho" x="{izq + 16:.1f}" y="{arriba + 60:.1f}">{linea1}</text>'
                      f'<text class="t-hecho" x="{izq + 16:.1f}" y="{arriba + 81:.1f}">{linea2}</text></a>')
    partes.append("</svg>")
    return "\n".join(partes)


def main():
    ep3 = ORIGEN.read_text(encoding="utf-8")

    # <head>: el de la EP3 con su CSS, más los estilos del EFT
    head = ep3[:unico(ep3, "</style>")]
    head = reemplazar(head, "<title>EP3 Los Simpson</title>", "<title>EFT Los Simpson: del modelo al prototipo</title>")
    head = re.sub(r'<meta name="description" content="[^"]*">',
                  '<meta name="description" content="Defensa de la Evaluación Final Transversal: CRISP-DM, datos, modelos, '
                  'regularización, evaluación y el prototipo que identifica a 64 personajes de Los Simpson con su nivel '
                  'de confianza.">', head)
    head += CSS_EFT + "</style>\n</head>\n<body>\n"

    script = entre(ep3, "<script>", "</script>", incluir_fin=True)
    # Los gráficos se dibujan al ancho de diseño de su contenedor: clientWidth no cambia al escalar una diapositiva
    script = reemplazar(script, "const w = Math.floor(contenedor.getBoundingClientRect().width);",
                        "const w = Math.floor(contenedor.clientWidth);")

    resultado = entre(ep3, '<section class="hoja" aria-labelledby="t-resultado">', "</section>")
    cifras = entre(resultado, '<div class="cifras">', '\n    </div>\n')
    datos = seccion(ep3, "datos")
    modelos = seccion(ep3, "modelos")
    regularizacion = seccion(ep3, "regularizacion")
    optimizacion = seccion(ep3, "optimizacion")
    evaluacion = seccion(ep3, "evaluacion")
    xai = seccion(ep3, "xai")
    sesgos = seccion(ep3, "sesgos")
    comparacion = seccion(ep3, "comparacion")

    matriz, ancho_m, alto_m = jpeg(FIGURAS / "matriz_confusion_cnn.png", 820, 78)
    ficha, ancho_f, alto_f = jpeg(FIGURAS / "ficha_prototipo.png", 1240, 80)

    hojas = []

    # 1. Portada y veredicto
    portada = f"""<header class="cielo" id="portada" data-diapositiva>
  <div class="marco">
    <p class="ojo-portada">Evaluación Final Transversal · TLY1102 Técnicas Avanzadas de Machine Learning · ponderación 40 %</p>
    <h1 class="logo">MLP frente a CNN</h1>
    <p class="sub-portada">Del dataset al prototipo: una red que identifica a 64 personajes de Los Simpson y dice cuánto confiar en su respuesta.</p>
    <ul class="equipo" aria-label="Integrantes">
      <li>Diego Ignacio Peña y Lillo Luhrs</li>
      <li>Vincent Farenden Cerón</li>
      <li>Rodrigo Ignacio Martínez Becker</li>
      <li>Iván Manuel Pavón Barría</li>
    </ul>
    <p class="profe">Profesor Francisco Javier Jerez Salazar · Defensa de 10 minutos · Diciembre de 2026</p>
    <div class="tarjeta-portada">
      <h2 id="t-portada">La CNN G4 es la arquitectura seleccionada: cumple los cinco KPIs y cataloga sola el 71,6 % del test con un 90,4 % de acierto</h2>
      {cifras}
      <ul class="leyenda" aria-label="Colores de las redes en toda la página"><li><i class="clave c"></i>CNN</li><li><i class="clave m"></i>MLP</li></ul>
    </div>
  </div>
</header>
"""

    # 2. Rúbrica y entregables
    tarjetas = "\n".join(
        f'      <a class="req con-peso" href="#{destino}">\n'
        f'        <span class="req-il"><span>Criterio {i}</span><span aria-hidden="true">→</span></span>\n'
        f'        <span class="req-peso">{peso}</span>\n'
        f'        <h3>{criterio}</h3>\n'
        f'        <p class="req-pide">{pide}</p>\n'
        f'        <p class="req-hecho">{OK}<span><span class="solo-lector">Cumplido: </span>{hecho}</span></p>\n'
        f'      </a>'
        for i, (criterio, peso, pide, hecho, destino) in enumerate(RUBRICA, start=1)
    )
    lista = "\n".join(f"      <li>{OK}<div><b>{b}</b><span>{s}</span></div></li>" for b, s in ENTREGABLES)
    hojas.append(hoja("rubrica", cabecera(
        "Rúbrica y entregables", "Los seis criterios de la rúbrica y los entregables de la pauta, cada uno con su evidencia", "t-rubrica",
        "Cada tarjeta resume lo que el criterio pide para «Muy buen desempeño» y lleva a la hoja que lo muestra. La presentación es de 10 minutos y la evaluación, individual, con preguntas cruzadas.")
        + f'    <div class="requisitos">\n{tarjetas}\n    </div>\n'
        + f'    <div class="bloque">\n      <h3>Entregables</h3>\n      <ul class="checklist">\n{lista}\n      </ul>\n    </div>\n'))

    # 3. CRISP-DM
    vueltas = "\n".join(
        f'      <li class="{"ahora" if nombre == "EFT" else ""}"><b>{nombre}</b><span class="cuando">{cuando}</span>'
        f"<span>{texto}</span></li>" for nombre, cuando, texto in ITERACIONES)
    hojas.append(hoja("crisp-dm", cabecera(
        "Metodología · CRISP-DM", "Seis fases en ciclo, recorrido cuatro veces", "t-crisp-dm",
        "El pipeline común de las dos redes cubre las fases 2 a 5; el negocio va antes y el despliegue después. "
        "Cada fase lleva a su hoja.")
        + f'    <div class="ciclo">\n{svg_ciclo()}\n    </div>\n'
        + f'    <ol class="iteracion" aria-label="Las cuatro vueltas del ciclo">\n{vueltas}\n    </ol>\n'
        + '    <p class="nota">Cada vuelta volvió a fases anteriores: la partición propia de la EP2 nació para auditar que '
          'una escena no cayera en entrenamiento y test, y el umbral de revisión de la auditoría de la EP3 es el nivel '
          'de confianza del prototipo. Cada notebook tiene una celda «Metodología CRISP-DM» que enlaza las fases con '
          'sus secciones.</p>\n'))

    # 4. Negocio
    kpis = entre(comparacion, '<div class="bloque">\n      <h3>KPIs fijados antes de entrenar</h3>',
                 '\n    <p class="final-veredicto">')
    hojas.append(hoja("negocio", cabecera(
        "Fase 1 · Comprensión del negocio · Planteamiento integral del problema 15 %",
        "El modelo propone y una persona valida", "t-negocio",
        "Un archivo audiovisual crece más rápido de lo que un equipo puede catalogarlo. El trabajo pasa de "
        "<em>etiquetar</em> a <em>revisar</em>: el sistema tiene que saber cuándo su respuesta se acepta sola.")
        + """    <div class="dos">
      <div class="bloque">
        <h3>Objetivo general</h3>
        <p class="nota">Desarrollar, optimizar y comparar un MLP de base y una CNN que identifiquen al personaje de una imagen entre 64, y llevar la mejor a un prototipo que entregue la predicción con un nivel de confianza útil para catalogar.</p>
      </div>
      <div class="bloque">
        <h3>Objetivos específicos</h3>
        <ul class="chips">
          <li>Dataset propio y auditable</li>
          <li>Mismo pipeline y presupuesto</li>
          <li>Medir cada regularización</li>
          <li>Evaluar con ROC-AUC, sesgos y XAI</li>
          <li>Desplegar la mejor red</li>
        </ul>
      </div>
    </div>
    <p class="final-veredicto"><b>Propósito y alcance.</b> Asistir la catalogación: el sistema clasifica la imagen completa en uno de 64 personajes (etiqueta única, conjunto cerrado) y dice cuánto confiar en la respuesta. Quedan fuera las fotos de personas reales, los personajes que no están entre los 64 —siempre responde uno, por eso el nivel de confianza— y nombrar a varios personajes de una imagen, que hace <code>detectar_cajas.py</code>.</p>
"""
        + "    " + kpis.strip() + "\n"
        + '    <p class="nota">El MLP también cumple los cinco, pero apenas: con su propio umbral de revisión solo '
          'cataloga sin ayuda el 14,3 % del test, frente al 71,6 % de la CNN.</p>\n'))

    # 5. Datos y variante propia
    datos_clave = entre(datos, '<dl class="datos-clave">', "</dl>", incluir_fin=True)
    hallazgos = entre(datos, '<div class="bloque">\n        <h3>Qué mostró el análisis exploratorio y qué se decidió</h3>',
                      '\n      <div class="bloque">\n        <h3>Cambio de dataset')
    hojas.append(hoja("datos", cabecera(
        "Fase 2 · Comprensión de los datos · Planteamiento integral del problema 15 %",
        "La fuente de Kaggle, ampliada a 64 personajes con fotogramas de episodio", "t-datos",
        "Uno de los cuatro datasets de la pauta (<code>alfaro96</code>: 42 personajes y unas 20.000 imágenes). Se eligió "
        "porque es el que trabajamos desde la EP1, tiene un caso de negocio concreto y sus personajes, con el mismo "
        "trazo y paleta, ponen a prueba la diferencia entre MLP y CNN. La versión ampliada está en Kaggle como "
        "<code>diegopyll/los-simpsons-dataset</code>.")
        + "    " + datos_clave + "\n"
        + """    <div class="dos">
      <div class="bloque">
        <h3>Variante del grupo frente a las opciones de la pauta</h3>
        <div class="desliza">
          <table class="tabla">
            <thead><tr><th>Opción</th><th>Cómo se aplica</th></tr></thead>
            <tbody>
              <tr><td>Selección de clases</td><td class="tenue-txt">Los 64 personajes, sin tope por personaje</td></tr>
              <tr><td>Semilla propia</td><td class="tenue-txt">42, en la partición, los pesos y las búsquedas</td></tr>
              <tr><td>Mayor dificultad</td><td class="tenue-txt">Una alterada por cada cuarto de las originales, y 34.106 fotogramas de episodio</td></tr>
              <tr><td>Clases parecidas</td><td class="tenue-txt">Familia Simpson, Patty y Selma, Rod y Todd, Lenny y Carl</td></tr>
              <tr><td>Otro preprocesamiento</td><td class="tenue-txt">Descriptores de color en el MLP, la imagen en la CNN y una prueba en grises (R1)</td></tr>
              <tr><td>Clasificación o dataset reducidos</td><td class="tenue-txt">No se aplican: un catálogo real necesita a todos los personajes, así que se amplió</td></tr>
            </tbody>
          </table>
        </div>
      </div>
""" + "      " + hallazgos.strip() + "\n    </div>\n"
        + '    <details open>\n      <summary>Clases seleccionadas: los 64 personajes</summary>\n      <p class="nota">Abraham Simpson · Agnes Skinner · Apu Nahasapeemapetilon · Barney Gumble · Bart Simpson · Capitán McCallister · Carl Carlson · Charles Montgomery Burns · Jefe Wiggum · Cletus Spuckler · Comic Book Guy · Disco Stu · Dolph Starbeam · Dr. Hibbert · Dr. Nick Riviera · Edna Krabappel · Fat Tony · Gary Chalmers · Gil · Willie · Helen Lovejoy · Herb Powell · Homero Simpson · Jasper Beardly · Jimbo Jones · Juez Snyder · Kang y Kodos · Kearney Zzyzwicz · Kent Brockman · Kirk Van Houten · Krusty · Lenny Leonard · Lionel Hutz · Lisa Simpson · Lou · Louie · Maggie Simpson · Manjula · Marge Simpson · Martin Prince · Maude Flanders · Alcalde Quimby · Milhouse Van Houten · Miss Hoover · Moe Szyslak · Mona Simpson · Ned Flanders · Nelson Muntz · Otto Mann · Patty Bouvier · Director Skinner · Profesor Frink · Rainier Wolfcastle · Ralph Wiggum · Reverendo Lovejoy · Rico Texano · Rod Flanders · Selma Bouvier · Sideshow Bob · Sideshow Mel · Snake · Todd Flanders · Troy McClure · Waylon Smithers.</p>\n    </details>\n'))

    # 6. Preparación y trazabilidad
    particion = entre(datos, '<figure class="particion">', "</figure>", incluir_fin=True)
    hojas.append(hoja("preparacion", cabecera(
        "Fase 3 · Preparación de los datos · Preparación y trazabilidad de datos 15 %",
        "La partición va antes que los píxeles, y cada decisión queda registrada", "t-preparacion")
        + "    " + particion + "\n"
        + """    <ol class="flujo" aria-label="Transformaciones, en orden">
      <li class="etapa"><span class="n">1</span><h3>Partición</h3><span class="nota">70/20/10 estratificada con semilla 42 antes de leer una imagen; cada alterada y parecida va con su original. Desviación máxima: 0,35 %.</span></li>
      <li class="etapa"><span class="n">2</span><h3>Redimensionado</h3><span class="nota">RGB y 128 × 128 bilineal, sin recortar. La CNN escala a [0, 1] dentro del modelo.</span></li>
      <li class="etapa propia"><span class="n">3</span><h3>Entrada de cada red</h3><span class="nota">La CNN recibe la imagen; el MLP, 2.462 descriptores (370 de color en el final), estandarizados con train.</span></li>
      <li class="etapa"><span class="n">4</span><h3>Etiquetas</h3><span class="nota">One-hot de 64 posiciones; la etiqueta es siempre la carpeta.</span></li>
      <li class="etapa"><span class="n">5</span><h3>Pesos por clase</h3><span class="nota">Raíz del peso balanceado: 0,55 para Homero y 2,48 para Maggie.</span></li>
    </ol>
    <div class="bloque">
      <h3>Trazabilidad: decisiones con fecha y commit</h3>
      <div class="desliza">
        <table class="tabla">
          <thead><tr><th>Fecha</th><th>Decisión o cambio</th><th>Evidencia</th></tr></thead>
          <tbody>
            <tr><td class="num">15-10-2026</td><td>Dataset propio de 64 personajes, alteradas y parecidas</td><td><code>84cb9a5</code></td></tr>
            <tr><td class="num">13-11-2026</td><td>Primera corrida de la EP3: G4 gana con 35 épocas para las variantes (0,747)</td><td><code>5d8f50e</code></td></tr>
            <tr><td class="num">15-11-2026</td><td>Renombrado <code>&lt;personaje&gt;_&lt;número&gt;</code>: 56.268 originales</td><td><code>69f6ab1</code></td></tr>
            <tr><td class="num">14/15-11-2026</td><td>Mismo presupuesto para todas (60 épocas): CNN 0,775 y MLP 0,556</td><td><code>e46e411</code> · <code>73469e9</code></td></tr>
            <tr><td class="num">13/14-12-2026</td><td>Prototipo con los modelos reales; modelos publicados</td><td><code>b6eaca8</code> · <code>9c20c34</code></td></tr>
          </tbody>
        </table>
      </div>
      <p class="nota">La tabla completa, con las corridas comparadas, está en el anexo A del informe (<code>docs/Informe_EFT.md</code>).</p>
    </div>
"""))

    # 7. Modelado: base frente a mejorado
    cuerpo_modelos = modelos[modelos.index("\n", modelos.index('<section id="modelos"')) + 1:modelos.rindex("</section>")]
    cuerpo_modelos = reemplazar(cuerpo_modelos, '<p class="ojo">Dos arquitecturas en condiciones comparables</p>',
                                '<p class="ojo">Fase 4 · Modelado · Implementación de modelos 20 %</p>')
    cuerpo_modelos = reemplazar(cuerpo_modelos, "El proceso es el mismo y solo cambia el modelo",
                                "Modelo base y mejorado en las dos redes; solo cambia el modelo")
    cuerpo_modelos = reemplazar(cuerpo_modelos, 'id="t-modelos"', 'id="t-modelos"')
    hojas.append(hoja("modelos", cuerpo_modelos + """    <div class="bloque">
      <h3>Base frente a mejorado, en validación</h3>
      <div class="desliza">
        <table class="tabla">
          <thead><tr><th>Red</th><th>Qué cambia del base al mejorado</th><th class="num">F1 macro val.</th><th class="num">Brecha</th><th class="num">Parámetros</th></tr></thead>
          <tbody>
            <tr><td><span class="gana"><i class="clave c"></i>CNN</span></td><td>Base → G4: aumento de datos en línea en la GPU</td><td class="num">0,714 → <b>0,752</b></td><td class="num">0,142 → <b>0,033</b></td><td class="num">473.120</td></tr>
            <tr><td><span class="gana"><i class="clave m"></i>MLP</span></td><td>Base → GS01: solo color, una capa más, dropout 0,2</td><td class="num">0,458 → <b>0,563</b></td><td class="num">0,397 → 0,337</td><td class="num">1.411.904 → 1.059.648</td></tr>
          </tbody>
        </table>
      </div>
      <p class="nota">La comparación entre base y mejorado se hace en validación: el test se abre una sola vez, con el modelo elegido.</p>
    </div>
"""))

    # 8. Regularización y 9. Optimización, tal cual con el ojo del EFT
    cuerpo = regularizacion[regularizacion.index("\n") + 1:regularizacion.rindex("</section>")]
    cuerpo = reemplazar(cuerpo, '<p class="ojo">Regularización · IL 3.1</p>',
                        '<p class="ojo">Fase 4 · Regularización · Regularización, mejora y generalización 15 %</p>')
    cuerpo = reemplazar(cuerpo, "Ayuda lo que da variedad a los datos, y L2 no aporta en ninguna red",
                        "¿Qué técnica fue más efectiva? El aumento de datos en línea: +3,8 puntos y brecha de 0,033")
    hojas.append(hoja("regularizacion", cuerpo))
    cuerpo = optimizacion[optimizacion.index("\n") + 1:optimizacion.rindex("</section>")]
    cuerpo = reemplazar(cuerpo, '<p class="ojo">Optimización · IL 3.1</p>',
                        '<p class="ojo">Fase 4 · Optimización · Implementación de modelos 20 %</p>')
    hojas.append(hoja("optimizacion", cuerpo))

    # 10. Evaluación: métricas, ROC y matriz de confusión
    cuerpo = evaluacion[evaluacion.index("\n") + 1:evaluacion.index('    <div class="grafico-cab">\n      <h3>F1 por personaje en test</h3>')]
    cuerpo = reemplazar(cuerpo, '<p class="ojo">Evaluación en test · se abre una sola vez, con el modelo elegido</p>',
                        '<p class="ojo">Fase 5 · Evaluación · Validación, métricas y análisis comparativo 20 %</p>')
    # Para la defensa bastan la tabla y las curvas ROC: se quita la explicación larga, que sigue en la EP3
    cuerpo = cuerpo.replace(entre(cuerpo, '        <ul class="puntos">\n          <li><b>Qué mide.</b>', "</ul>\n",
                                  incluir_fin=True), "")
    cuerpo = reemplazar(cuerpo, '<div class="roc">', "<div>")
    veredicto = entre(comparacion, '<p class="final-veredicto">', "</p>", incluir_fin=True)
    hojas.append(hoja("evaluacion", cuerpo + f"""    <div class="dos">
      <figure>
        <figcaption class="nota">Matriz de confusión de la CNN en test, normalizada por fila: la diagonal es el recall de cada personaje (0,762 de media). Las manchas fuera de ella son pares parecidos o que salen juntos.</figcaption>
        <div class="lamina"><img src="{matriz}" width="{ancho_m}" height="{alto_m}" loading="lazy" alt="Matriz de confusión de 64 por 64 de la CNN, normalizada por fila, con una diagonal nítida y pocas manchas fuera de ella, como Selma predicha como Patty."></div>
      </figure>
      <div class="bloque">
        <h3>Lo que muestra la matriz</h3>
        <ul class="puntos">
          <li><b>Selma → Patty</b> en el 42,2 % de sus imágenes y <b>Todd → Rod</b> en el 30,0 %: dibujados casi iguales.</li>
          <li><b>Louie → Fat Tony</b> (22,4 %) y <b>Wiggum → Lou</b> (19,8 %): salen juntos en la escena.</li>
          <li>Ninguna de las 15 confusiones más frecuentes es de la familia Simpson.</li>
          <li>53 de 64 personajes tienen F1 ≥ 0,60 y ninguno queda bajo 0,30.</li>
        </ul>
        {veredicto}
      </div>
    </div>
"""))

    # 11. Errores y XAI
    confusiones = entre(evaluacion, '    <div class="dos">\n      <div class="bloque">\n        <h3><i class="clave m"></i> Confusiones',
                        "</p>", incluir_fin=True)
    confusiones = confusiones[:confusiones.rindex('    <p class="nota">')]
    bloque_xai = xai[xai.index('    <div class="xai">'):xai.rindex("</section>")]
    hojas.append(hoja("errores", cabecera(
        "Fase 5 · Errores y explicabilidad · Validación, métricas y análisis comparativo 20 %",
        "Los errores nombran a alguien parecido o presente, y Grad-CAM muestra dónde mira", "t-errores",
        "La CNN se equivoca en el 22,5 % del test. La confianza separa aciertos (0,78 de media) de errores (0,42), y "
        "en los diez errores más confiados el personaje predicho sí aparece en la imagen.")
        + confusiones + bloque_xai))

    # 12. Generalización y sesgos
    subgrupos = entre(sesgos, "    <h3>Accuracy de test por subgrupo</h3>", '    <div class="dos">')
    automatizacion = entre(sesgos, '      <div class="bloque">\n        <h3>Cuánto puede catalogar sola cada red</h3>',
                           '\n      <div class="bloque">\n        <h3>Implicancias éticas</h3>')
    hojas.append(hoja("generalizacion", cabecera(
        "Fase 5 · Generalización y sesgos · Regularización, mejora y generalización 15 %",
        "Generaliza, y la auditoría dice dónde no", "t-generalizacion")
        + """    <div class="dos">
      <div class="bloque">
        <h3>Evidencia de generalización</h3>
        <div class="desliza">
          <table class="tabla">
            <thead><tr><th>Indicador</th><th class="num">MLP</th><th class="num">CNN</th></tr></thead>
            <tbody>
              <tr><td>Brecha entrenamiento-validación del modelo final</td><td class="num">0,337</td><td class="num"><b>0,033</b></td></tr>
              <tr><td>F1 macro de validación → test</td><td class="num">0,563 → 0,557</td><td class="num">0,752 → 0,755</td></tr>
              <tr><td>Caída con imágenes alteradas (puntos)</td><td class="num">9,0</td><td class="num"><b>1,2</b></td></tr>
              <tr><td>Errores con confianza &gt; 0,80 cada 1.000</td><td class="num">56,7</td><td class="num"><b>19,4</b></td></tr>
            </tbody>
          </table>
        </div>
        <p class="nota">El test se abrió una sola vez y repite la validación: elegir entre 80 configuraciones no infló la cifra.</p>
      </div>
""" + automatizacion + "\n    </div>\n" + subgrupos))

    # 13. Despliegue: el prototipo
    hojas.append(hoja("prototipo", cabecera(
        "Fase 6 · Despliegue · Prototipo funcional",
        "Una imagen, un personaje y cuánto confiar en la respuesta", "t-prototipo",
        "<code>notebooks/Identificar_personaje.ipynb</code> carga los modelos finales, prepara la imagen igual que en "
        "el entrenamiento y entrega una ficha con el diagnóstico. No entrena nada.")
        + """    <ol class="flujo" aria-label="Flujo del prototipo">
      <li class="etapa"><span class="n">1</span><h3>Imagen</h3><span class="nota">Ruta, botón de subida, carpeta <code>imagenes_prueba/</code> o una original de test al azar.</span></li>
      <li class="etapa"><span class="n">2</span><h3>Misma preparación</h3><span class="nota">Imagen completa a 128 × 128 bilineal.</span></li>
      <li class="etapa propia"><span class="n">3</span><h3>CNN G4</h3><span class="nota">Personaje y cinco candidatas; el MLP da una segunda opinión.</span></li>
      <li class="etapa"><span class="n">4</span><h3>Nivel de confianza</h3><span class="nota">Frente al umbral elegido en validación (0,529).</span></li>
      <li class="etapa"><span class="n">5</span><h3>Ficha</h3><span class="nota">PNG y JSON con Grad-CAM, estabilidad y confusiones conocidas.</span></li>
    </ol>
    <div class="niveles">
      <div class="nivel alta"><h3>Alta: se acepta sola</h3><p class="regla">confianza ≥ 0,529</p><p>El 71,6 % del test, con un 90,4 % de acierto.</p></div>
      <div class="nivel media"><h3>Media: revisión humana</h3><p class="regla">0,25 ≤ confianza &lt; 0,529</p><p>Se muestran las cinco candidatas; la correcta está entre las tres primeras el 90,8 % de las veces.</p></div>
      <div class="nivel baja"><h3>Baja: no es confiable</h3><p class="regla">confianza &lt; 0,25</p><p>Probablemente fuera de lo que conoce: el modelo siempre responde uno de los 64.</p></div>
    </div>
""" + f"""    <figure>
      <figcaption class="nota">Ficha generada el 14-12-2026 con los modelos reales sobre la original de test que elige la semilla 42: Martin Prince, 85 %, nivel alto; el Grad-CAM cae en su cara aunque Skinner también está en la escena. El MLP coincide (84 %), pero en nivel medio, porque su umbral es 0,958. En la galería de 12 originales de test, la CNN acierta 7 y el MLP 3.</figcaption>
      <div class="lamina"><img src="{ficha}" width="{ancho_f}" height="{alto_f}" loading="lazy" alt="Ficha del prototipo: Martin Prince junto al director Skinner, con borde verde; su Grad-CAM se concentra en la cara de Martin y las cinco candidatas lo dejan al 85 %, sobre el umbral de 0,529."></div>
    </figure>
    <p class="demo"><b>Demo en vivo (≈ 1 min).</b> Abrir <code>notebooks/Identificar_personaje.ipynb</code> con el kernel <code>.venv-gpu</code>, dejar una imagen en <code>notebooks/imagenes_prueba/</code> y ejecutar todo. En otro equipo, <code>scripts/newDataset/preparar_prototipo.py</code> baja los modelos del Release <code>modelos-v1</code> (o de Kaggle Models).</p>
"""))

    # 14. Preguntas de la defensa
    preguntas = "\n".join(
        f'      <li><h3>{p}</h3><p>{r} <a href="#{d}">Ver hoja →</a></p>'
        f'<p class="respaldo"><b>{c}</b><span>{q}</span></p></li>'
        for p, r, c, q, d in PREGUNTAS)
    hojas.append(hoja("preguntas", cabecera(
        "Defensa · Informe, presentación y defensa técnica 15 %", "Las ocho preguntas orientadoras de la pauta, con la respuesta corta y la cifra que la respalda",
        "t-preguntas", "Son las de la pauta. Las preguntas son cruzadas: cualquier integrante puede recibir "
        "cualquiera, no solo las de la parte que expuso.")
        + f'    <ol class="preguntas">\n{preguntas}\n    </ol>\n'))

    # 15. Limitaciones, recomendaciones y más tiempo
    hojas.append(hoja("limitaciones", cabecera(
        "Limitaciones y recomendaciones para el negocio", "Un asistente que cataloga, no un catalogador autónomo",
        "t-limitaciones")
        + """    <div class="columnas">
      <div class="bloque">
        <h3>Limitaciones medidas</h3>
        <ul class="puntos">
          <li><b>Origen:</b> 0,67 de accuracy en fotogramas de episodio frente a 0,93 en Kaggle.</li>
          <li><b>Parecidos:</b> Patty y Selma, Rod y Todd; y los que salen juntos, como Louie y Fat Tony.</li>
          <li><b>Etiquetas con ruido:</b> imágenes en la carpeta equivocada.</li>
          <li><b>Conjunto cerrado:</b> siempre responde uno de los 64.</li>
          <li><b>Una semilla:</b> hasta 1,9 puntos de variación entre corridas.</li>
        </ul>
      </div>
      <div class="bloque">
        <h3>Recomendaciones para el negocio</h3>
        <ul class="puntos">
          <li>Aceptar sola la respuesta sobre 0,529 y mostrar tres sugerencias en el resto.</li>
          <li>En un archivo de episodios, planificar la revisión para un acierto cercano al 67 %.</li>
          <li>Limpiar las etiquetas antes de medir presencia en pantalla: contaría a Patty y a Lou 1,41 veces.</li>
          <li>No usarlo con fotos de personas reales; personajes y fotogramas son obras protegidas.</li>
        </ul>
      </div>
      <div class="bloque">
        <h3>Con más tiempo o recursos</h3>
        <ul class="puntos">
          <li>Transfer learning (EfficientNet, ResNet) en lugar de entrenar desde cero.</li>
          <li>Más épocas para G4, que seguía mejorando en la 60, y un aumento más fuerte.</li>
          <li>Calibración por temperatura y AdamW.</li>
          <li>Una caja por personaje (<code>detectar_cajas.py</code>) integrada al prototipo.</li>
          <li>Partición por episodio y varias semillas.</li>
        </ul>
      </div>
    </div>
"""))

    # 16. Conclusiones
    hojas.append(hoja("conclusiones", cabecera("Conclusiones", "Cuatro lecciones del proyecto", "t-conclusiones")
        + """    <ul class="lecciones">
      <li><h3>La representación decide</h3><p>Con el mismo pipeline, la CNN aprende la forma y sube la accuracy de 0,556 a 0,775 con menos de la mitad de parámetros; separa a los personajes que el color confunde.</p></li>
      <li><h3>La regularización útil da variedad</h3><p>El aumento de datos en línea fue la mejora clara: +3,8 puntos y una brecha de 0,033. L2 no aportó en ninguna red.</p></li>
      <li><h3>Comparar con el mismo presupuesto</h3><p>Con 35 épocas la ventaja del aumento en línea era la mitad. Un factor a la vez atribuye causas; la búsqueda ve las interacciones.</p></li>
      <li><h3>Desplegar con nivel de confianza</h3><p>La auditoría encontró el sesgo de origen y un umbral que permite catalogar tres de cada cuatro imágenes al 90 % de acierto; el prototipo lo convierte en una decisión para quien cataloga.</p></li>
    </ul>
    <p class="nota"><b>Todo está en el repositorio:</b> el informe de 12 páginas (<code>docs/Informe_EFT.md</code> y su PDF), los notebooks con sus salidas, el prototipo, y los modelos en el Release <code>modelos-v1</code> y en Kaggle Models.</p>
"""))

    enlaces = [("rubrica", "Rúbrica"), ("crisp-dm", "CRISP-DM"), ("negocio", "Negocio"), ("datos", "Datos"),
               ("preparacion", "Preparación"), ("modelos", "Modelos"), ("regularizacion", "Regularización"),
               ("optimizacion", "Optimización"), ("evaluacion", "Evaluación"), ("errores", "Errores y XAI"),
               ("generalizacion", "Generalización"), ("prototipo", "Prototipo"), ("preguntas", "Preguntas"),
               ("limitaciones", "Limitaciones"), ("conclusiones", "Conclusiones")]
    nav = ('<nav class="indice" aria-label="Secciones">\n  <div class="marco">\n'
           + "\n".join(f'    <a href="#{i}">{t}</a>' for i, t in enlaces)
           + '\n    <button type="button" class="boton-presentar" id="presentar" aria-pressed="false" '
             'title="Una diapositiva a la vez: ← → para moverse, Esc para salir">Presentar</button>\n  </div>\n</nav>\n')
    pie = ('<footer class="pie">\n  <div class="marco">\n    <p>Cifras de los resúmenes JSON de cada corrida (CNN del '
           '14-11-2026, MLP del 15-11-2026), de las salidas guardadas de los notebooks y de la ejecución del prototipo '
           'del 14-12-2026. Generada con <code>scripts/generar_presentacion_eft.py</code> a partir de la presentación '
           'de la EP3.</p>\n  </div>\n</footer>\n')
    controles = ('<div class="controles" role="group" aria-label="Controles de la presentación">'
                 '<button type="button" id="anterior" aria-label="Diapositiva anterior">←</button>'
                 '<span class="contador" id="contador" aria-live="polite">1 / 1</span>'
                 '<button type="button" id="siguiente" aria-label="Diapositiva siguiente">→</button>'
                 '<button type="button" id="salir">Salir (Esc)</button></div>\n')

    html = (head + portada + "\n" + nav + "\n<main class=\"marco\">\n\n" + "\n".join(hojas) + "\n</main>\n\n" + pie
            + '\n<div class="tip" id="tip" role="tooltip" hidden></div>\n' + controles + "\n" + script + "\n"
            + JS_PRESENTAR + "</body>\n</html>\n")

    # Comprobaciones: cada contenedor que el script de la EP3 usa sin comprobar sigue existiendo
    for id_ in ("tip", "curva-acc", "curva-loss", "t-configs", "g-metricas", "g-regularizacion", "g-configs",
                "g-shap", "roc-cnn", "roc-mlp", "c-cnn_base", "c-cnn_g4", "c-mlp_base", "c-mlp_gs01"):
        assert html.count(f'id="{id_}"') == 1, f"Falta o se repite el contenedor {id_}"
    for id_, _ in enlaces:
        assert html.count(f'id="{id_}"') == 1, f"Falta la hoja {id_}"
    DESTINO.write_text(html, encoding="utf-8")
    print(f"{DESTINO.name}: {len(html.encode('utf-8')) / 1024:.0f} KB, {len(re.findall(r'<(?:section|header)[^>]*data-diapositiva', html))} diapositivas")


if __name__ == "__main__":
    main()
