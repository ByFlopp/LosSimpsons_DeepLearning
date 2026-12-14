"""Exporta un informe en Markdown a PDF A4 con un navegador Chromium (Edge o Chrome) sin interfaz.

El `.md` es el entregable: se lee en GitHub como el README de un proyecto. Este script lo convierte a HTML con una
hoja de estilos de impresión A4, lo imprime a PDF con `--headless --print-to-pdf` (no hace falta pandoc ni LaTeX) y
cuenta las páginas con pypdf. Las imágenes se resuelven relativas a la carpeta del `.md`.

Uso, desde la raíz del repositorio:
    .venv-gpu/Scripts/python.exe scripts/exportar_informe.py                     # docs/Informe_EFT.md -> .pdf
    .venv-gpu/Scripts/python.exe scripts/exportar_informe.py --paginas 12        # falla si no son 12 páginas
    .venv-gpu/Scripts/python.exe scripts/exportar_informe.py --html informe.html # guarda también el HTML

Necesita `markdown-it-py` y `pypdf` (`pip install markdown-it-py pypdf`) y Edge o Chrome; si el navegador no está en
una ruta conocida, se indica con `--navegador`.
"""

import argparse
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from markdown_it import MarkdownIt
from pypdf import PdfReader

RAIZ = Path(__file__).resolve().parents[1]

NAVEGADORES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
]
NOMBRES = ["msedge", "google-chrome", "chromium", "chromium-browser", "chrome"]

ESTILO = """
@page {
  size: A4;
  margin: 15mm 15mm 16mm 15mm;
  @bottom-right { content: counter(page) " / " counter(pages); font: 8pt "Segoe UI", Arial, sans-serif; color: #6b7080; }
  @bottom-left { content: "Informe técnico del EFT · TLY1102"; font: 8pt "Segoe UI", Arial, sans-serif; color: #6b7080; }
}
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10pt; line-height: 1.38; color: #1f2430; margin: 0; }
h1 { font-size: 17pt; line-height: 1.2; margin: 0 0 6pt; color: #14213d; }
h2 { font-size: 12.5pt; margin: 13pt 0 5pt; padding-bottom: 2pt; border-bottom: 1.6pt solid #2f6db5; color: #14213d;
     break-after: avoid; }
h2 em { font-weight: 400; font-size: 9.5pt; color: #5b6170; }
h3 { font-size: 10.5pt; margin: 9pt 0 4pt; color: #14213d; break-after: avoid; }
p { margin: 0 0 5pt; text-align: justify; hyphens: auto; }
ul, ol { margin: 0 0 5pt; padding-left: 16pt; }
li { margin: 1pt 0; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 7pt; font-size: 8.5pt; line-height: 1.27;
        break-inside: avoid; }
th, td { border: 0.6pt solid #c9ccd5; padding: 2.2pt 4pt; vertical-align: top; text-align: left; }
th { background: #eef2f8; }
tr:nth-child(even) td { background: #fafbfc; }
code { font-family: Consolas, "JetBrains Mono", monospace; font-size: 8pt; background: #f1f3f6; padding: 0 2pt;
       border-radius: 2pt; }
pre { background: #f4f5f8; border: 0.6pt solid #d8dbe2; padding: 5pt 7pt; font-size: 7.8pt; line-height: 1.3;
      break-inside: avoid; margin: 4pt 0 7pt; }
pre code { background: none; padding: 0; }
img { max-width: 100%; }
p > img:only-child { display: block; margin: 4pt auto 2pt; }
p[align="center"] { text-align: center; margin: 4pt 0 2pt; break-inside: avoid; }
img[align="right"] { float: right; margin: 0 0 4pt 10pt; }
p > em:only-child { display: block; font-size: 8.1pt; color: #5b6170; text-align: center; margin: 0 6pt 8pt; }
a { color: #2f6db5; text-decoration: none; }
h2, h3, table, pre, img, p[align="center"] { break-inside: avoid; }
p:has(> img), p[align="center"] { break-after: avoid; }  /* la figura no se separa de su leyenda */
.salto { break-before: page; }
"""


def buscar_navegador(indicado=None):
    candidatos = [indicado] if indicado else [*NAVEGADORES, *filter(None, map(shutil.which, NOMBRES))]
    for candidato in candidatos:
        if candidato and Path(candidato).is_file():
            return candidato
    sys.exit("No se encontró Edge ni Chrome: indícalo con --navegador RUTA.")


def a_html(ruta_md):
    texto = ruta_md.read_text(encoding="utf-8")
    md = MarkdownIt("commonmark", {"html": True, "typographer": False}).enable("table")
    cuerpo = md.render(texto)
    titulo = re.search(r"^# (.+)$", texto, flags=re.M)
    base = ruta_md.parent.resolve().as_uri() + "/"
    return (
        "<!DOCTYPE html>\n<html lang=\"es\"><head><meta charset=\"utf-8\">"
        f"<title>{html.escape(titulo.group(1) if titulo else ruta_md.stem)}</title>"
        f"<base href=\"{base}\"><style>{ESTILO}</style></head>\n<body>\n{cuerpo}</body></html>\n"
    )


def ruta_larga(ruta):
    """En Windows, TEMP suele venir en forma corta (C:/Users/NOMBRE~1/...) y Edge, con una ruta así en
    --user-data-dir o --print-to-pdf, termina sin error y sin escribir el PDF."""
    return Path(os.path.realpath(ruta))


def esperar_archivo(ruta, limite=180):
    """En Windows, msedge.exe delega en otro proceso y termina antes de que el PDF esté escrito: se espera a que
    exista y a que su tamaño deje de cambiar."""
    tamano_anterior, inicio = -1, time.monotonic()
    while time.monotonic() - inicio < limite:
        tamano = ruta.stat().st_size if ruta.is_file() else -1
        if tamano > 0 and tamano == tamano_anterior:
            return True
        tamano_anterior = tamano
        time.sleep(1)
    return False


def imprimir_pdf(navegador, ruta_html, ruta_pdf):
    ruta_pdf.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as perfil:
        orden = [
            navegador, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run",
            f"--user-data-dir={ruta_larga(perfil)}", "--virtual-time-budget=10000",
            f"--print-to-pdf={ruta_larga(ruta_pdf)}", ruta_larga(ruta_html).as_uri(),
        ]
        subprocess.run(orden, check=True, capture_output=True, timeout=180)
        if not esperar_archivo(ruta_pdf):
            sys.exit("El navegador no generó el PDF.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("informe", nargs="?", type=Path, default=RAIZ / "docs" / "Informe_EFT.md")
    parser.add_argument("--pdf", type=Path, help="destino del PDF (por defecto, junto al .md)")
    parser.add_argument("--html", type=Path, help="guardar también el HTML intermedio")
    parser.add_argument("--paginas", type=int, help="número de páginas esperado: si no coincide, termina con error")
    parser.add_argument("--navegador", help="ruta de Edge o Chrome")
    args = parser.parse_args()

    ruta_md = args.informe.resolve()
    ruta_pdf = (args.pdf or ruta_md.with_suffix(".pdf")).resolve()
    faltan = [
        destino for destino in re.findall(r"(?:!\[[^\]]*\]\(|src=\")([^)\"]+)", ruta_md.read_text(encoding="utf-8"))
        if not destino.startswith("http") and not (ruta_md.parent / destino).is_file()
    ]
    if faltan:
        sys.exit("Imágenes que no existen: " + ", ".join(faltan))

    documento = a_html(ruta_md)
    if args.html:
        args.html.write_text(documento, encoding="utf-8")
    with tempfile.TemporaryDirectory() as carpeta:
        ruta_html = Path(carpeta) / "informe.html"
        ruta_html.write_text(documento, encoding="utf-8")
        imprimir_pdf(buscar_navegador(args.navegador), ruta_html, ruta_pdf)

    paginas = len(PdfReader(ruta_pdf).pages)
    palabras = len(re.findall(r"\w+", re.sub(r"<[^>]+>|\]\([^)]*\)", " ", ruta_md.read_text(encoding="utf-8"))))
    print(f"{ruta_pdf.name}: {paginas} páginas A4, {os.path.getsize(ruta_pdf) / 1e6:.1f} MB; {palabras} palabras en el .md")
    if args.paginas and paginas != args.paginas:
        sys.exit(f"Se esperaban {args.paginas} páginas y el PDF tiene {paginas}.")


if __name__ == "__main__":
    main()
