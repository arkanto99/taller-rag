"""Genera los notebooks de Colab a partir de los scripts de practica/ y prepara datos.zip para probarlos.

Uso, desde la carpeta practica/:   python convertir_a_notebook.py

- notebooks/taller_rag.ipynb y notebooks/preguntale_a_tu_pdf.ipynb: los notebooks, sin la cabecera para
  desarrolladores y sin pedir GPU en Colab (en el taller se usa Gemini).
- notebooks/datos.zip: el corpus del primer notebook en un zip. No va a GitHub: sirve para probar el notebook
  en Colab sin descargar el repo (se sube con el panel de archivos y la preparación lo usa).
"""
import os
import zipfile

import jupytext

CARPETA_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = ["taller_rag.py", "preguntale_a_tu_pdf.py"]
ZIP_DATOS = os.path.join(CARPETA_REPO, "notebooks", "datos.zip")

# 1. Los notebooks
for script in SCRIPTS:
    notebook = jupytext.read(os.path.join(CARPETA_REPO, "practica", script))
    notebook.cells = [celda for celda in notebook.cells if celda.cell_type != "raw"]  # la cabecera del script
    for numero, celda in enumerate(notebook.cells, start=1):
        celda.id = f"celda-{numero:02d}"  # identificadores fijos: al regenerar, git solo ve los cambios de verdad
    # Sin "accelerator": Colab abre el notebook sin GPU, como en el taller (con Gemini como modelo de lenguaje)
    notebook.metadata = {
        "colab": {"provenance": []},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
    }
    destino = os.path.join(CARPETA_REPO, "notebooks", script.replace(".py", ".ipynb"))
    jupytext.write(notebook, destino, fmt="ipynb")
    print("Notebook:", destino, "-", len(notebook.cells), "celdas")

# 2. El corpus en un zip, con la carpeta datos/ dentro
with zipfile.ZipFile(ZIP_DATOS, "w", zipfile.ZIP_DEFLATED) as zip_datos:
    for raiz, _, ficheros in os.walk(os.path.join(CARPETA_REPO, "datos")):
        for fichero in ficheros:
            ruta = os.path.join(raiz, fichero)
            zip_datos.write(ruta, os.path.relpath(ruta, CARPETA_REPO))
print("Corpus:", ZIP_DATOS, "-", round(os.path.getsize(ZIP_DATOS) / 1024), "KB")
