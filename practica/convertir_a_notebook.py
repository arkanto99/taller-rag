"""Genera el notebook de Colab a partir de taller_rag.py y prepara datos.zip para probarlo.

Uso, desde la carpeta practica/:   python convertir_a_notebook.py

- notebooks/taller_rag.ipynb: el notebook, sin la cabecera para desarrolladores y pidiendo GPU T4 en Colab.
- notebooks/datos.zip: el corpus, para subirlo a Colab mientras el repo no esté publicado.
"""
import os
import zipfile

import jupytext

CARPETA_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(CARPETA_REPO, "practica", "taller_rag.py")
NOTEBOOK = os.path.join(CARPETA_REPO, "notebooks", "taller_rag.ipynb")
ZIP_DATOS = os.path.join(CARPETA_REPO, "notebooks", "datos.zip")

# 1. El notebook
notebook = jupytext.read(SCRIPT)
notebook.cells = [celda for celda in notebook.cells if celda.cell_type != "raw"]  # la cabecera del script
notebook.metadata = {
    "accelerator": "GPU",
    "colab": {"gpuType": "T4", "provenance": []},
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
}
jupytext.write(notebook, NOTEBOOK, fmt="ipynb")
print("Notebook:", NOTEBOOK, "-", len(notebook.cells), "celdas")

# 2. El corpus en un zip, con la carpeta datos/ dentro
with zipfile.ZipFile(ZIP_DATOS, "w", zipfile.ZIP_DEFLATED) as zip_datos:
    for raiz, _, ficheros in os.walk(os.path.join(CARPETA_REPO, "datos")):
        for fichero in ficheros:
            ruta = os.path.join(raiz, fichero)
            zip_datos.write(ruta, os.path.relpath(ruta, CARPETA_REPO))
print("Corpus:", ZIP_DATOS, "-", round(os.path.getsize(ZIP_DATOS) / 1024), "KB")
