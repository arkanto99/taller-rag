"""Precalcula con bge-m3 los vectores de todos los fragmentos del taller y los guarda en datos/vectores_bge_m3.npz.

Uso, desde la carpeta practica/:   python precalcular_vectores.py
Hay que volver a ejecutarlo si cambia el texto de algún material (guías, tutoría, apuntes) o la forma de trocear.

Guarda pares (texto para buscar, vector). Se calculan las variantes que el notebook puede producir con los
valores por defecto: con y sin CONTEXTUALIZAR, para el índice A (este curso), la guía del curso pasado y la
guía de la otra asignatura. Si en el notebook un fragmento cambia (por ejemplo, al mover un deslizador), su
texto no estará en el fichero y el notebook lo calculará en el momento.
"""
import contextlib
import io
import os
import time

import numpy as np

CARPETA_PRACTICA = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(CARPETA_PRACTICA, "taller_rag.py")
SALIDA = os.path.join(CARPETA_PRACTICA, "..", "datos", "vectores_bge_m3.npz")

# Ejecutamos el script del taller hasta justo antes de cargar los vectores guardados, sin la sección 1 (el LLM).
codigo = open(SCRIPT, encoding="utf-8").read()
inicio_seccion_1 = codigo.index("# %% [markdown]\n# ## 1.")
inicio_seccion_2 = codigo.index("# %% [markdown]\n# ## 2.")
hasta_los_vectores = codigo.index("# %% [markdown]\n# ### Los vectores de todos los fragmentos")
codigo = codigo[:inicio_seccion_1] + codigo[inicio_seccion_2:hasta_los_vectores]

os.chdir(CARPETA_PRACTICA)
variables = {"__name__": "__main__"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(codigo, SCRIPT, "exec"), variables)

textos = []
for contextualizar in [True, False]:
    variables["CONTEXTUALIZAR"] = contextualizar
    conjuntos = [
        variables["trocear_todo"]([variables["guia"]], [variables["tutoria"]], variables["apuntes"]),
        variables["trocear_guia_por_bloques"](variables["guia_curso_pasado"]),
        variables["trocear_guia_por_bloques"](variables["leer_guia"]("guia_ml_2026-27.json")),
    ]
    for fragmentos in conjuntos:
        for fragmento in fragmentos:
            if fragmento["texto_busqueda"] not in textos:
                textos.append(fragmento["texto_busqueda"])
print(len(textos), "textos distintos", flush=True)

inicio = time.time()
vectores = variables["vectorizar"](textos)
print(f"Vectores: {vectores.shape}, {vectores.dtype}, {time.time() - inicio:.0f} s", flush=True)

np.savez_compressed(SALIDA, textos=np.array(textos), vectores=vectores.astype(np.float32))
print("Guardado en", os.path.abspath(SALIDA))
