# -*- coding: utf-8 -*-
# ---
# Práctica del taller "Pregúntale a tus documentos: introducción a los sistemas RAG".
#
# Versión en Python puro del futuro notebook (formato "percent" de jupytext):
#   - "# %%" empieza una celda de código y "# %% [markdown]" una de texto.
#   - Los comentarios "#@param" y "#@title" son los formularios de Colab; en Python no hacen nada.
# Se ejecuta entero con:   python taller_rag.py      (desde la carpeta practica/)
# Se convierte con:        python convertir_a_notebook.py   (genera también notebooks/datos.zip)
#
# Estado: secciones 0 a 10, con los cambios de la primera revisión en Colab. Falta la 11.
# Fuera de Colab necesita Ollama en marcha con el modelo: ollama pull qwen3:4b-instruct-2507-q4_K_M
# ---

# %% [markdown]
# # Pregúntale a tus documentos: construimos un RAG paso a paso
#
# En la primera parte vimos cómo funciona un RAG con el asistente de una asignatura. Ahora vamos a construir
# uno pieza a pieza para la asignatura *Inferencia estadística*, con su guía de estudio, la grabación de una
# tutoría y sus apuntes. En la teoría la asignatura era *Análisis de datos educativos*; aquí usamos otra
# porque tiene apuntes reales en abierto. La guía sigue la misma plantilla y la PEC funciona igual. La
# pregunta de partida es la misma:
#
# > **"¿Es obligatoria la PEC y cuánto cuenta en la nota final?"**
#
# ### Antes de empezar
# - Hace falta una cuenta de Google. Si la de tu universidad no deja usar Colab, usa una personal.
# - Todo se ejecuta en un ordenador de Google, no en el tuyo: en tu portátil no se instala ni se descarga nada.
# - Si Colab avisa de que el notebook no lo ha creado Google, pulsa *Ejecutar de todos modos*.
# - Para conservar tus cambios: *Archivo → Guardar una copia en Drive*. Si no, se pierden al cerrar.
# - Colab apaga su ordenador tras un rato sin uso. Al volver otro día, hay que ejecutar otra vez desde el
#   principio.
#
# ### Cómo se usa este notebook
# - Cada bloque gris es una *celda*. Se ejecuta con el botón ▶ de su izquierda o con `Mayús + Intro`.
# - Hay que ejecutarlas en orden, de arriba abajo. Lo más cómodo es, al empezar, *Entorno de ejecución →
#   Ejecutar todas*: la preparación y las descargas se hacen mientras lees.
# - Si te has quedado atrás o te has saltado alguna celda, pulsa en la celda a la que quieres llegar y usa
#   *Entorno de ejecución → Ejecutar anteriores* (`Ctrl + F8`).
# - No hace falta escribir código. En algunas celdas hay deslizadores o cajas de texto para cambiar un valor:
#   cámbialo y vuelve a ejecutar la celda.
# - Las celdas cuyo código no hace falta leer están plegadas: solo se ve su título. Si tienes curiosidad,
#   pulsa *Mostrar código*.
# - Si algo falla, vuelve a ejecutar la celda. Si sigue fallando: menú *Entorno de ejecución → Reiniciar sesión*
#   y ejecuta otra vez desde el principio.
#
# ### Lo esencial
# Si vas con prisa, céntrate en las secciones 1 (el problema), 3 (trocear), 4 y 5 (buscar por significado),
# 8 (la guía del curso pasado), 9 (generar la respuesta) y el final de la 10 ("Qué dicen los resultados").
# Las secciones 2, 6 y 7 y las medidas de la 10 son para profundizar: ejecútalas, pero no hace falta
# detenerse en ellas.

# %% [markdown]
# ## 0. Preparación
#
# Esta celda instala las librerías (código ya hecho que vamos a usar) y descarga los
# documentos del taller. Tarda un par de minutos.

# %% cellView="form"
#@title Preparación (no hace falta leer el código)
import glob
import html
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
import unicodedata
import urllib.request

import numpy as np
import torch

EN_COLAB = "google.colab" in sys.modules
EN_NOTEBOOK = "ipykernel" in sys.modules  # Colab o Jupyter; si no, es el script en Python
HAY_GPU = torch.cuda.is_available()

# El modelo de lenguaje (sección 1). En nuestro ordenador o en un Colab con GPU: Qwen3 con Ollama.
# En un Colab sin GPU, Qwen3 sería lentísimo: usamos un modelo de Google en sus servidores (google.colab.ai).
USAR_OLLAMA = HAY_GPU or not EN_COLAB
if USAR_OLLAMA:
    MODELO = "qwen3:4b-instruct-2507-q4_K_M"
else:
    MODELO = "google/gemini-3.5-flash-lite"

REPO_DEL_TALLER = "https://github.com/arkanto99/taller-rag"  # de aquí se descargan los documentos del taller


def ejecutar(orden):
    """Ejecuta una orden del sistema. Si falla, enseña el error y se para."""
    resultado = subprocess.run(orden, shell=True, capture_output=True, text=True)
    if resultado.returncode != 0:
        print(resultado.stdout[-2000:])
        print(resultado.stderr[-2000:])
        raise RuntimeError("Ha fallado la orden: " + orden)


def ollama_responde():
    """True si el servidor de Ollama está en marcha en este ordenador."""
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=2)
        return True
    except OSError:
        return False


if EN_COLAB:
    # Si la celda se ejecuta otra vez, se salta lo que ya está hecho.
    print("1/4 Instalando librerías…")
    ejecutar("pip install -q chromadb==1.5.9 rank-bm25==0.2.2 ollama==0.6.4 sentence-transformers==6.3.0")

    if USAR_OLLAMA:
        print("2/4 Instalando y arrancando Ollama…")
        if shutil.which("ollama") is None:
            ejecutar("apt-get update -qq && apt-get install -y -qq zstd")
            ejecutar("curl -fsSL https://ollama.com/download/ollama-linux-amd64.tar.zst | zstd -d | tar -x -C /usr")
        if not ollama_responde():
            subprocess.Popen(["ollama", "serve"], stdout=open("/content/ollama.log", "w"), stderr=subprocess.STDOUT)
            for _ in range(60):  # espera hasta 30 s a que el servidor responda
                if ollama_responde():
                    break
                time.sleep(0.5)

        print("3/4 Descargando el modelo de lenguaje (unos 2,5 GB)…")
        ejecutar("ollama pull " + MODELO)
    else:
        print("2/4 y 3/4: este Colab no tiene GPU, así que no instalamos Ollama. El modelo de lenguaje será",
              MODELO, "en los servidores de Google.")

    print("4/4 Preparando los documentos del taller…")
    zips_subidos = glob.glob("/content/datos*.zip")  # p. ej. "datos.zip" o "datos (1).zip"; no entra en Drive
    if zips_subidos:
        print("Uso los documentos de", zips_subidos[0])
        ejecutar(f"mkdir -p /content/taller-rag/practica && unzip -q -o '{zips_subidos[0]}' -d /content/taller-rag")
    elif not os.path.isdir("/content/taller-rag"):
        try:
            ejecutar("git clone -q --depth 1 " + REPO_DEL_TALLER + " /content/taller-rag")
        except RuntimeError:
            raise RuntimeError("No he podido descargar los documentos del repo. Sube datos.zip con el panel "
                               "de archivos (icono de carpeta, a la izquierda) y vuelve a ejecutar esta celda.") from None
    os.chdir("/content/taller-rag/practica")
elif not ollama_responde():
    print("AVISO: Ollama no está en marcha. Ábrelo y comprueba que tienes el modelo:  ollama pull " + MODELO)

if HAY_GPU:
    print("GPU:", torch.cuda.get_device_name(0))
elif EN_COLAB:
    print("Sin GPU, como en el taller: todo funciona, pero algunas celdas tardan un poco más.")
else:
    print("AVISO: Python no ve ninguna GPU. Todo funcionará, pero algunas celdas irán más despacio.")
print("Modelo de lenguaje:", MODELO)

import pandas as pd

pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 200)

if os.path.isdir("datos"):
    CARPETA_DATOS = "datos"
else:
    CARPETA_DATOS = os.path.join("..", "datos")

# Los apuntes de la Universidad de Granada no están en nuestro repo: los descargamos de su repositorio
# original, siempre de la misma versión (un commit fijo), para que el texto no cambie.
APUNTES_UGR = ("https://raw.githubusercontent.com/libreim/inferencia-estadistica/"
               "40b0c1325b1335423464ef749483486f647ee2ef/StatisticalInference/Sections/")
CARPETA_APUNTES = os.path.join(CARPETA_DATOS, "apuntes_ugr")
os.makedirs(CARPETA_APUNTES, exist_ok=True)
for nombre in ["Intro.tex", "Familias.tex", "Estimacion.tex", "Exponencial.tex", "Hipotesis.tex", "Bayesiana.tex"]:
    destino = os.path.join(CARPETA_APUNTES, nombre)
    if os.path.exists(destino):
        continue  # ya descargado
    try:
        with urllib.request.urlopen(APUNTES_UGR + nombre, timeout=30) as respuesta:
            contenido = respuesta.read()
    except OSError:
        raise RuntimeError("No he podido descargar los apuntes de la Universidad de Granada de " + APUNTES_UGR
                           + ". Comprueba la conexión y vuelve a ejecutar esta celda.") from None
    with open(destino, "wb") as fichero:
        fichero.write(contenido)
    print("Descargado de los apuntes de la Universidad de Granada:", nombre)


if EN_NOTEBOOK:
    from IPython.display import HTML, display


def mostrar_html(codigo_html):
    """En el notebook, muestra el HTML (colores, columnas…). En Python, solo el texto."""
    if EN_NOTEBOOK:
        display(HTML(codigo_html))
    else:
        texto = re.sub(r"<br>|</div>|</p>", "\n", codigo_html)
        print(html.unescape(re.sub(r"<[^>]+>", "", texto)))


def mostrar_en_columnas(columnas_html):
    """Pone varios recuadros en columnas; si no caben, pasan a la fila de abajo."""
    mostrar_html('<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:10px">'
                 + "".join(columnas_html) + "</div>")


def texto_plegable(texto, caracteres=150):
    """El principio del texto; al pulsar encima se despliega entero."""
    if len(texto) <= caracteres:
        return html.escape(texto)
    principio = html.escape(texto[:caracteres].replace("\n", " ")) + "…"
    return ("<details style='text-align: left'><summary>" + principio + "</summary>"
            "<div style='white-space: pre-wrap'>" + html.escape(texto) + "</div></details>")


def mostrar(tabla):
    """Muestra una tabla. En el notebook, la columna "texto" sale recortada: pulsa encima para verla entera."""
    if not EN_NOTEBOOK:
        print(tabla.to_string(index=False, max_colwidth=90))
        print()
        return
    if "texto" in tabla.columns:
        tabla = tabla.assign(texto=tabla["texto"].apply(texto_plegable))
    mostrar_html(tabla.to_html(index=False, escape=False))


print("Listo. Documentos en:", os.path.abspath(CARPETA_DATOS))

# %% [markdown]
# ## 1. El problema: preguntar a un modelo de lenguaje sin darle documentos
#
# *En la teoría, apertura y apartado 1: "Respuesta de un chatbot general", "Alucinaciones" y "Respuestas sin
# fuente".*
#
# El modelo de lenguaje depende de si el Colab tiene GPU (lo dice la celda de preparación). En el taller
# trabajamos sin GPU.
# - Sin GPU: Gemini Flash-Lite, un modelo de Google que funciona en sus servidores y al que Colab da acceso
#   gratis. Responde rápido, pero es un modelo cerrado: lo que escribimos viaja a Google, y Google decide los
#   límites de uso y si sigue siendo gratis.
# - Con GPU, o en tu propio ordenador: Qwen3 4B Instruct, un modelo pequeño (4.000 millones de parámetros) y
#   abierto. Funciona con **Ollama**, un programa que descarga modelos abiertos y los ejecuta en la propia
#   máquina. En tu ordenador o en un servidor de la UNED, las preguntas y los documentos no salen de casa; en
#   Colab, en cambio, la máquina es de Google aunque el modelo sea abierto.
#
# La **temperatura** controla cuánto azar hay al elegir cada palabra de la respuesta. Con Ollama la ponemos a
# 0: el modelo elige siempre la palabra más probable, así que las respuestas casi no cambian de una vez a
# otra. Casi: pequeñas diferencias de cálculo pueden cambiar alguna palabra y, a partir de ahí, el resto de la
# respuesta. Con Gemini en Colab no se puede elegir la temperatura.

# %%
if USAR_OLLAMA:
    import ollama
else:
    from google.colab import ai

def preguntar_al_modelo(mensajes):
    """Envía los mensajes al modelo y devuelve el texto de su respuesta."""
    if USAR_OLLAMA:
        # num_ctx: cuánto texto puede leer de una vez; num_predict: longitud máxima de la respuesta.
        # Las dos se miden en tokens, los trozos de palabra con los que trabaja el modelo.
        opciones = {"temperature": 0, "num_ctx": 8192, "num_predict": 400}
        respuesta = ollama.chat(model=MODELO, messages=mensajes, options=opciones)
        return respuesta.message.content
    # google.colab.ai recibe un único texto: juntamos los mensajes, con el de sistema delante
    texto = "\n\n".join(mensaje["content"] for mensaje in mensajes)
    return ai.generate_text(texto, model_name=MODELO)


PREGUNTA = "¿Es obligatoria la PEC y cuánto cuenta en la nota final?"
print(preguntar_al_modelo([{"role": "user", "content": PREGUNTA}]))

# %% [markdown]
# Mira la respuesta: ¿sabe de qué asignatura le hablamos? ¿Dice de dónde saca los datos? ¿Es información de
# la UNED o de otra institución?
#
# En la celda siguiente puedes cambiar la pregunta y volver a ejecutarla.

# %%
MI_PREGUNTA = "¿Cuándo son las tutorías de Inferencia estadística?"  #@param {type:"string"}
print(preguntar_al_modelo([{"role": "user", "content": MI_PREGUNTA}]))

# %% [markdown]
# ## 2. Los materiales
#
# *En la teoría, apartado 3 (decisión 1): "¿Cómo convertimos los materiales en texto?" y "La guía de estudio
# es una plantilla de campos".*
#
# Nuestro asistente tiene tres tipos de materiales:
# - La guía de estudio de este curso (2026/27) y la del curso pasado (2025/26). Son *ficticias*, pero siguen
#   la plantilla de las guías de la UNED.
# - La transcripción automática de una tutoría grabada, también ficticia.
# - Unos apuntes reales de la misma materia: los de *Inferencia Estadística* de la Universidad de Granada
#   (Herrera Poyatos et al.), escritos en LaTeX y publicados con licencia CC BY 4.0. La celda de preparación
#   los descarga de su repositorio de GitHub (libreim/inferencia-estadistica).

# %% cellView="form"
#@title Funciones para leer los documentos
def leer_guia(nombre_fichero):
    """Lee una guía de estudio guardada en JSON."""
    with open(os.path.join(CARPETA_DATOS, nombre_fichero), encoding="utf-8") as f:
        return json.load(f)


def leer_documento(nombre_fichero):
    """Lee un documento de texto con su ficha al principio, entre dos líneas "---".

    Devuelve la ficha (un diccionario) y el texto.
    """
    with open(os.path.join(CARPETA_DATOS, nombre_fichero), encoding="utf-8") as f:
        contenido = f.read()
    _, cabecera, texto = contenido.split("---\n", 2)
    ficha = {}
    for linea in cabecera.strip().splitlines():
        clave, valor = linea.split(":", 1)
        ficha[clave.strip()] = valor.strip()
    return ficha, texto.strip()


def leer_tex(nombre_fichero):
    with open(os.path.join(CARPETA_DATOS, "apuntes_ugr", nombre_fichero), encoding="utf-8") as f:
        return f.read()


guia = leer_guia("guia_ie_2026-27.json")
guia_curso_pasado = leer_guia("guia_ie_2025-26.json")
tutoria = leer_documento("tutoria_ie_2027-03-12.txt")

# Cada capítulo de los apuntes es un tema de la asignatura.
CAPITULOS = {
    "Intro.tex": 1,
    "Familias.tex": 2,
    "Estimacion.tex": 3,
    "Exponencial.tex": 4,
    "Hipotesis.tex": 5,
    "Bayesiana.tex": 6,
}
apuntes = {}
for fichero in CAPITULOS:
    apuntes[fichero] = leer_tex(fichero)

print("Guía:", guia["asignatura"], guia["curso"], "·", len(guia["bloques"]), "bloques")
print("Tutoría:", tutoria[0]["fecha"], "·", len(tutoria[1].splitlines()), "intervenciones")
print("Apuntes:", len(apuntes), "capítulos ·", sum(len(t.split()) for t in apuntes.values()), "palabras")

# %% [markdown]
# ### La guía es una plantilla de campos
#
# Cada bloque de la guía es una lista de campos con una **etiqueta** y un **valor**. Si al sacar el texto
# del PDF se pierde esa estructura, los valores quedan sueltos y, si hay campos vacíos, ya no se sabe qué
# valor va con qué etiqueta. Compara las dos versiones del bloque de la prueba presencial:

# %% cellView="form"
#@title Dos formas de sacar el texto de un bloque de la guía
def bloque_como_texto_plano(bloque):
    """Simula una extracción que pierde la estructura: etiquetas y valores, todo seguido."""
    trozos = [bloque["titulo"]]
    for campo in bloque["campos"]:
        trozos.append(campo["etiqueta"])
        trozos.append(campo["valor"])  # los valores vacíos desaparecen sin dejar rastro
    return " ".join(t for t in trozos if t)


def bloque_campo_a_campo(bloque):
    """Conserva la estructura: "etiqueta: valor", y "—" si el campo está vacío."""
    trozos = [bloque["titulo"]]
    for campo in bloque["campos"]:
        valor = campo["valor"] if campo["valor"] else "—"
        if campo["etiqueta"]:
            trozos.append(campo["etiqueta"] + ": " + valor)
        else:
            trozos.append(valor)
    return " · ".join(trozos)


def buscar_bloque(guia, id_bloque):
    for bloque in guia["bloques"]:
        if bloque["id"] == id_bloque:
            return bloque
    raise ValueError("No hay ningún bloque con id " + id_bloque)


prueba_presencial = buscar_bloque(guia, "presencial")
# Enseñamos solo los cuatro campos de antes de los comentarios, que es donde están los vacíos
plano = bloque_como_texto_plano(prueba_presencial)
print("SIN ESTRUCTURA:\n", plano[plano.find("% del examen"):plano.find("Comentarios")], "\n")
campos = bloque_campo_a_campo(prueba_presencial).split(" · ")
print("CAMPO A CAMPO (los mismos campos, uno por línea):")
print("\n".join(campos[-5:-1]))

# %% [markdown]
# ### Los apuntes están en LaTeX
#
# En matemáticas, los apuntes se escriben casi siempre en LaTeX: texto con órdenes como `\begin{definition}`
# o `\textbf{…}` y fórmulas entre símbolos `$`. Las órdenes de formato las quitamos. Las fórmulas las
# conservamos en LaTeX: ayudan poco a buscar, porque nadie pregunta en LaTeX, pero el modelo de lenguaje las
# necesita para responder. Suele entenderlas, porque ha visto mucho LaTeX al entrenarse, aunque un modelo
# pequeño puede equivocarse con las fórmulas largas.
#
# De las imágenes guardamos solo el pie. Se podrían aprovechar: un modelo que entiende imágenes puede
# describirlas una vez, al preparar el índice, y esa descripción se busca como cualquier otro texto. Pero es
# más complejo y más caro de montar.

# %% cellView="form"
#@title Limpiar el LaTeX
# Entornos de LaTeX que se convierten en una palabra que se pueda leer.
NOMBRES_DE_ENTORNOS = {
    "definition": "Definición.", "thm": "Teorema.", "lem": "Lema.", "prop": "Proposición.",
    "cor": "Corolario.", "proof": "Demostración.", "ex": "Ejemplo.", "remark": "Observación.",
    "itemize": "", "enumerate": "", "center": "",
}


def limpiar_latex(fuente):
    """Quita las órdenes de formato de LaTeX y deja el texto y las fórmulas."""
    texto = re.sub(r"(?<!\\)%.*", "", fuente)                                  # comentarios
    texto = re.sub(r"\\begin\{figure\}.*?\\caption\{(.*?)\}.*?\\end\{figure\}",
                   r"[Figura: \1]", texto, flags=re.DOTALL)                     # figuras → su pie
    texto = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", "[Figura]", texto, flags=re.DOTALL)
    for entorno, nombre in NOMBRES_DE_ENTORNOS.items():
        texto = re.sub(r"\\begin\{" + entorno + r"\}\[(.*?)\]", nombre[:-1] + r" (\1).", texto)  # título opcional
        texto = texto.replace("\\begin{" + entorno + "}", nombre)
        texto = texto.replace("\\end{" + entorno + "}", "")
    texto = re.sub(r"\\(label|ref|eqref|cite)\{.*?\}", "", texto)              # referencias internas
    texto = re.sub(r"\\(section|subsection|subsubsection)\{(.*?)\}", r"\2", texto)  # títulos
    texto = re.sub(r"\\(textbf|emph|textit)\{(.*?)\}", r"\2", texto)           # negritas y cursivas
    texto = texto.replace("\\item", "-").replace("\\qedhere", "")
    texto = re.sub(r"[ \t]+", " ", texto)                                      # espacios repetidos
    texto = re.sub(r"\n\s*\n+", "\n\n", texto)                                 # líneas en blanco repetidas
    return texto.strip()


ejemplo = apuntes["Hipotesis.tex"][apuntes["Hipotesis.tex"].find("\\subsection{Errores"):][:900]
print("LATEX ORIGINAL:\n", ejemplo, "\n")
print("LIMPIO:\n", limpiar_latex(ejemplo))

# %% [markdown]
# ### Normalizar para buscar
#
# Una misma cosa aparece escrita de varias formas. La tutoría es una transcripción automática: donde la tutora
# dijo "PEC", la máquina escribió "pe ce". Los apuntes dicen "error de tipo 1" y un estudiante preguntará por
# el "error de tipo I". Por eso guardamos dos versiones de cada texto: la original, para mostrarla y citarla
# al devolver la respuesta, y otra normalizada, que solo se usa para buscar. En la normalizada, además, si
# aparece una sigla se añade al final qué significa.
#
# En un sistema real, la pregunta pasaría por la misma normalización (quien escriba "tipo 1" encontraría
# "tipo I"). Aquí, para no complicar el código, solo normalizamos los fragmentos.

# %% cellView="form"
#@title Normalizar el texto para buscar
SUSTITUCIONES = [
    ("pe ce", "PEC"),
    ("pe valor", "p-valor"),
    ("Neiman Pirson", "Neyman-Pearson"),
    ("uve eme pe", "UMP"),
    ("erre", "R"),
    ("excel", "Excel"),
    ("tipo uno", "tipo I"),
    ("tipo dos", "tipo II"),
    ("tipo 1", "tipo I"),
    ("tipo 2", "tipo II"),
]
# Siglas propias: si aparecen en un fragmento, se añade al final qué significan.
SIGLAS = {
    "PEC": "prueba de evaluación continua",
    "UMP": "uniformemente más potente",
}


def normalizar_para_buscar(texto):
    """Aplica las sustituciones de la lista y explica las siglas. El texto original no se toca."""
    for original, normalizado in SUSTITUCIONES:
        texto = re.sub(r"\b" + re.escape(original) + r"\b", normalizado, texto, flags=re.IGNORECASE)
    for sigla, significado in SIGLAS.items():
        if re.search(r"\b" + sigla + r"\b", texto):
            texto = texto + " (" + sigla + ": " + significado + ")"
    return texto


for linea in tutoria[1].splitlines():
    if linea.startswith("[14:50]") or linea.startswith("[13:00]"):
        print("ORIGINAL:   ", linea)
        print("NORMALIZADO:", normalizar_para_buscar(linea), "\n")

# %% [markdown]
# ## 3. Trocear
#
# *En la teoría, apartado 3 (decisión 2): "Tamaño y forma de los fragmentos", "Cuando el corte cae a mitad de
# un campo" y "Troceamos por bloque de la guía".*
#
# ### Tamaño fijo
# Primero, la forma más sencilla: cortar la guía cada cierto número de palabras, con o sin solape. El
# solape repite las últimas palabras de un fragmento al principio del siguiente, para que lo que queda
# cortado aparezca entero en uno de los dos.
#
# Mira cómo queda el bloque de la PEC: con 110 palabras, un fragmento termina en "Ponderación de la" y el
# siguiente empieza por "PEC en la nota final: 30 %", sin decir de qué asignatura ni de qué curso. Mueve los
# deslizadores y prueba con solape.

# %% cellView="form"
#@title Trocear la guía cada N palabras
PALABRAS_POR_FRAGMENTO = 110  #@param {type:"slider", min:20, max:300, step:10}
SOLAPE = 0  #@param {type:"slider", min:0, max:50, step:5}

if SOLAPE >= PALABRAS_POR_FRAGMENTO:
    SOLAPE = PALABRAS_POR_FRAGMENTO // 2
    print(f"AVISO: el solape tiene que ser menor que el tamaño del fragmento. Uso un solape de {SOLAPE} palabras.")

# Un color para cada solape: el primero (entre los fragmentos 1 y 2) amarillo, el segundo azul, el tercero verde…
COLORES = ["#fff3a3",  # amarillo
           "#cfe8ff",  # azul
           "#c8f0c8",  # verde
           "#ffd1dc",  # rosa
           "#ffd8a8",  # naranja
           "#e0d0ff",  # lila
           "#b8f0ec",  # turquesa
           "#e8dcc8"]  # beis


def color_del_solape(numero_de_solape):
    return f"background:{COLORES[numero_de_solape % len(COLORES)]}; color:black"


def guia_palabra_a_palabra(guia):
    """Toda la guía campo a campo, como una lista de (palabra, bloque del que viene)."""
    palabras = []
    for bloque in guia["bloques"]:
        unidad = guia["id"] + "#" + bloque["id"]
        for palabra in bloque_campo_a_campo(bloque).split():
            palabras.append((palabra, unidad))
    return palabras


def trocear_tamano_fijo(guia, palabras_por_fragmento, solape):
    """Corta la guía cada N palabras. Cada fragmento empieza 'solape' palabras antes de que acabe el anterior."""
    palabras = guia_palabra_a_palabra(guia)
    paso = palabras_por_fragmento - solape
    fragmentos = []
    for inicio in range(0, len(palabras), paso):
        trozo = palabras[inicio:inicio + palabras_por_fragmento]
        unidades = []
        for _, unidad in trozo:
            if unidad not in unidades:
                unidades.append(unidad)
        numero = len(fragmentos) + 1
        fragmentos.append({
            "id": guia["id"] + "#fragmento-" + str(numero).zfill(2),
            "texto": " ".join(p for p, _ in trozo),
            "unidades": unidades,  # de qué bloques de la guía tiene algo este fragmento
            "ficha": {"asignatura": guia["asignatura"], "curso": guia["curso"], "tipo": guia["tipo"]},
        })
        if inicio + palabras_por_fragmento >= len(palabras):
            break
    return fragmentos


def trozo_con_solapes_en_color(texto, solape, numero, total):
    """Pinta las palabras que el fragmento número 'numero' (empezando en 0) comparte con el anterior y el siguiente."""
    palabras = texto.split()
    pintadas = []
    for i, palabra in enumerate(palabras):
        if numero > 0 and i < solape:  # compartidas con el anterior: el solape número 'numero - 1'
            pintadas.append(f'<span style="{color_del_solape(numero - 1)}">{html.escape(palabra)}</span>')
        elif numero < total - 1 and i >= len(palabras) - solape:  # compartidas con el siguiente: el solape 'numero'
            pintadas.append(f'<span style="{color_del_solape(numero)}">{html.escape(palabra)}</span>')
        else:
            pintadas.append(html.escape(palabra))
    return " ".join(pintadas)


trozos = trocear_tamano_fijo(guia, PALABRAS_POR_FRAGMENTO, SOLAPE)
print(len(trozos), "fragmentos; aquí, los que tienen algo del bloque de la PEC.")
if SOLAPE > 0:
    print("Cada color marca las palabras que comparten dos fragmentos seguidos:")

columnas = []
for numero, trozo in enumerate(trozos):
    if guia["id"] + "#pec" in trozo["unidades"]:
        texto = trozo_con_solapes_en_color(trozo["texto"], SOLAPE, numero, len(trozos))
        columnas.append(f'<div style="border:1px solid #999; border-radius:6px; padding:8px; font-size:13px">'
                        f'<b>{trozo["id"]}</b><br>{texto}</div>')
mostrar_en_columnas(columnas)

# %% [markdown]
# ### Troceamos por estructura
#
# En lugar de cortar cada N palabras, cortamos donde el propio material dice que acaba una unidad:
# - La guía, por bloques (la PEC, la prueba presencial, la nota final…).
# - Los apuntes, por apartados del LaTeX. Si un apartado es muy largo, se parte por párrafos.
# - La tutoría no tiene apartados: la cortamos en tramos de unos minutos. Es un tamaño fijo, pero medido en
#   tiempo, y nunca parte una intervención por la mitad.
#
# Así cada fragmento se entiende por sí solo, pero hay que programar un troceado distinto para cada tipo de
# material.

# %% cellView="form"
#@title Funciones para trocear por estructura (no hace falta leer el código)
CONTEXTUALIZAR = True  # la casilla está en la celda "Una línea de contexto delante"


def nuevo_fragmento(id_fragmento, contexto, texto, unidades, ficha):
    """Un fragmento: el texto original para citar y el texto normalizado (con su contexto) para buscar."""
    if CONTEXTUALIZAR:
        texto_busqueda = "[" + contexto + "] " + normalizar_para_buscar(texto)
    else:
        texto_busqueda = normalizar_para_buscar(texto)
    return {"id": id_fragmento, "contexto": contexto, "texto": texto, "texto_busqueda": texto_busqueda,
            "unidades": unidades, "ficha": ficha}


def trocear_guia_por_bloques(guia):
    fragmentos = []
    for bloque in guia["bloques"]:
        apartado = bloque["apartado"].split(". ", 1)[1]  # "10. Sistema de evaluación" → "Sistema de evaluación"
        contexto = guia["asignatura"] + " · Guía " + guia["curso"] + " · " + apartado
        id_fragmento = guia["id"] + "#" + bloque["id"]
        ficha = {"asignatura": guia["asignatura"], "curso": guia["curso"], "tipo": guia["tipo"],
                 "apartado": apartado}
        fragmentos.append(nuevo_fragmento(id_fragmento, contexto, bloque_campo_a_campo(bloque),
                                          [id_fragmento], ficha))
    return fragmentos


def minutos(marca):
    """'14:20' → 14,33 minutos."""
    mm, ss = marca.split(":")
    return int(mm) + int(ss) / 60


def trocear_tutoria(documento, minutos_por_tramo):
    """Agrupa las intervenciones de la transcripción en tramos de unos minutos."""
    ficha_doc, texto = documento
    tramos = []
    for linea in texto.splitlines():
        marca = linea[1:6]  # "[14:20] TUTORA: …" → "14:20"
        if not tramos or minutos(marca) - minutos(tramos[-1][0]) >= minutos_por_tramo:
            tramos.append([marca])  # empieza un tramo nuevo
        tramos[-1].append(linea)
    fragmentos = []
    for tramo in tramos:
        marca_inicio, lineas = tramo[0], tramo[1:]
        unidades = [ficha_doc["id"] + "#" + l[1:6] for l in lineas]
        contexto = ficha_doc["asignatura"] + " · Tutoría del " + ficha_doc["fecha"] + " · minuto " + marca_inicio
        ficha = {"asignatura": ficha_doc["asignatura"], "curso": ficha_doc["curso"], "tipo": ficha_doc["tipo"],
                 "apartado": "minuto " + marca_inicio}
        fragmentos.append(nuevo_fragmento(ficha_doc["id"] + "#" + marca_inicio, contexto, "\n".join(lineas),
                                          unidades, ficha))
    return fragmentos


def a_identificador(titulo):
    """'Errores de los tests de hipótesis' → 'errores-de-los-tests-de-hipotesis'"""
    return re.sub(r"[^a-z0-9]+", "-", quitar_tildes(titulo.lower())).strip("-")


def quitar_tildes(texto):
    sin_tildes = unicodedata.normalize("NFD", texto)
    return "".join(c for c in sin_tildes if unicodedata.category(c) != "Mn")


def partir_por_parrafos(texto, maximo_de_palabras):
    """Junta párrafos seguidos hasta llegar al máximo de palabras."""
    partes = [""]
    for parrafo in texto.split("\n\n"):
        if partes[-1] and len((partes[-1] + " " + parrafo).split()) > maximo_de_palabras:
            partes.append("")
        partes[-1] = (partes[-1] + "\n\n" + parrafo).strip()
    return partes


def trocear_apuntes_tex(nombre_fichero, fuente, tema, asignatura, curso):
    """Un fragmento por apartado (\\section, \\subsection o \\subsubsection) de un capítulo en LaTeX."""
    piezas = re.split(r"\\(section|subsection|subsubsection)\{(.*?)\}", fuente)
    # piezas = [lo de antes del primer título, nivel, título, contenido, nivel, título, contenido, …]
    id_documento = "apuntes-ugr-" + a_identificador(nombre_fichero.replace(".tex", ""))
    capitulo, apartado = "", ""
    unidades_usadas = []
    fragmentos = []
    for i in range(1, len(piezas), 3):
        nivel, titulo, contenido = piezas[i], piezas[i + 1], piezas[i + 2]
        if nivel == "section":
            capitulo = titulo
        if nivel == "subsection":
            apartado = titulo
        unidad = id_documento + "#" + a_identificador(titulo)
        if unidad in unidades_usadas:  # dos subapartados con el mismo título: se añade el apartado
            unidad = id_documento + "#" + a_identificador(apartado + " " + titulo)
        unidades_usadas.append(unidad)
        texto = limpiar_latex(contenido)
        if len(texto.split()) < 20:  # títulos sin texto propio (el contenido está en los subapartados)
            continue
        contexto = asignatura + " · Apuntes · Tema " + str(tema) + ". " + capitulo
        if titulo != capitulo:
            contexto = contexto + " · " + titulo
        ficha = {"asignatura": asignatura, "curso": curso, "tipo": "apuntes", "apartado": titulo, "tema": tema}
        partes = partir_por_parrafos(texto, MAXIMO_DE_PALABRAS_APUNTES)
        for numero, parte in enumerate(partes, start=1):
            id_fragmento = unidad if len(partes) == 1 else unidad + "-" + str(numero)
            fragmentos.append(nuevo_fragmento(id_fragmento, contexto, parte, [unidad], ficha))
    return fragmentos


def trocear_todo(guias, tutorias, apuntes):
    fragmentos = []
    for g in guias:
        fragmentos += trocear_guia_por_bloques(g)
    for t in tutorias:
        fragmentos += trocear_tutoria(t, MINUTOS_POR_TRAMO)
    for nombre_fichero, fuente in apuntes.items():
        fragmentos += trocear_apuntes_tex(nombre_fichero, fuente, CAPITULOS[nombre_fichero],
                                          "Inferencia estadística", "2026/27")
    return fragmentos


def columna(titulo, texto):
    """Una columna con título y el texto tal cual (respetando los saltos de línea)."""
    return (f'<div style="border:1px solid #999; border-radius:6px; padding:8px; font-size:13px">'
            f'<b>{html.escape(titulo)}</b>'
            f'<div style="white-space:pre-wrap; max-height:340px; overflow:auto; margin-top:6px">{html.escape(texto)}</div>'
            f'</div>')

# %% [markdown]
# Mueve los deslizadores y vuelve a ejecutar la celda: cambian el número y el tamaño de los fragmentos de la
# tutoría y de los apuntes. La guía no cambia, porque se trocea siempre por bloques.

# %%
MINUTOS_POR_TRAMO = 2  #@param {type:"slider", min:1, max:6, step:1}
MAXIMO_DE_PALABRAS_APUNTES = 350  #@param {type:"slider", min:100, max:1000, step:50}

# De momento, solo los materiales de este curso. La guía del curso pasado entra en la sección 8.
fragmentos_de_prueba = trocear_todo([guia], [tutoria], apuntes)

# Cuántos fragmentos salen de cada material y de qué tamaño
filas = []
for f in fragmentos_de_prueba:
    filas.append({"material": f["ficha"]["tipo"], "palabras": len(f["texto"].split())})
resumen = pd.DataFrame(filas).groupby("material")["palabras"].agg(["count", "mean", "min", "max"]).round(0)
resumen.columns = ["fragmentos", "palabras de media", "mínimo", "máximo"]
print(len(fragmentos_de_prueba), "fragmentos en total")
mostrar(resumen.reset_index())

# Un ejemplo de cada material
ejemplo_guia = [f for f in fragmentos_de_prueba if f["id"] == "guia-ie-2026-27#pec"][0]
ejemplo_tutoria = [f for f in fragmentos_de_prueba if f["ficha"]["tipo"] != "apuntes" and "pe ce" in f["texto"]][0]
ejemplo_apuntes = [f for f in fragmentos_de_prueba if f["id"].startswith("apuntes-ugr-hipotesis#errores-de-los-tests")][0]
mostrar_en_columnas([columna(f["id"], f["texto"]) for f in [ejemplo_guia, ejemplo_tutoria, ejemplo_apuntes]])

# %% [markdown]
# ### Una línea de contexto delante
#
# Como vimos en la sección 2, cada fragmento guarda el texto original, que es el que se cita, y otro
# normalizado para buscar. A este segundo le añadimos ahora, si `CONTEXTUALIZAR` está activado, una línea
# delante que dice de dónde sale. Así "cuenta un treinta por ciento" deja de estar huérfano: se sabe que es
# de *Inferencia estadística*, de una tutoría y de qué minuto.
#
# Activa y desactiva `CONTEXTUALIZAR` y vuelve a ejecutar la celda: mira cómo empieza el texto para buscar.

# %%
CONTEXTUALIZAR = True  #@param {type:"boolean"}

# Volvemos a trocear con la casilla como esté (tarda un instante: aquí aún no hay vectores)
fragmentos_de_prueba = trocear_todo([guia], [tutoria], apuntes)
ejemplo_tutoria = [f for f in fragmentos_de_prueba if f["ficha"]["tipo"] != "apuntes" and "pe ce" in f["texto"]][0]

mostrar_en_columnas([
    columna("Texto original (para citar)", ejemplo_tutoria["texto"]),
    columna("Texto para buscar", ejemplo_tutoria["texto_busqueda"]),
])

# %% cellView="form"
#@title Todos los fragmentos (pulsa en un texto para verlo entero)
mostrar(pd.DataFrame({"id": [f["id"] for f in fragmentos_de_prueba],
                      "palabras": [len(f["texto"].split()) for f in fragmentos_de_prueba],
                      "texto": [f["texto"] for f in fragmentos_de_prueba]}))

# %% [markdown]
# ## 4. Embeddings
#
# *En la teoría, apartado 2: "Un texto se convierte en una lista de números", "Lo parecido queda cerca" y
# "Qué cuenta como parecido"; apartado 3 (decisión 3): "Elegir el modelo de embeddings".*
#
# Cargamos un modelo de embeddings multilingüe, **bge-m3**, el que vimos en la teoría.
# La primera vez hay que descargarlo (unos 2 GB): tarda dos o tres minutos.

# %%
from sentence_transformers import SentenceTransformer

MODELO_EMBEDDINGS = "BAAI/bge-m3"
modelo = SentenceTransformer(MODELO_EMBEDDINGS)


def vectorizar(textos):
    """Convierte una lista de textos en vectores normalizados (de longitud 1: así el coseno es un simple producto)."""
    return modelo.encode(textos, normalize_embeddings=True)


f_pec = [f for f in fragmentos_de_prueba if f["id"] == "guia-ie-2026-27#pec"][0]
vector_pec = vectorizar([f_pec["texto_busqueda"]])[0]
print("El bloque de la PEC se convierte en", len(vector_pec), "números. Los primeros:")
print(np.round(vector_pec[:8], 2))

# %% [markdown]
# ### ¿Cuánto se parecen dos textos?
#
# Para comparar dos vectores se usa la **similitud del coseno**: mide si los dos vectores "apuntan" hacia el
# mismo sitio, como dos flechas. Vale 1 si apuntan exactamente igual y, en principio, puede bajar hasta −1.
#
# Estos números no son porcentajes: dos frases sin ninguna relación dan ya bastante más de 0, y dos frases
# que dicen casi lo mismo pueden quedarse lejos de 1. Por eso un número suelto dice poco: el buscador no mira
# el valor, sino el orden. Ordena los fragmentos de más a menos parecido y se queda con los primeros.
#
# En la tercera pareja, "test" significa cosas distintas (examen tipo test y test de hipótesis): mira si el
# modelo se deja engañar por la palabra.

# %%
def similitud(texto_a, texto_b):
    vector_a, vector_b = vectorizar([texto_a, texto_b])
    return float(np.dot(vector_a, vector_b))


PAREJAS = [
    ("¿Es obligatoria la PEC?", "¿Hay PEC? Sí · Trabajo práctico obligatorio…"),
    ("¿Cuánto cuenta el trabajo?", "Ponderación de la PEC en la nota final: 30 %"),
    ("¿El examen es tipo test?", "Un test de hipótesis es una regla que permite dividir el espacio muestral…"),
    ("¿Es obligatoria la PEC?", "La familia exponencial incluye la distribución normal y la binomial"),  # sin relación
]

for frase_a, frase_b in PAREJAS:
    print(f"{similitud(frase_a, frase_b):.2f}   {frase_a}  ↔  {frase_b}")

# %% [markdown]
# Prueba con dos frases tuyas:

# %%
MI_FRASE_1 = "¿Cuándo hay que entregar el trabajo?"  #@param {type:"string"}
MI_FRASE_2 = "Fecha aproximada de entrega del trabajo: 15 de mayo"  #@param {type:"string"}

print(f"{similitud(MI_FRASE_1, MI_FRASE_2):.2f}   {MI_FRASE_1}  ↔  {MI_FRASE_2}")

# %% [markdown]
# ### Los vectores de todos los fragmentos
#
# Para poder buscar necesitamos el vector de cada fragmento. Es el cálculo más lento del notebook: en un Colab
# sin GPU tarda varios minutos. Por eso los traemos calculados de antemano con el mismo modelo. Si falta
# alguno, se calcula en el momento.
#
# A partir de aquí, el índice se construye siempre con los mismos valores (tramos de dos minutos, apartados
# de hasta 350 palabras y con la línea de contexto), aunque hayas movido los deslizadores de la sección 3.

# %%
# Los fragmentos del índice, con los valores de referencia
MINUTOS_POR_TRAMO = 2
MAXIMO_DE_PALABRAS_APUNTES = 350
CONTEXTUALIZAR = True
fragmentos = trocear_todo([guia], [tutoria], apuntes)

# Los vectores guardados son de bge-m3: si cambias MODELO_EMBEDDINGS, no sirven y se calculan todos.
if MODELO_EMBEDDINGS == "BAAI/bge-m3":
    guardados = np.load(os.path.join(CARPETA_DATOS, "vectores_bge_m3.npz"))
    VECTORES_GUARDADOS = dict(zip(guardados["textos"], guardados["vectores"]))
else:
    VECTORES_GUARDADOS = {}


def vectorizar_fragmentos(fragmentos):
    """Vectores de los fragmentos: los guardados si están; los que falten (porque el texto ha cambiado) se calculan."""
    textos = [f["texto_busqueda"] for f in fragmentos]
    faltan = [t for t in textos if t not in VECTORES_GUARDADOS]
    if faltan:
        print(f"Calculando {len(faltan)} vectores que no estaban guardados…")
        for texto, vector in zip(faltan, vectorizar(faltan)):
            VECTORES_GUARDADOS[texto] = vector
    return np.array([VECTORES_GUARDADOS[t] for t in textos])


vectores = vectorizar_fragmentos(fragmentos)
print(len(vectores), "fragmentos, cada uno con un vector de", vectores.shape[1], "números")

# %% [markdown]
# ### Un mapa de los fragmentos
#
# Para dibujar los vectores en un plano, reducimos sus 1024 números (los de bge-m3) a solo 2. El mapa es como una sombra: dos
# puntos que salen juntos en el dibujo pueden no estar tan cerca de verdad, y los ejes no significan nada
# concreto. El buscador no usa este dibujo, sino todos los números. Aun así, sirve para ver qué materiales
# quedan cerca de la pregunta (la estrella).

# %% cellView="form"
#@title Mapa de los fragmentos (reducido a dos dimensiones para poder dibujarlo)
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

DESTACADOS = ["guia-ie-2026-27#pec", "guia-ie-2026-27#otras", "guia-ie-2026-27#nota",
              "guia-ie-2026-27#presencial", "tutoria-ie-2027-03-12#14:30"]
COLORES_POR_TIPO = {"guía de estudio": "#004739", "tutoría grabada": "#8FA8C8", "apuntes": "#A8433A"}
AMPLIACION = 0.08  # tamaño de la zona ampliada, como fracción del mapa entero


def pintar_puntos(eje, fragmentos, puntos, ids_con_nombre):
    """Dibuja cada fragmento como un punto y pone su nombre a los de la lista. La pregunta es el último punto."""
    for i, fragmento in enumerate(fragmentos):
        color = COLORES_POR_TIPO.get(fragmento["ficha"]["tipo"], "grey")
        eje.scatter(puntos[i, 0], puntos[i, 1], color=color, s=40, alpha=0.8)
        if fragmento["id"] in ids_con_nombre:
            eje.annotate(fragmento["id"].split("#")[1], puntos[i], fontsize=9, xytext=(4, 3),
                         textcoords="offset points")
    eje.scatter(puntos[-1, 0], puntos[-1, 1], marker="*", s=300, color="#E0A100", zorder=3)
    eje.set_xticks([])
    eje.set_yticks([])


def dibujar_mapa(fragmentos, vectores, pregunta, titulo=""):
    """Mapa general y, al lado, la zona de la pregunta ampliada."""
    puntos = PCA(n_components=2).fit_transform(np.vstack([vectores, vectorizar([pregunta])]))
    estrella = puntos[-1]

    # La zona ampliada: un recuadro alrededor de la estrella
    radio_x = AMPLIACION * (puntos[:, 0].max() - puntos[:, 0].min())
    radio_y = AMPLIACION * (puntos[:, 1].max() - puntos[:, 1].min())
    ids_cerca = []
    for i, fragmento in enumerate(fragmentos):
        if abs(puntos[i, 0] - estrella[0]) < radio_x and abs(puntos[i, 1] - estrella[1]) < radio_y:
            ids_cerca.append(fragmento["id"])

    figura, (izquierda, derecha) = plt.subplots(1, 2, figsize=(15, 6))
    pintar_puntos(izquierda, fragmentos, puntos, DESTACADOS)
    izquierda.add_patch(plt.Rectangle((estrella[0] - radio_x, estrella[1] - radio_y), 2 * radio_x, 2 * radio_y,
                                      fill=False, linestyle="--", color="grey"))
    izquierda.set_title(titulo)
    for tipo, color in COLORES_POR_TIPO.items():
        izquierda.scatter([], [], color=color, label=tipo)
    izquierda.legend()

    pintar_puntos(derecha, fragmentos, puntos, ids_cerca)
    derecha.set_xlim(estrella[0] - radio_x, estrella[0] + radio_x)
    derecha.set_ylim(estrella[1] - radio_y, estrella[1] + radio_y)
    derecha.set_title("De cerca: los vecinos de la pregunta")
    plt.show()


PREGUNTA_MAPA = "¿Es obligatoria la PEC y cuánto cuenta en la nota final?"
dibujar_mapa(fragmentos, vectores, PREGUNTA_MAPA, "Fragmentos según bge-m3 (la estrella es la pregunta)")

# %% [markdown]
# ## 5. El índice y la búsqueda
#
# *En la teoría, apartado 2: "Un RAG tiene dos etapas principales" (el paso "Índice") y "Buscar es encontrar
# los vecinos más cercanos".*
#
# El índice es una tabla: para cada fragmento, su texto, su vector y su ficha (de qué asignatura, curso y tipo
# de material es; lo que se suele llamar *metadatos*). Buscar es convertir la
# pregunta en vector con el mismo modelo, compararla con todos los fragmentos y quedarse con los *k* más parecidos.

# %%
indice = pd.DataFrame({
    "id": [f["id"] for f in fragmentos],
    "texto": [f["texto"] for f in fragmentos],
    "vector": list(vectores),
    "curso": [f["ficha"]["curso"] for f in fragmentos],
    "tipo": [f["ficha"]["tipo"] for f in fragmentos],
})
mostrar(indice.head(4))

# %%
K = 4  #@param {type:"slider", min:1, max:10, step:1}
PREGUNTA = "¿Es obligatoria la PEC y cuánto cuenta en la nota final?"  #@param {type:"string"}


def buscar_por_significado(pregunta, indice, k):
    """Compara la pregunta con todos los fragmentos del índice y devuelve los k más parecidos."""
    vector_pregunta = vectorizar([pregunta])[0]
    similitudes = []
    for vector in indice["vector"]:
        similitudes.append(float(np.dot(vector_pregunta, vector)))
    resultado = indice.assign(similitud=np.round(similitudes, 3))
    resultado = resultado.sort_values("similitud", ascending=False).head(k)
    return resultado[["id", "similitud", "texto"]]


mostrar(buscar_por_significado(PREGUNTA, indice, K))

# %% [markdown]
# ## 6. Una base de datos vectorial
#
# *En la teoría apenas aparece; aquí la vemos con calma.*
#
# Nuestra tabla funciona, pero tiene límites:
# - Vive en la memoria: si se cierra el notebook, se pierde. Aquí los vectores vienen calculados de un
#   fichero, pero en un sistema real habría que guardarlo todo en algún sitio.
# - Para buscar compara la pregunta con todos los fragmentos, uno a uno: con 100 da igual, con 10 millones no.
# - Filtrar por la ficha ("solo el curso 2026/27") o actualizar un documento hay que programarlo a mano.
#
# Una **base de datos vectorial** guarda lo mismo que nuestra tabla (texto, vector y ficha), pero:
# - Puede guardarlo en disco, y se puede actualizar: añadir la guía nueva, borrar la vieja.
# - Busca rápido entre millones de vectores: en lugar de comparar con todos, sigue "atajos" entre vecinos
#   y encuentra los más cercanos casi siempre (búsqueda *aproximada*).
# - Filtra por los campos de la ficha mientras busca.
#
# Usamos **ChromaDB**, una de las más sencillas, en memoria, para no dejar ficheros en el Colab. Hay muchas
# otras:
#
# | Herramienta | Qué es |
# |---|---|
# | Chroma, Qdrant, Milvus, Weaviate | Bases de datos vectoriales |
# | FAISS | Una librería de búsqueda de vecinos, sin el resto de la base de datos |
# | pgvector | Añade vectores a PostgreSQL, una base de datos clásica |
# | Elasticsearch, OpenSearch | Buscadores de texto que también guardan vectores |

# %%
import chromadb

cliente = chromadb.EphemeralClient()  # en memoria; con chromadb.PersistentClient("carpeta") se guarda en disco


def crear_coleccion(nombre, fragmentos, vectores):
    """Guarda los fragmentos en una colección de ChromaDB: id, texto, vector y ficha."""
    try:
        cliente.delete_collection(nombre)  # por si la celda se ejecuta dos veces
    except Exception:
        pass
    coleccion = cliente.create_collection(nombre, metadata={"hnsw:space": "cosine"})
    coleccion.add(
        ids=[f["id"] for f in fragmentos],
        documents=[f["texto"] for f in fragmentos],
        embeddings=np.array(vectores),
        metadatas=[f["ficha"] for f in fragmentos],
    )
    return coleccion


def buscar_en_coleccion(coleccion, pregunta, k, filtro=None):
    """Busca los k fragmentos más cercanos a la pregunta. 'filtro' restringe por la ficha."""
    respuesta = coleccion.query(query_embeddings=vectorizar([pregunta]), n_results=k, where=filtro)
    filas = []
    for id_, distancia, ficha, texto in zip(respuesta["ids"][0], respuesta["distances"][0],
                                             respuesta["metadatas"][0], respuesta["documents"][0]):
        filas.append({"id": id_, "similitud": round(1 - distancia, 3), "curso": ficha["curso"], "texto": texto})
    return pd.DataFrame(filas)


coleccion = crear_coleccion("asignatura", fragmentos, vectores)
print("Fragmentos en la base de datos:", coleccion.count())

# %%
PREGUNTA_CHROMA = "¿Es obligatoria la PEC y cuánto cuenta en la nota final?"  #@param {type:"string"}
K_CHROMA = 4  #@param {type:"slider", min:1, max:10, step:1}

mostrar(buscar_en_coleccion(coleccion, PREGUNTA_CHROMA, K_CHROMA))

# %% [markdown]
# Compara con la tabla de la sección 5, que tiene la misma pregunta y el mismo *k*: ¿salen los mismos
# fragmentos y en el mismo orden? Con un centenar de fragmentos, la búsqueda aproximada no suele fallar; con
# millones, alguna vez se salta un vecino.

# %% [markdown]
# ## 7. Por palabras, por significado o las dos
#
# *En la teoría, apartado 3 (decisión 3): "Por palabras, por significado o las dos" y "Buscamos por palabras
# y por significado".*
#
# **BM25** busca coincidencias de palabras: puntúa más los fragmentos que contienen las palabras de la
# pregunta, sobre todo si son palabras raras (como "PEC") y si el fragmento es corto. Antes de contar, se pasa todo a
# minúsculas, se quitan las tildes y se descartan las palabras vacías ("de", "la", "que"…). Solo salen los
# fragmentos que comparten alguna palabra con la pregunta, así que a veces salen menos de *k*.
#
# BM25 trabaja con el texto para buscar de la sección 3 (con su línea de contexto y las siglas explicadas),
# aunque la tabla enseñe el original. Por eso un fragmento puede salir por una palabra que no ves, como
# "Inferencia" o "Guía".

# %%
from rank_bm25 import BM25Okapi

PALABRAS_VACIAS = set("""a al algo como con cual cuando de del el ella en es esa ese eso esta este esto
    hay la las le lo los me mi muy no o para pero por que qué se si sí sin sobre su sus te tu un una uno y ya""".split())


def palabras_para_bm25(texto):
    """'¿Es obligatoria la PEC?' → ['obligatoria', 'pec']"""
    palabras = re.findall(r"\w+", quitar_tildes(texto.lower()))
    return [p for p in palabras if p not in PALABRAS_VACIAS]


def preparar_bm25(fragmentos):
    return BM25Okapi([palabras_para_bm25(f["texto_busqueda"]) for f in fragmentos])


def buscar_por_palabras(pregunta, fragmentos, bm25, k):
    puntos = bm25.get_scores(palabras_para_bm25(pregunta))
    filas = []
    for fragmento, p in zip(fragmentos, puntos):
        filas.append({"id": fragmento["id"], "puntos": round(float(p), 2), "texto": fragmento["texto"]})
    tabla = pd.DataFrame(filas).sort_values("puntos", ascending=False)
    return tabla[tabla["puntos"] > 0].head(k)


PREGUNTA_BM25 = "¿Es obligatoria la PEC y cuánto cuenta en la nota final?"  #@param {type:"string"}
K_BM25 = 4  #@param {type:"slider", min:1, max:10, step:1}

bm25 = preparar_bm25(fragmentos)
print("Palabras que busca BM25:", palabras_para_bm25(PREGUNTA_BM25))
mostrar(buscar_por_palabras(PREGUNTA_BM25, fragmentos, bm25, K_BM25))

# %% [markdown]
# ### Juntar las dos listas: RRF
#
# Cada buscador devuelve su lista ordenada, pero sus puntuaciones no se pueden sumar: BM25 da números como
# 7,3 y el coseno, números como 0,62. La **fusión por puestos** (*Reciprocal Rank
# Fusion*, RRF) no mira las puntuaciones, solo el puesto: da a cada fragmento 1/(60 + puesto) por cada lista
# en la que sale, y lo suma.
#
# - Un fragmento que sale 2.º por palabras y 2.º por significado suma 1/62 + 1/62 ≈ 0,032.
# - Uno que sale 1.º por palabras pero muy abajo por significado (puesto 40) suma 1/61 + 1/100 ≈ 0,026.
#
# Gana el fragmento del primer ejemplo, aunque no encabece ninguna lista: sale bien en las dos. El 60 suaviza la
# diferencia entre los primeros puestos: sin él, el 1.º valdría el doble que el 2.º y el triple que el 3.º.

# %% cellView="form"
#@title Funciones de la búsqueda híbrida
def fusionar_rrf(listas_de_ids, constante=60):
    """Suma 1/(constante + puesto) de cada lista. Devuelve los ids ordenados de más a menos puntos."""
    puntos = {}
    for lista in listas_de_ids:
        for puesto, id_ in enumerate(lista, start=1):
            puntos[id_] = puntos.get(id_, 0) + 1 / (constante + puesto)
    return sorted(puntos, key=puntos.get, reverse=True)


def buscar_hibrido(pregunta, k):
    """La búsqueda que usaremos a partir de ahora: fusiona las dos listas enteras y se queda con los k primeros."""
    por_palabras = list(buscar_por_palabras(pregunta, fragmentos, bm25, len(fragmentos))["id"])
    por_significado = list(buscar_por_significado(pregunta, indice, len(fragmentos))["id"])
    return fusionar_rrf([por_palabras, por_significado])[:k]


def puesto_en(lista, id_):
    """Puesto del fragmento en la lista (1, 2, 3…), o None si no aparece."""
    if id_ in lista:
        return lista.index(id_) + 1
    return None


def tabla_de_puestos(pregunta, n=6):
    """Los n primeros de la fusión: su puesto en cada lista y la suma de puntos RRF."""
    por_palabras = list(buscar_por_palabras(pregunta, fragmentos, bm25, len(fragmentos))["id"])
    por_significado = list(buscar_por_significado(pregunta, indice, len(fragmentos))["id"])
    textos = {f["id"]: f["texto"] for f in fragmentos}
    filas = []
    for id_ in fusionar_rrf([por_palabras, por_significado])[:n]:
        puestos = [puesto_en(por_palabras, id_), puesto_en(por_significado, id_)]
        sumandos = [p for p in puestos if p is not None]
        calculo = " + ".join(f"1/{60 + p}" for p in sumandos)
        total = sum(1 / (60 + p) for p in sumandos)
        filas.append({
            "fragmento": id_,
            "por palabras": puestos[0] if puestos[0] is not None else "—",
            "por significado": puestos[1] if puestos[1] is not None else "—",
            "puntos RRF": f"{calculo} = {total:.3f}",
            "texto": textos[id_],
        })
    return pd.DataFrame(filas)

# %% [markdown]
# Elige una pregunta (o escribe la tuya) y mira en qué puesto sale cada fragmento con cada buscador.
# Busca los que salen arriba en una lista y muy abajo en la otra: ahí uno de los dos buscadores ve algo
# que el otro no. Un "—" por palabras significa que el fragmento no comparte ninguna palabra con la pregunta.

# %%
PREGUNTA_RRF = "¿Cuánto cuenta el trabajo?"  #@param ["¿Es obligatoria la PEC y cuánto cuenta en la nota final?", "PEC", "¿Cuánto cuenta el trabajo?", "¿El examen es tipo test?", "¿Qué es un error de tipo I?"] {allow-input: true}

print("Pregunta:", PREGUNTA_RRF)
mostrar(tabla_de_puestos(PREGUNTA_RRF))

# %% [markdown]
# ## 8. Filtrar por la ficha: la guía del curso pasado
#
# *En la teoría, apartado 3 (decisión 4): "La guía del curso pasado", con su recuadro "Filtramos por curso
# académico".*
#
# Creamos un índice nuevo, el **índice A**: lo mismo que hasta ahora más la guía de 2025/26. La guía del
# curso pasado tiene la misma plantilla y casi el mismo texto, pero la PEC contaba un 20 % y las tutorías
# eran otro día. Buscamos sin filtro y con filtro por curso.
#
# Aquí el curso lo eliges tú; en un asistente real, el filtro lo pondría el sistema (el curso actual). El
# filtro solo lo aplicamos a la búsqueda por significado. La sección 9 vuelve a la búsqueda híbrida de la
# sección 7, sin la guía del curso pasado.

# %%
fragmentos_curso_pasado = trocear_guia_por_bloques(guia_curso_pasado)
vectores_curso_pasado = vectorizar_fragmentos(fragmentos_curso_pasado)  # solo los nuevos
fragmentos_con_curso_pasado = fragmentos + fragmentos_curso_pasado
vectores_con_curso_pasado = np.vstack([vectores, vectores_curso_pasado])
coleccion_a = crear_coleccion("indice_a", fragmentos_con_curso_pasado, vectores_con_curso_pasado)

PREGUNTA_CURSOS = "¿Es obligatoria la PEC y cuánto cuenta en la nota final?"  #@param {type:"string"}
K_CURSOS = 4  #@param {type:"slider", min:1, max:10, step:1}
CURSO = "2026/27"  #@param ["2026/27", "2025/26"]

print("Sin filtro:")
mostrar(buscar_en_coleccion(coleccion_a, PREGUNTA_CURSOS, K_CURSOS))
print("Solo el curso", CURSO + ":")
mostrar(buscar_en_coleccion(coleccion_a, PREGUNTA_CURSOS, K_CURSOS, filtro={"curso": CURSO}))

# %% [markdown]
# ### Complemento: dos asignaturas en el mismo índice
#
# El índice B es el A más la guía de *Modelos lineales*, donde la PEC es voluntaria y suma hasta 1 punto:
# justo lo que contestaba el chatbot general al principio de la teoría.

# %%
guia_otra_asignatura = leer_guia("guia_ml_2026-27.json")
fragmentos_otra_asignatura = trocear_guia_por_bloques(guia_otra_asignatura)
vectores_otra_asignatura = vectorizar_fragmentos(fragmentos_otra_asignatura)
fragmentos_b = fragmentos_con_curso_pasado + fragmentos_otra_asignatura
vectores_b = np.vstack([vectores_con_curso_pasado, vectores_otra_asignatura])
coleccion_b = crear_coleccion("indice_b", fragmentos_b, vectores_b)

PREGUNTA_B = "¿Es obligatoria la PEC?"  #@param {type:"string"}
K_B = 4  #@param {type:"slider", min:1, max:10, step:1}

print("Índice B, sin filtro:")
mostrar(buscar_en_coleccion(coleccion_b, PREGUNTA_B, K_B))
print("Índice B, solo Inferencia estadística, curso 2026/27:")
filtro = {"$and": [{"asignatura": "Inferencia estadística"}, {"curso": "2026/27"}]}
mostrar(buscar_en_coleccion(coleccion_b, PREGUNTA_B, K_B, filtro=filtro))

# %% [markdown]
# ## 9. Generar la respuesta
#
# *En la teoría, apartado 2: "Lo que recibe el modelo y lo que responde"; apartado 3 (decisión 6): "Elegir el modelo que
# redacta" y "El prompt de sistema también es diseño"; apartado 5: "Lo que no está en los materiales".*
#
# Ya sabemos encontrar los fragmentos. Falta el último paso: dárselos al modelo junto con la pregunta.
# El modelo recibe dos mensajes:
# - El **mensaje de sistema** (*system*): las instrucciones del asistente, siempre las mismas.
# - El **mensaje del usuario** (*user*): los fragmentos recuperados y, después, la pregunta.
#
# (Con Gemini en Colab no se pueden separar los dos mensajes: el de sistema va delante, en el mismo texto.)
#
# Cada fragmento va numerado, para que el modelo pueda indicar de dónde sale cada dato ([1], [2]…) y nosotros
# podamos comprobarlo. Delante lleva su procedencia, la misma línea de contexto de la sección 3: así el modelo
# sabe si un dato sale de la guía, de la tutoría o de los apuntes, y de qué curso.

# %%
def recuperar(pregunta, k):
    """Los k mejores fragmentos con la búsqueda híbrida de la sección 7 (índice del curso 2026/27)."""
    fragmentos_por_id = {f["id"]: f for f in fragmentos}
    return [fragmentos_por_id[id_] for id_ in buscar_hibrido(pregunta, k)]


def mensaje_con_fragmentos(pregunta, recuperados):
    """El mensaje del usuario: los fragmentos numerados, con su procedencia, y al final la pregunta."""
    lineas = ["Fragmentos:"]
    for numero, fragmento in enumerate(recuperados, start=1):
        lineas.append(f"[{numero}] ({fragmento['contexto']}) {fragmento['texto']}")
    lineas.append("")
    lineas.append("Pregunta: " + pregunta)
    return "\n".join(lineas)


def responder_con_rag(pregunta, prompt_de_sistema, k):
    """Recupera los fragmentos, monta los dos mensajes y pregunta al modelo."""
    recuperados = recuperar(pregunta, k)
    mensajes = [
        {"role": "system", "content": prompt_de_sistema},
        {"role": "user", "content": mensaje_con_fragmentos(pregunta, recuperados)},
    ]
    return preguntar_al_modelo(mensajes), recuperados


PROMPT_BASICO = "Responde a la pregunta usando los fragmentos."

PROMPT_ASISTENTE = """Eres el asistente de la asignatura Inferencia estadística (Grado en Matemáticas, curso 2026/27).
Ayudas a los estudiantes con sus dudas sobre la organización de la asignatura y sobre su contenido.
Normas:
1. Responde en castellano, de forma breve y clara.
2. Usa solo la información de los fragmentos. No añadas nada que no esté en ellos.
3. Después de cada dato, indica entre corchetes el número del fragmento del que sale, por ejemplo [2].
4. Si los fragmentos no contienen la respuesta, dilo ("No consta en los materiales") y recomienda preguntar al equipo docente en el foro de la asignatura.
5. Si un término de la pregunta tiene más de un significado en los fragmentos, aclara a cuál se refiere cada dato."""

K_RAG = 4  #@param {type:"slider", min:1, max:8, step:1}
# (todas las celdas de esta sección dan al modelo K_RAG fragmentos)
PREGUNTA_RAG = "¿Es obligatoria la PEC y cuánto cuenta en la nota final?"  #@param {type:"string"}

# Lo que recibe el modelo, completo
recuperados = recuperar(PREGUNTA_RAG, K_RAG)
print("=== MENSAJE DE SISTEMA ===")
print(PROMPT_ASISTENTE)
print()
print("=== MENSAJE DEL USUARIO ===")
print(mensaje_con_fragmentos(PREGUNTA_RAG, recuperados))

# %% [markdown]
# ### Sin RAG y con RAG
#
# La misma pregunta de la sección 1, ahora con los fragmentos y el prompt del asistente.

# %%
PREGUNTA_SIN_Y_CON_RAG = "¿Es obligatoria la PEC y cuánto cuenta en la nota final?"  #@param {type:"string"}

print("=== SIN RAG ===")
print(preguntar_al_modelo([{"role": "user", "content": PREGUNTA_SIN_Y_CON_RAG}]))
print()
print("=== CON RAG ===")
respuesta, recuperados = responder_con_rag(PREGUNTA_SIN_Y_CON_RAG, PROMPT_ASISTENTE, K_RAG)
print(respuesta)
print()
print("Fragmentos que recibe el modelo:", [f["id"] for f in recuperados])

# %% [markdown]
# ### El prompt de sistema también es diseño
#
# Con los mismos fragmentos, comparamos un prompt mínimo ("Responde a la pregunta usando los fragmentos")
# con el del asistente, que has visto completo arriba.
#
# El prompt tiene que servir para todas las preguntas: es fácil retocarlo hasta que una salga perfecta y
# empeorar otras sin darse cuenta. Por eso cada cambio se prueba con varias preguntas, no con una.
#
# Con Gemini, la respuesta puede cambiar cada vez que ejecutas la celda. Si una diferencia entre los dos
# prompts te sorprende, vuelve a ejecutar: parte puede ser azar.

# %%
def comparar_prompts(preguntas, prompts, k):
    """Responde cada pregunta con cada prompt y lo muestra todo seguido, con los fragmentos que recibe el modelo."""
    for pregunta in preguntas:
        print("#" * 100)
        print("PREGUNTA:", pregunta)
        for nombre, prompt in prompts.items():
            respuesta, recuperados = responder_con_rag(pregunta, prompt, k)
            print(f"--- {nombre}:")
            print(respuesta)
        # Los fragmentos son los mismos con los dos prompts: los enseñamos una vez
        print("Fragmentos que recibe el modelo:", [f["id"] for f in recuperados])
        print()


PROMPTS = {"básico": PROMPT_BASICO, "asistente": PROMPT_ASISTENTE}
PREGUNTAS_A_COMPARAR = [
    "¿Es obligatoria la PEC y cuánto cuenta en la nota final?",
    "¿Me juego mucho si no entrego lo del Excel?",
    "¿Cuándo son las tutorías?",
]
comparar_prompts(PREGUNTAS_A_COMPARAR, PROMPTS, K_RAG)

# %% [markdown]
# Compara: ¿cuál cita de dónde saca cada dato? ¿Alguno se contradice o rellena lo que no sabe?
#
# "PEC" tiene dos sentidos en estos materiales. La PEC de la guía es el trabajo práctico, obligatorio, que
# cuenta un 30 %. Pero en el curso virtual también se llaman "PEC de autoevaluación" los cuestionarios de
# cada tema, que son voluntarios y no cuentan. ¿Aclara alguno la diferencia? El del asistente lo pide en la
# norma 5.
#
# Cuando el asistente dice "No consta en los materiales" puede ser por dos motivos: que la respuesta no
# esté en los documentos o que la búsqueda no haya encontrado el fragmento que la contiene. Para saberlo,
# mira la lista de fragmentos que sale debajo de cada pregunta: el modelo solo puede usar lo que le llega.

# %% [markdown]
# ### Lo que no está en los materiales
#
# La guía no dice nada de aplazar la entrega por enfermedad. Un buen asistente tiene que reconocerlo en
# lugar de inventarse una norma.

# %%
comparar_prompts(["Si estoy enfermo, ¿puedo entregar la PEC después del 15 de mayo?"], PROMPTS, K_RAG)

# %% [markdown]
# ### Tu turno
#
# Escribe una pregunta y elige el prompt. También puedes escribir tu propio prompt de sistema: por
# ejemplo, uno que responda como un tutor que da pistas en lugar de la solución.

# %%
MI_PREGUNTA_RAG = "¿Puedo hacer la PEC en Excel?"  #@param {type:"string"}
PROMPT_ELEGIDO = "asistente"  #@param ["básico", "asistente", "el mío"]
MI_PROMPT = "Eres un tutor paciente. Responde en castellano con pistas, sin dar la solución completa."  #@param {type:"string"}

prompts_para_elegir = {"básico": PROMPT_BASICO, "asistente": PROMPT_ASISTENTE, "el mío": MI_PROMPT}
respuesta, recuperados = responder_con_rag(MI_PREGUNTA_RAG, prompts_para_elegir[PROMPT_ELEGIDO], K_RAG)
print(respuesta)
print()
print("Fragmentos que recibe el modelo:", [f["id"] for f in recuperados])

# %% [markdown]
# ## 10. Evaluar la recuperación
#
# *En la teoría, apartado 5: "Evaluar en dos niveles" y "Preguntas de referencia". Para las preguntas que
# ningún buscador encuentra, apartado 3: "Recuperador y reranker" (decisión 3) y "Transformar la consulta
# antes de buscar" (decisión 5).*
#
# Tenemos una batería de preguntas de referencia. De cada una sabemos en qué pasajes de los documentos está
# la respuesta: un bloque de la guía, un minuto de la tutoría, un apartado de los apuntes. Como se anotan los
# pasajes y no los fragmentos, la misma batería sirve aunque cambiemos la forma de trocear. Para cada
# buscador medimos:
# - **Exhaustividad (recall@k)**: qué parte de esos pasajes aparece en los *k* primeros fragmentos.
# - **Posición (MRR@k)**: 1 si el primer fragmento útil sale el primero, 1/2 si sale el segundo, 1/3 si sale el
#   tercero…, y 0 si no sale ninguno entre los *k* primeros. Después, la media de todas las preguntas.
#
# Separamos las preguntas en dos grupos:
# - **Con las palabras de los documentos**: las palabras importantes de la pregunta aparecen tal cual en el
#   pasaje que la responde ("¿Qué es la información de Fisher?").
# - **Con otras palabras**: la pregunta dice lo mismo de otra manera, como lo diría un alumno ("¿Qué es la
#   campana de Gauss?", cuando los apuntes hablan de la distribución normal).
#
# Aquí *k* empieza en 3, uno menos que en el resto del notebook. Prueba con otros valores: con *k* más grande,
# a todos los buscadores les resulta más fácil acertar.

# %%
with open(os.path.join(CARPETA_DATOS, "preguntas_referencia.json"), encoding="utf-8") as f:
    try:
        PREGUNTAS_REFERENCIA = json.load(f)["preguntas"]
    except json.JSONDecodeError as error:
        raise RuntimeError(f"No se puede leer preguntas_referencia.json: revisa las comas, comillas y llaves "
                           f"cerca de la línea {error.lineno}.") from None


def es_util(id_fragmento, fuentes, fragmentos_por_id):
    """Un fragmento es útil si contiene alguna de las fuentes de la respuesta."""
    for unidad in fragmentos_por_id[id_fragmento]["unidades"]:
        if unidad in fuentes:
            return True
    return False


def preguntas_evaluables(fragmentos_usados):
    """Las preguntas cuya respuesta está entera en estos fragmentos. Las demás no se pueden acertar:
    por ejemplo, las del curso pasado, porque este índice solo tiene los materiales de 2026/27."""
    unidades = set()
    for f in fragmentos_usados:
        unidades.update(f["unidades"])
    return [p for p in PREGUNTAS_REFERENCIA if p.get("fuentes") and set(p["fuentes"]) <= unidades]


def evaluar(buscador, k, preguntas, fragmentos_usados):
    """Calcula recall@k y MRR@k de un buscador sobre una lista de preguntas."""
    fragmentos_por_id = {f["id"]: f for f in fragmentos_usados}
    recalls, rangos_reciprocos = [], []
    for p in preguntas:
        ids = buscador(p["pregunta"], k)
        encontradas = set()
        for id_ in ids:
            for unidad in fragmentos_por_id[id_]["unidades"]:
                if unidad in p["fuentes"]:
                    encontradas.add(unidad)
        recalls.append(len(encontradas) / len(p["fuentes"]))
        rr = 0
        for puesto, id_ in enumerate(ids, start=1):
            if es_util(id_, p["fuentes"], fragmentos_por_id):
                rr = 1 / puesto
                break
        rangos_reciprocos.append(rr)
    return round(float(np.mean(recalls)), 2), round(float(np.mean(rangos_reciprocos)), 2)


def ids_por_palabras(pregunta, k):
    return list(buscar_por_palabras(pregunta, fragmentos, bm25, k)["id"])


def ids_por_significado(pregunta, k):
    return list(buscar_por_significado(pregunta, indice, k)["id"])


K_EVALUACION = 3  #@param {type:"slider", min:1, max:10, step:1}
buscadores = {
    "por palabras (BM25)": ids_por_palabras,
    f"por significado ({MODELO_EMBEDDINGS.split('/')[-1]})": ids_por_significado,  # el modelo de la sección 4
    "híbrido (RRF)": buscar_hibrido,
}
evaluables = preguntas_evaluables(fragmentos)  # las que tienen respuesta en los materiales de este curso
grupos = {
    "con las palabras de los documentos": [p for p in evaluables if p.get("vocabulario") == "el de los documentos"],
    "con otras palabras": [p for p in evaluables if p.get("vocabulario") == "otras palabras"],
    "todas": evaluables,
}

filas = []
for nombre_grupo, preguntas in grupos.items():
    for nombre, buscador in buscadores.items():
        recall, mrr = evaluar(buscador, K_EVALUACION, preguntas, fragmentos)
        filas.append({"preguntas": f"{nombre_grupo} ({len(preguntas)})", "buscador": nombre,
                      f"recall@{K_EVALUACION}": recall, f"MRR@{K_EVALUACION}": mrr})
resultados = pd.DataFrame(filas)
mostrar(resultados)

# Lo mismo en barras: para cada grupo de preguntas, una barra por buscador
figura, ejes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
for eje, medida in zip(ejes, [f"recall@{K_EVALUACION}", f"MRR@{K_EVALUACION}"]):
    tabla = resultados.pivot(index="preguntas", columns="buscador", values=medida)
    tabla = tabla.loc[resultados["preguntas"].unique(), list(buscadores)]  # mismo orden que la tabla
    tabla.index = [textwrap.fill(nombre, 20) for nombre in tabla.index]  # los nombres largos, en varias líneas
    tabla.plot.bar(ax=eje, rot=0, ylim=(0, 1), title=medida, legend=False)
    eje.set_xlabel("")
ejes[1].legend(loc="upper left", bbox_to_anchor=(1, 1))
plt.show()

# %% [markdown]
# ### Pregunta a pregunta
#
# La media esconde dónde falla cada buscador. La tabla dice, para cada pregunta, en qué puesto sale el primer
# fragmento útil (de los 20 primeros) con cada buscador. Un "—" es que no sale ninguno.

# %%
def puesto_del_primer_util(ids, fuentes):
    fragmentos_por_id = {f["id"]: f for f in fragmentos}
    for puesto, id_ in enumerate(ids, start=1):
        if es_util(id_, fuentes, fragmentos_por_id):
            return puesto
    return "—"


filas = []
for p in evaluables:
    fila = {"pregunta": p["pregunta"], "vocabulario": p.get("vocabulario", "—")}
    for nombre, buscador in buscadores.items():
        fila[nombre] = puesto_del_primer_util(buscador(p["pregunta"], 20), p["fuentes"])
    filas.append(fila)
mostrar(pd.DataFrame(filas))

# %% [markdown]
# ### Qué dicen los resultados
#
# Con las palabras de los documentos, BM25 acierta a la primera en todas y la búsqueda por significado queda
# por detrás. Con otras palabras pasa lo contrario: BM25 casi nunca encuentra el pasaje, porque no comparte
# palabras con la pregunta ("tutorías" no es "tutoría", y "campana de Gauss" no es "distribución normal"). La
# búsqueda por significado encuentra la mayoría. Nuestro BM25 es el más simple: compara las palabras tal
# cual. Si se redujera cada palabra a su raíz (*stemming*), "tutorías" y "tutoría" sí coincidirían y
# mejoraría algo; "campana de Gauss" seguiría sin encontrar "distribución normal".
#
# El híbrido es casi tan bueno como BM25 en el primer grupo, pero en el segundo se queda lejos de la búsqueda
# por significado. RRF premia a los fragmentos que salen en las dos listas: si BM25 devuelve fragmentos que
# solo coinciden en alguna palabra suelta, esos fragmentos adelantan al bueno, que solo sale en la lista por
# significado. Combinar dos buscadores no garantiza quedarse con lo mejor de cada uno.
#
# Y hay preguntas sencillas que no resuelve ninguno. "¿Cómo pido que me revisen la nota del examen?" tiene
# respuesta en la guía (las revisiones de calificación se piden por correo desde el curso virtual), pero
# ningún buscador la encuentra entre los 20 primeros. Harían falta más piezas, como reescribir la pregunta
# antes de buscar o reordenar los resultados con otro modelo (un *reranker*).
#
# ¿Qué buscador elegirías? Depende de tus documentos y, sobre todo, de cómo pregunten tus usuarios. Si los
# alumnos usan el vocabulario de la guía, BM25 basta y es el más sencillo. Si preguntan a su manera, hace
# falta buscar por significado, y quizá algo más. Por eso conviene probar con preguntas reales de alumnos, no
# solo con las que escribe quien conoce los documentos.
#
# Son pocas preguntas: una diferencia pequeña no es concluyente. Lo útil es repetir la misma batería cada vez
# que se cambia algo (el troceado, el modelo de embeddings, el buscador) y comprobar si mejora o empeora.

# %% [markdown]
# ## Para seguir probando
#
# Ideas para cuando tengas tiempo. Recuerda guardar antes una copia en Drive (*Archivo → Guardar una copia en
# Drive*).
#
# - **Trocear de otra forma.** En la primera celda de "Los vectores de todos los fragmentos" (sección 4),
#   cambia `MINUTOS_POR_TRAMO`, `MAXIMO_DE_PALABRAS_APUNTES` o `CONTEXTUALIZAR`. Después ejecuta desde ahí hasta
#   el final (*Entorno de ejecución → Ejecutar después*, `Ctrl + F10`) y mira si cambia la evaluación de la
#   sección 10. Los vectores de los fragmentos nuevos se calculan en el momento: sin GPU, tarda unos minutos.
# - **Pasar más o menos fragmentos al modelo.** Cambia `K_RAG` en la sección 9. Con 1 o 2, ¿se pierde algún
#   dato? Con 8, ¿se confunde el modelo?
# - **Escribir otro prompt.** En "Tu turno" (sección 9): un tutor que da pistas, respuestas pensadas para
#   alumnos de primer curso… Pruébalo con varias preguntas, no solo con una.
# - **Probar otro modelo de embeddings.** En la sección 4, cambia `MODELO_EMBEDDINGS` por otro modelo
#   multilingüe de Hugging Face, por ejemplo `"sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"`,
#   mucho más pequeño. Ejecuta desde ahí hasta el final y compara la evaluación de la sección 10.
# - **Añadir tus propias preguntas de referencia.** Están en `datos/preguntas_referencia.json` (en Colab, en
#   el panel de archivos de la izquierda: doble clic para editarlo). Cada pregunta lleva su respuesta y sus
#   fuentes, los pasajes que la responden: un bloque de la guía, el minuto de una intervención de la tutoría
#   o un apartado de los apuntes. Sus nombres se parecen a los de la columna "id" de la tabla "Todos los
#   fragmentos" (sección 3), sin el "-1", "-2" final de los apartados partidos:
#
#   ```
#   {"id": "P13", "indice": "A", "tipo": "organización", "vocabulario": "otras palabras",
#    "pregunta": "¿Cuándo son las tutorías?",
#    "respuesta": "Cada quince días, los jueves de 18:00 a 19:00, por videoconferencia.",
#    "fuentes": ["guia-ie-2026-27#tutorizacion"]}
#   ```
#
#   Guarda el fichero y vuelve a ejecutar la sección 10.
# - **Usar tus propios documentos.** Este notebook está hecho a la medida de sus materiales: la guía en JSON,
#   la tutoría con marcas de tiempo y los apuntes en LaTeX. Para probar con un PDF tuyo, lo más rápido es el
#   segundo notebook, *Pregúntale a tu PDF*. Para adaptar este, habría que cambiar las funciones de lectura
#   (sección 2) y de troceado (sección 3); los vectores, la búsqueda, la respuesta y la evaluación sirven igual.
