# -*- coding: utf-8 -*-
# ---
# Segundo notebook del taller: un RAG sobre un PDF real, "al grano", con LangChain.
#
# Mismo formato que taller_rag.py (jupytext "percent"). Se ejecuta entero con:
#   python preguntale_a_tu_pdf.py      (desde la carpeta practica/; fuera de Colab necesita Ollama en marcha)
#
# Estado: PROTOTIPO para decidir si entra en la última media hora del taller.
# Solo usa paquetes de LangChain mantenidos (langchain-community está cerrado desde mayo de 2026):
# el PDF se lee con pypdf y la búsqueda es solo por significado.
# ---

# %% [markdown]
# # Pregúntale a tu PDF
#
# En el primer notebook construimos un RAG pieza a pieza. Aquí hacemos lo mismo con un PDF real y en pocas
# celdas, usando **LangChain**, una librería que ya trae hechas casi todas las piezas.
#
# Por defecto usamos la guía de estudio real de *Inferencia estadística* del Grado en Matemáticas de la UNED
# (curso 2026/27). Ojo: no es la guía del primer notebook. Aquella era ficticia y estaba simplificada para el
# ejercicio; esta es la oficial, y algunos datos son distintos. También puedes subir tu propio PDF.
#
# Cada paso corresponde a una sección del primer notebook:
#
# | En el primer notebook | Aquí |
# |---|---|
# | Leer los materiales (sección 2) | `pypdf` lee el PDF; cada página es un `Document` |
# | Trocear (sección 3) | `RecursiveCharacterTextSplitter` |
# | Texto para buscar con su línea de contexto (sección 3) | No se usa |
# | Embeddings con bge-m3 (sección 4) | `HuggingFaceEmbeddings`, con el mismo modelo |
# | El índice (sección 5) y ChromaDB (sección 6) | `Chroma` |
# | Buscar los *k* más parecidos (sección 5) | `buscador.invoke(pregunta)` |
# | Búsqueda híbrida (sección 7) | No se usa: solo por significado |
# | El mensaje con los fragmentos y el modelo (sección 9) | Igual, pero la procedencia es solo la página y el prompt es más corto |
#
# ### Antes de empezar
# - Hace falta una cuenta de Google. Si la de tu universidad no deja usar Colab, usa una personal.
# - Todo se ejecuta en un ordenador de Google, no en el tuyo: en tu portátil no se instala ni se descarga nada.
# - Si Colab avisa de que el notebook no lo ha creado Google, pulsa *Ejecutar de todos modos*.
# - Para conservar tus cambios: *Archivo → Guardar una copia en Drive*. Si no, se pierden al cerrar.
# - Colab apaga su ordenador tras un rato sin uso. Al volver otro día, hay que ejecutar otra vez desde el
#   principio.
#
# ### Cómo se usa
# - Cada celda se ejecuta con el botón ▶ de su izquierda o con `Mayús + Intro`, en orden, de arriba abajo.
# - Si te has quedado atrás, pulsa en la celda a la que quieres llegar y usa *Entorno de ejecución → Ejecutar
#   anteriores* (`Ctrl + F8`).
# - Los deslizadores, casillas y cajas de texto cambian un valor sin tocar el código: cámbialo y vuelve a
#   ejecutar la celda.

# %% [markdown]
# ## 0. Preparación
#
# Instala las librerías y prepara el modelo de lenguaje. Tarda un par de minutos.

# %% cellView="form"
#@title Preparación (no hace falta leer el código)
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

import torch

EN_COLAB = "google.colab" in sys.modules
HAY_GPU = torch.cuda.is_available()

# Como en el primer notebook: Qwen3 con Ollama si hay GPU (o en nuestro ordenador); si no, Gemini en Colab.
USAR_OLLAMA = HAY_GPU or not EN_COLAB
if USAR_OLLAMA:
    MODELO = "qwen3:4b-instruct-2507-q4_K_M"
else:
    MODELO = "google/gemini-3.5-flash-lite"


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
    print("1/3 Instalando librerías…")
    ejecutar("pip install -q langchain-core==1.8.5 langchain-text-splitters==1.2.0 langchain-huggingface==1.3.0 "
             "langchain-chroma==1.2.0 chromadb==1.5.9 pypdf==7.2.0 ollama==0.6.4 gradio==6.33.0 sentence-transformers==6.3.0")
    if USAR_OLLAMA:
        print("2/3 Instalando y arrancando Ollama…")
        if shutil.which("ollama") is None:
            ejecutar("apt-get update -qq && apt-get install -y -qq zstd")
            ejecutar("curl -fsSL https://ollama.com/download/ollama-linux-amd64.tar.zst | zstd -d | tar -x -C /usr")
        if not ollama_responde():
            subprocess.Popen(["ollama", "serve"], stdout=open("/content/ollama.log", "w"), stderr=subprocess.STDOUT)
            for _ in range(60):  # espera hasta 30 s a que el servidor responda
                if ollama_responde():
                    break
                time.sleep(0.5)
        print("3/3 Descargando el modelo de lenguaje (unos 2,5 GB)…")
        ejecutar("ollama pull " + MODELO)
    else:
        print("2/3 y 3/3: este Colab no tiene GPU. El modelo de lenguaje será", MODELO, "en los servidores de Google.")
elif not ollama_responde():
    print("AVISO: Ollama no está en marcha. Ábrelo y comprueba que tienes el modelo:  ollama pull " + MODELO)

if USAR_OLLAMA:
    import ollama
else:
    from google.colab import ai


def preguntar_al_modelo(mensajes):
    """Envía los mensajes al modelo y devuelve el texto de su respuesta (como en el primer notebook)."""
    if USAR_OLLAMA:
        opciones = {"temperature": 0, "num_ctx": 8192, "num_predict": 400}
        respuesta = ollama.chat(model=MODELO, messages=mensajes, options=opciones)
        return respuesta.message.content
    texto = "\n\n".join(mensaje["content"] for mensaje in mensajes)
    return ai.generate_text(texto, model_name=MODELO)


print("GPU:", torch.cuda.get_device_name(0) if HAY_GPU else "no")
print("Modelo de lenguaje:", MODELO)

# %% [markdown]
# ## 1. El documento
#
# Deja la dirección de la guía o, si prefieres usar un PDF tuyo, marca la casilla y súbelo cuando se abra la
# ventana. El deslizador limita las páginas que se leen, para que un PDF largo no tarde demasiado. Con un PDF
# tuyo, cambia también `DOCUMENTO` en la sección 4: es lo que le dice al asistente de qué trata el documento.
#
# Si tu documento está en Word, guárdalo antes como PDF (*Archivo → Guardar como → PDF*). Si es un PDF
# escaneado (fotos de las páginas), no tiene texto que leer. Un arreglo sencillo: súbelo a Google Drive, ábrelo
# con *Abrir con → Documentos de Google*, que reconoce el texto de las imágenes, y descárgalo otra vez como
# PDF. Con impresos antiguos o manuscritos, revisa el resultado: puede tener muchos errores.
#
# Si usas un PDF propio, recuerda que en Colab va a un ordenador de Google y que, sin GPU, sus fragmentos se
# envían además a Gemini, con las condiciones de uso de Google. No subas nada confidencial ni con datos
# personales de estudiantes.

# %%
URL_DEL_PDF = "https://www.dykinson.com/wp-content/uploads/2026/07/61023104_2027.pdf"  #@param {type:"string"}
SUBIR_MI_PDF = False  #@param {type:"boolean"}
MAXIMO_DE_PAGINAS = 40  #@param {type:"slider", min:5, max:200, step:5}

if SUBIR_MI_PDF:
    from google.colab import files
    subido = files.upload()  # abre una ventana para elegir el fichero
    if not subido:
        raise RuntimeError("No has elegido ningún fichero. Vuelve a ejecutar la celda y elige el PDF.")
    FICHERO_PDF = list(subido)[0]
else:
    FICHERO_PDF = "documento.pdf"
    # Algunos servidores rechazan las descargas que no dicen ser un navegador
    peticion = urllib.request.Request(URL_DEL_PDF, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(peticion) as respuesta, open(FICHERO_PDF, "wb") as fichero:
            fichero.write(respuesta.read())
    except OSError:
        raise RuntimeError("No he podido descargar el PDF. Descárgalo en tu ordenador, marca la casilla "
                           "SUBIR_MI_PDF y vuelve a ejecutar la celda.") from None

print("Documento:", FICHERO_PDF, "·", round(os.path.getsize(FICHERO_PDF) / 1024), "KB")

# %% [markdown]
# ## 2. Leer el PDF
#
# Sacamos el texto de cada página. En LangChain, cada texto con su ficha es un `Document`: el texto
# va en `page_content` y la ficha en `metadata`. Aquí la ficha dice de qué fichero y de qué página sale,
# para poder citarlo después. Es la página del fichero PDF, contando desde la primera: puede no coincidir con
# el número impreso en el documento.
#
# En la guía, la página 11 es la de la evaluación: una tabla de campos. Busca el campo "¿Hay PEC?": ¿qué
# valor tiene al lado? (Si usas tu propio PDF, cambia el número de página.)

# %%
from langchain_core.documents import Document
from pypdf import PdfReader

lector = PdfReader(FICHERO_PDF)
paginas = []
for numero, pagina in enumerate(lector.pages[:MAXIMO_DE_PAGINAS], start=1):
    texto = pagina.extract_text() or ""  # una página escaneada (una imagen) no tiene texto
    paginas.append(Document(page_content=texto, metadata={"fichero": FICHERO_PDF, "pagina": numero}))

total_de_palabras = sum(len(p.page_content.split()) for p in paginas)
print(len(lector.pages), "páginas en el PDF;", len(paginas), "leídas")
print(total_de_palabras, "palabras en total")
if total_de_palabras == 0:
    raise RuntimeError("Este PDF no tiene texto: parece escaneado (fotos de las páginas). "
                       "Haría falta reconocer el texto de las imágenes (OCR): mira la sección 1.")

# %%
PAGINA_A_VER = 11  #@param {type:"integer"}
PAGINA_A_VER = max(1, min(PAGINA_A_VER, len(paginas)))  # que no se salga del PDF
print(paginas[PAGINA_A_VER - 1].page_content)

# %% [markdown]
# Arriba y abajo de cada página se repiten la misma cabecera y el mismo pie. Al trocear, se colarían en
# muchos fragmentos, así que quitamos las líneas que salen en más de la mitad de las páginas.

# %%
QUITAR_LINEAS_REPETIDAS = True  #@param {type:"boolean"}


def lineas_repetidas(paginas):
    """Las líneas que aparecen en más de la mitad de las páginas (cabeceras y pies)."""
    cuantas_paginas = {}
    for pagina in paginas:
        for linea in set(pagina.page_content.splitlines()):
            cuantas_paginas[linea] = cuantas_paginas.get(linea, 0) + 1
    return [linea for linea, veces in cuantas_paginas.items() if veces > len(paginas) / 2 and linea.strip()]


# Partimos siempre del texto tal como se leyó: así, si desmarcas la casilla y repites la celda, vuelve entero
paginas_limpias = [Document(page_content=p.page_content, metadata=p.metadata) for p in paginas]

if QUITAR_LINEAS_REPETIDAS and len(paginas) < 4:
    print("El PDF tiene muy pocas páginas para saber qué es cabecera o pie: no quitamos nada.")
elif QUITAR_LINEAS_REPETIDAS:
    repetidas = lineas_repetidas(paginas)
    print("Quitamos estas líneas:", repetidas)
    for pagina in paginas_limpias:
        lineas = [l for l in pagina.page_content.splitlines() if l not in repetidas]
        pagina.page_content = "\n".join(lineas)

# %% [markdown]
# ## 3. Trocear e indexar
#
# `RecursiveCharacterTextSplitter` corta el texto en fragmentos de un tamaño máximo, en caracteres y no en
# palabras: 800 caracteres son unas 130 palabras. Intenta cortar primero por párrafos, después por líneas y,
# si no hay más remedio, por palabras. Cada página se trocea por separado y cada fragmento conserva la ficha
# de su página. Por eso, una tabla que pasa de una página a la siguiente queda partida.
#
# Después, cada fragmento se convierte en vector con bge-m3 y se guarda en Chroma. Antes hay que descargar
# bge-m3 (unos 2 GB, dos o tres minutos): cada notebook de Colab tiene su propia máquina, así que se descarga
# otra vez aunque ya lo hicieras en el primero. Con un PDF largo y sin GPU, esta celda es la que más tarda.

# %%
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CARACTERES_POR_FRAGMENTO = 800  #@param {type:"slider", min:200, max:2000, step:100}
SOLAPE = 100  #@param {type:"slider", min:0, max:400, step:50}

if SOLAPE >= CARACTERES_POR_FRAGMENTO:
    SOLAPE = CARACTERES_POR_FRAGMENTO // 2
    print(f"AVISO: el solape tiene que ser menor que el tamaño del fragmento. Uso un solape de {SOLAPE} caracteres.")

troceador = RecursiveCharacterTextSplitter(chunk_size=CARACTERES_POR_FRAGMENTO, chunk_overlap=SOLAPE)
fragmentos = troceador.split_documents(paginas_limpias)
print(len(fragmentos), "fragmentos")

inicio = time.time()
modelo_de_embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3",
                                             encode_kwargs={"normalize_embeddings": True})
indice = Chroma(collection_name="pdf", embedding_function=modelo_de_embeddings,
                collection_metadata={"hnsw:space": "cosine"})
indice.reset_collection()  # si la celda se ejecuta otra vez, empieza de cero en lugar de sumar fragmentos
indice.add_documents(fragmentos)
print(f"Índice listo en {time.time() - inicio:.0f} s")

# %% [markdown]
# ## 4. Preguntar
#
# El buscador devuelve los *k* fragmentos más parecidos a la pregunta. Con ellos montamos el mensaje para el
# modelo: cada fragmento numerado y con la página de la que sale.
#
# Escribe en `DOCUMENTO` de qué trata tu PDF: el asistente lo dice en su primera frase de instrucciones.
#
# Debajo de cada respuesta salen los fragmentos que recibió el modelo, marcados según si la respuesta los cita
# o no. Que cite [2] no garantiza que el fragmento 2 diga eso: compruébalo leyéndolo.

# %%
K = 4  #@param {type:"slider", min:1, max:10, step:1}
DOCUMENTO = "la guía de estudio de Inferencia estadística (Grado en Matemáticas, UNED, curso 2026/27)"  #@param {type:"string"}

PROMPT_DE_SISTEMA = f"""Eres un asistente que responde preguntas sobre {DOCUMENTO}.
Normas:
1. Responde en castellano, de forma breve y clara.
2. Usa solo la información de los fragmentos. No añadas nada que no esté en ellos.
3. Después de cada dato, indica entre corchetes el número del fragmento del que sale, por ejemplo [2].
4. Si los fragmentos no contienen la respuesta, dilo ("No consta en el documento")."""


def responder(pregunta):
    """Busca los fragmentos y pregunta al modelo. Devuelve la respuesta y los fragmentos usados."""
    # El buscador se crea en cada pregunta: así sigue funcionando aunque vuelvas a ejecutar la sección 3
    buscador = indice.as_retriever(search_kwargs={"k": K})
    recuperados = buscador.invoke(pregunta)
    lineas = ["Fragmentos:"]
    for numero, fragmento in enumerate(recuperados, start=1):
        lineas.append(f"[{numero}] (página {fragmento.metadata['pagina']}) {fragmento.page_content}")
    lineas.append("")
    lineas.append("Pregunta: " + pregunta)
    mensajes = [
        {"role": "system", "content": PROMPT_DE_SISTEMA},
        {"role": "user", "content": "\n".join(lineas)},
    ]
    return preguntar_al_modelo(mensajes), recuperados


def numeros_citados(respuesta):
    """Los números de fragmento que cita la respuesta: "[2]", "[1, 3]" o "[1][3]"."""
    citados = set()
    for grupo in re.findall(r"\[([\d,\s]+)\]", respuesta):
        for numero in re.findall(r"\d+", grupo):
            citados.add(int(numero))
    return citados


def lista_de_fuentes(recuperados, respuesta):
    """Una línea por fragmento recibido: si se cita o no, su página y el principio del texto."""
    citados = numeros_citados(respuesta)
    lineas = []
    for numero, fragmento in enumerate(recuperados, start=1):
        marca = "citado   " if numero in citados else "no citado"
        principio = fragmento.page_content[:90].replace("\n", " ")
        lineas.append(f"[{numero}] {marca} · página {fragmento.metadata['pagina']}: {principio}…")
    inexistentes = sorted(n for n in citados if n < 1 or n > len(recuperados))
    if inexistentes:
        lineas.append("OJO: la respuesta cita fragmentos que el modelo no recibió: " + str(inexistentes))
    return lineas


def mostrar_respuesta(pregunta):
    respuesta, recuperados = responder(pregunta)
    print("PREGUNTA:", pregunta)
    print(respuesta)
    print("Fragmentos que recibió el modelo:")
    for linea in lista_de_fuentes(recuperados, respuesta):
        print("  " + linea)
    print()


PREGUNTA = "¿Es obligatoria la PEC y cuánto cuenta en la nota final?"  #@param {type:"string"}
mostrar_respuesta(PREGUNTA)

# %% [markdown]
# En la guía real, la PEC es voluntaria salvo que elijas la
# evaluación continua, cuenta como máximo un 20 % y solo se suma si sacas al menos un 4 en el examen.
# ¿Recoge la respuesta todos esos matices?
#
# La celda siguiente hace cuatro preguntas más. Una tiene trampa: en la guía real hay una fecha de entrega
# con un año que no cuadra.

# %%
PREGUNTAS_DE_EJEMPLO = [
    "¿Cuándo hay que entregar la PEC?",
    "¿Qué material puedo llevar al examen?",
    "¿Cuántas preguntas tiene el examen y cuánto dura?",
    "¿Qué libro es el texto base?",
]
for pregunta in PREGUNTAS_DE_EJEMPLO:
    mostrar_respuesta(pregunta)

# %% [markdown]
# ## 5. Tu turno
#
# Escribe tu pregunta y ejecuta la celda.

# %%
MI_PREGUNTA = "¿Hay que sacar una nota mínima en el examen?"  #@param {type:"string"}
mostrar_respuesta(MI_PREGUNTA)

# %% [markdown]
# ## 6. ¿Qué ha fallado?
#
# Para comentar entre todos. ¿Se ha leído bien la tabla de evaluación? ¿Y los símbolos matemáticos? ¿Hay
# fragmentos que cortan una tabla o una frase por la mitad? Cuando la respuesta es "No consta", ¿estaba de
# verdad en el PDF? Mira los fragmentos que recibió el modelo. ¿Se contradice el propio documento? Un RAG
# repite lo que dicen los documentos, también sus errores.
#
# LangChain ahorra código, pero corta por caracteres sin saber qué es un bloque de la guía, y la única
# procedencia que guarda es la página.

# %% [markdown]
# ## 7. Una ventana para preguntar
#
# Todo lo anterior cabe detrás de una interfaz como la de cualquier chatbot. **Gradio** es una librería que
# crea una página web a partir de una función: le decimos qué entra (una pregunta) y qué sale (la respuesta y
# sus fuentes), y dibuja el resto. Ejecuta la celda y pregunta en la ventana que aparece debajo.

# %%
import gradio as gr


def preguntar_desde_la_interfaz(pregunta):
    respuesta, recuperados = responder(pregunta)
    return respuesta, "\n".join(lista_de_fuentes(recuperados, respuesta))


interfaz = gr.Interface(
    fn=preguntar_desde_la_interfaz,
    inputs=gr.Textbox(label="Tu pregunta"),
    outputs=[gr.Textbox(label="Respuesta"), gr.Textbox(label="Fragmentos que recibió el modelo")],
    title="Pregúntale a tu PDF",
    description="Responde solo con lo que dice el documento y cita los fragmentos que usa.",
    examples=[PREGUNTA] + PREGUNTAS_DE_EJEMPLO,
    submit_btn="Preguntar",
    clear_btn="Borrar",
    flagging_mode="never",
)
gr.close_all()  # si la celda se ejecuta dos veces, cierra la ventana anterior

# share=False: la ventana no tiene dirección pública en internet
if EN_COLAB:
    # inline=False: no la muestra Gradio, sino Colab, y forzamos el modo claro aunque el navegador esté en oscuro
    from google.colab import output
    interfaz.launch(share=False, inline=False, prevent_thread_lock=True)
    output.serve_kernel_port_as_iframe(interfaz.server_port, path="/?__theme=light", height=700)
else:
    interfaz.launch(share=False)

# %% [markdown]
# ## Para montarlo en tu asignatura
#
# Este notebook sirve para probar la idea, no para dárselo a tus estudiantes. Para un asistente de verdad
# haría falta, como mínimo:
# - Un ordenador de tu universidad en lugar de Colab, con un modelo que no envíe las preguntas ni los
#   documentos fuera.
# - Preparar bien los materiales (la sección 6 muestra lo que se pierde con un PDF tal cual) y actualizarlos
#   cada curso.
# - Probarlo con preguntas reales de tus estudiantes antes de abrirlo, y revisar de vez en cuando lo que
#   responde.
#
# Si quieres dar el paso, habla con el servicio de informática o de innovación docente de tu universidad. Las
# seis preguntas de la diapositiva "Antes de poner un asistente en tu asignatura" son un buen guion para esa
# conversación.
