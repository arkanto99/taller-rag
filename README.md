# Pregúntale a tus documentos: introducción a los sistemas RAG

Material del taller "Pregúntale a tus documentos", de Pablo Rodríguez (UNED). Es una introducción a los
sistemas RAG (*Retrieval-Augmented Generation*, generación aumentada por recuperación): los asistentes que,
antes de responder, buscan en unos documentos concretos y citan de dónde sacan cada dato. Está pensado para
docentes y no hace falta saber programar.

El caso que recorre todo el taller es el asistente de una asignatura que responde con su guía de estudio, sus
apuntes y la grabación de una tutoría. La pregunta de partida: "¿Es obligatoria la PEC y cuánto cuenta en la
nota final?".

## Cómo está organizado

1. **Teoría.** Por qué hace falta un RAG, qué piezas tiene, qué decisiones hay que tomar al montarlo (cómo
   preparar los materiales, cómo buscar, cómo generar la respuesta), sus límites en educación y cómo
   evaluarlo. Diapositivas en [`presentacion/`](presentacion/).
2. **Práctica.** Construir un RAG paso a paso en Google Colab con los materiales de una asignatura: trocear,
   buscar por palabras y por significado, filtrar por curso, generar la respuesta y evaluar.
3. **Pregúntale a tu PDF.** El mismo RAG en pocas celdas, con LangChain, sobre un PDF real o uno propio, y
   con una ventana de chat para hacerle preguntas.

## Contenido

| Carpeta | Qué hay |
|---|---|
| [`presentacion/`](presentacion/) | Diapositivas de la teoría, en PDF |
| [`notebooks/`](notebooks/) | Los dos notebooks de la práctica, listos para abrir en Colab |
| [`datos/`](datos/) | Los materiales del primer notebook: guías de estudio y tutoría ficticias, preguntas de referencia y unos apuntes reales con licencia abierta (ver [`datos/README.md`](datos/README.md)) |

## Práctica

La práctica se hace en Google Colab, en el navegador: no hay que instalar nada en el ordenador.

| Notebook | Qué se hace | Abrir |
|---|---|---|
| Pregúntale a tus documentos | Construir un RAG paso a paso con los materiales de una asignatura | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arkanto99/taller-rag/blob/main/notebooks/taller_rag.ipynb) |
| Pregúntale a tu PDF | El mismo RAG en pocas celdas, con LangChain, sobre un PDF real o uno tuyo | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arkanto99/taller-rag/blob/main/notebooks/preguntale_a_tu_pdf.ipynb) |

Antes de empezar:
- Hace falta una cuenta de Google. Si la de tu universidad no deja usar Colab, usa una personal.
- Si Colab avisa de que el notebook no lo ha creado Google, pulsa *Ejecutar de todos modos*.
- Para conservar tus cambios: *Archivo → Guardar una copia en Drive*.
- Funcionan sin GPU: el modelo de lenguaje es entonces Gemini, en los servidores de Google. Con GPU (o en tu
  ordenador) es Qwen3 4B, un modelo abierto que se ejecuta con [Ollama](https://ollama.com).
- Con Gemini, las preguntas y los fragmentos de los documentos se envían a Google. No uses documentos
  confidenciales ni con datos personales de estudiantes.
- El segundo notebook descarga la guía de estudio real de *Inferencia Estadística* (Grado en Matemáticas de
  la UNED, curso 2026/27) desde la web de la editorial. La guía no está en este repositorio.

### En tu propio ordenador

Los notebooks también funcionan con Jupyter:

1. Descarga este repositorio (*Code → Download ZIP*) y descomprímelo.
2. Instala [Ollama](https://ollama.com) y descarga el modelo: `ollama pull qwen3:4b-instruct-2507-q4_K_M`
3. Instala las librerías:

   ```
   pip install jupyter torch pandas==2.2.3 matplotlib scikit-learn sentence-transformers==6.3.0 chromadb==1.5.9 rank-bm25==0.2.2 ollama==0.6.4
   ```

   El segundo notebook necesita además las que aparecen en la línea `pip install` de su celda de preparación.
4. Abre los notebooks de la carpeta [`notebooks/`](notebooks/) con Jupyter.

Así las preguntas y los documentos no salen de tu ordenador.

## Bibliografía

Las referencias que se citan en la teoría están en las últimas diapositivas de la presentación.

## Licencia

| Qué | Licencia |
|---|---|
| Código: las celdas de código de los notebooks | [MIT](LICENSE) |
| Material del taller: diapositivas, textos de los notebooks, guías de estudio y tutoría ficticias, preguntas de referencia | [CC BY 4.0](LICENSE-CC-BY-4.0.md), salvo el logotipo de la UNED |
| Apuntes de *Inferencia Estadística* de la Universidad de Granada, de Andrés Herrera Poyatos et al., copiados sin cambios de [libreim/inferencia-estadistica](https://github.com/libreim/inferencia-estadistica) en [`datos/apuntes_ugr/`](datos/apuntes_ugr/) | La de sus autores: texto con [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es) y código LaTeX con [MIT](datos/apuntes_ugr/LICENSE) (ver [`datos/README.md`](datos/README.md)) |

El logotipo de la UNED que aparece en las diapositivas pertenece a la UNED y no está incluido en la licencia
CC BY.
