# Taller RAG: generación aumentada por recuperación

Material del taller de introducción a los sistemas RAG (*Retrieval-Augmented Generation*).

## Contenido

| Carpeta | Qué hay |
|---|---|
| [`presentacion/`](presentacion/) | Diapositivas de la parte teórica (PDF y `.pptx`) |
| [`notebooks/`](notebooks/) | Práctica guiada en Google Colab |
| [`datos/`](datos/) | Corpus de ejemplo: guías de estudio y tutoría ficticias, apuntes reales con licencia abierta |

## Práctica

La práctica se hace en Google Colab con GPU, sin instalar nada en el ordenador.

<!-- TODO: badge "Open in Colab" cuando exista el notebook:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<usuario>/taller-rag/blob/main/notebooks/<notebook>.ipynb)
-->

## Demo

En la última parte del taller se muestra un sistema RAG más completo: recuperación léxica (BM25) y densa sobre Elasticsearch, reordenación con *reranker* y generación con un LLM local, con una interfaz para cambiar cada pieza en directo.

Código de la demo: <!-- TODO: enlace al fork de rag_demostradores, en el tag del taller -->

<!-- TODO: captura o GIF de la interfaz -->

## Bibliografía

<!-- TODO -->

## Licencia

| Qué | Licencia |
|---|---|
| Código: `practica/` y las celdas de código del notebook | [MIT](LICENSE) |
| Material del taller: diapositivas, textos del notebook, guías de estudio y tutoría ficticias, preguntas de referencia | [CC BY 4.0](LICENSE-CC-BY-4.0.md) |
| Apuntes de *Inferencia Estadística* de la Universidad de Granada (`datos/apuntes_ugr/`), de Andrés Herrera Poyatos et al. | Código LaTeX con licencia MIT y texto con CC BY 4.0 (ver [`datos/apuntes_ugr/`](datos/apuntes_ugr/)) |
