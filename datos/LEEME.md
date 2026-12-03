# Corpus del taller

El corpus mezcla documentos inventados para el taller «Pregúntale a tus documentos» con apuntes reales publicados con licencia abierta.

| Fichero | Qué es | Origen | Índice |
|---|---|---|---|
| `guia_ie_2026-27.json` | Guía de estudio de *Inferencia estadística*, curso 2026/27 | **Ficticia** | A y B |
| `guia_ie_2025-26.json` | La misma guía del curso pasado: la PEC cuenta un 20 %, se entrega el 20 de mayo y es otro trabajo | **Ficticia** | A y B |
| `tutoria_ie_2027-03-12.txt` | Transcripción automática, sin corregir, de una tutoría grabada | **Ficticia** | A y B |
| `apuntes_ugr/*.tex` | Apuntes de *Inferencia Estadística* de la Universidad de Granada, en LaTeX | **Real**, CC BY 4.0 (ver abajo) | A y B |
| `guia_ml_2026-27.json` | Guía de una segunda asignatura, *Modelos lineales*, con una PEC voluntaria | **Ficticia** | Solo B |
| `preguntas_referencia.json` | Preguntas de referencia con su respuesta y sus fuentes, para evaluar | Elaboración propia | — |

Las guías siguen la plantilla de las guías de estudio de la UNED, pero las asignaturas, las personas y los textos son inventados. Las guías en JSON se generan con `practica/construir_corpus.py`: para cambiarlas, hay que editar ese script y volver a ejecutarlo.

## Apuntes de la Universidad de Granada

- **Autoría:** Andrés Herrera Poyatos, Nuria Rodríguez Barroso, Javier Poyatos Amador, María del Mar Ruiz Martín y Juan Luis Suárez Díaz.
- **Título:** *Inferencia Estadística. Apuntes*, Universidad de Granada.
- **Fuente:** <https://github.com/libreim/inferencia-estadistica>, rama `master`, commit `40b0c13` (30-01-2017).
- **Licencia:** el texto, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es); el código LaTeX, MIT (ver `apuntes_ugr/LICENSE` y `apuntes_ugr/README.md`).
- **Cambios:** ninguno. Se han copiado los ficheros `inference.tex` y `Sections/*.tex` sin modificar, junto con la licencia y el README originales.

## Licencia del resto del corpus

CC BY 4.0.
