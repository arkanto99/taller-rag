# Corpus del taller

El corpus mezcla documentos inventados para el taller "Pregúntale a tus documentos" con apuntes reales publicados con licencia abierta.

| Fichero | Qué es | Origen | Índice |
|---|---|---|---|
| `guia_ie_2026-27.json` | Guía de estudio de *Inferencia estadística*, curso 2026/27 | **Ficticia** | A y B |
| `guia_ie_2025-26.json` | La misma guía del curso pasado: la PEC cuenta un 20 %, se entrega el 20 de mayo y es otro trabajo | **Ficticia** | A y B |
| `tutoria_ie_2027-03-12.txt` | Transcripción automática, sin corregir, de una tutoría grabada | **Ficticia** | A y B |
| `apuntes_ugr/*.tex` | Apuntes de *Inferencia Estadística* de la Universidad de Granada, en LaTeX (ver abajo) | **Real**, CC BY 4.0 | A y B |
| `guia_ml_2026-27.json` | Guía de una segunda asignatura, *Modelos lineales*, con una PEC voluntaria | **Ficticia** | Solo B |
| `preguntas_referencia.json` | Preguntas de referencia con su respuesta y sus fuentes, para evaluar | Elaboración propia | — |
| `vectores_bge_m3.npz` | Los vectores de todos los fragmentos, calculados con bge-m3 para que el notebook no tarde | Elaboración propia | — |

Las guías siguen la plantilla de las guías de estudio de la UNED, pero las asignaturas, las personas y los textos son inventados.

## Apuntes de la Universidad de Granada

- **Autoría:** Andrés Herrera Poyatos, Nuria Rodríguez Barroso, Javier Poyatos Amador, María del Mar Ruiz Martín y Juan Luis Suárez Díaz.
- **Título:** *Inferencia Estadística. Apuntes*, Universidad de Granada.
- **Fuente:** <https://github.com/libreim/inferencia-estadistica>, rama `master`, commit `40b0c13` (30-01-2017).
- **Licencia:** el texto, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es); el código LaTeX, MIT (ver [`apuntes_ugr/LICENSE`](apuntes_ugr/LICENSE) y [`apuntes_ugr/README.md`](apuntes_ugr/README.md), los del repositorio original).
- **Cómo se usan:** los ficheros están copiados en `datos/apuntes_ugr/` sin modificarlos. Si falta alguno de los que usa, el notebook lo descarga del repositorio original, siempre del mismo commit. Al trocearlos, el notebook quita las órdenes de formato de LaTeX y conserva las fórmulas.

## Licencia del resto del corpus

CC BY 4.0.
