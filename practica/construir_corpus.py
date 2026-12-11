# -*- coding: utf-8 -*-
"""Genera las guías de estudio ficticias del taller en JSON (carpeta datos/).

Las guías siguen la plantilla de las guías de estudio de la UNED (apartados con bloques de campos
"etiqueta: valor"), pero las asignaturas, las personas y todos los textos son inventados.

- Guía de "Inferencia estadística", curso 2026/27. Sus apuntes son reales: los de la asignatura
  homónima de la Universidad de Granada (datos/apuntes_ugr, CC BY 4.0).
- La misma guía, curso 2025/26: se obtiene de la anterior cambiando solo lo que se indica.
- Guía de "Modelos lineales", curso 2026/27: segunda asignatura, solo para el índice B.

Uso:  python construir_corpus.py
"""
import copy
import json
import os

CARPETA_DATOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datos")
AVISO = ('DOCUMENTO FICTICIO. Guía inventada para el taller "Pregúntale a tus documentos", '
         "siguiendo la plantilla de las guías de estudio de la UNED.")


def campo(etiqueta, valor):
    return {"etiqueta": etiqueta, "valor": valor}


def bloque(id_bloque, apartado, titulo, campos):
    return {"id": id_bloque, "apartado": apartado, "titulo": titulo, "campos": campos}


def parrafos(*textos):
    """Une varios párrafos en un solo valor, separados por una línea en blanco."""
    return "\n\n".join(textos)


def lista(*elementos):
    """Une varios elementos en un solo valor, uno por línea."""
    return "\n".join("- " + e for e in elementos)


# =============================================================================================
# Inferencia estadística, curso 2026/27
# =============================================================================================
GUIA_IE_2627 = {
    "id": "guia-ie-2026-27",
    "tipo": "guía de estudio",
    "asignatura": "Inferencia estadística",
    "titulacion": "Grado en Matemáticas",
    "curso": "2026/27",
    "aviso": AVISO,
    "bloques": [
        bloque("presentacion", "1. Presentación y contextualización", "PRESENTACIÓN Y CONTEXTUALIZACIÓN", [
            campo("Presentación", parrafos(
                "Inferencia estadística es una asignatura obligatoria de tercer curso del Grado en Matemáticas, "
                "de 6 créditos ECTS, que se imparte en el segundo semestre. Su objeto de estudio es cómo obtener "
                "conclusiones sobre una población a partir de la información que proporciona una muestra, y cómo "
                "cuantificar la incertidumbre de esas conclusiones.",
                "La asignatura aborda los tres problemas clásicos de la inferencia paramétrica: la estimación "
                "puntual de parámetros, los tests de hipótesis y el enfoque bayesiano. En todos ellos se combina "
                "el desarrollo teórico, con definiciones, teoremas y demostraciones, con ejemplos de aplicación "
                "y con la simulación por ordenador.")),
            campo("Contextualización", parrafos(
                "La asignatura se apoya directamente en Probabilidad (segundo curso), de la que toma el lenguaje "
                "de las variables aleatorias, las distribuciones y los teoremas límite. A su vez, proporciona la "
                "base de las asignaturas de cuarto curso Modelos lineales y Análisis multivariante, y de buena "
                "parte de los Trabajos Fin de Grado de la mención en Estadística.",
                "Fuera del grado, los métodos que se estudian son los que sustentan el análisis de datos en "
                "ciencias experimentales, medicina, economía o ciencias sociales: decidir si un tratamiento "
                "tiene efecto, estimar una proporción a partir de una encuesta o actualizar una creencia a la "
                "vista de nuevos datos.")),
        ]),
        bloque("requisitos", "2. Requisitos y recomendaciones", "REQUISITOS Y/O RECOMENDACIONES PARA CURSAR LA ASIGNATURA", [
            campo("Requisitos", "No hay requisitos formales para matricularse en la asignatura."),
            campo("Recomendaciones", parrafos(
                "Es muy recomendable haber superado Probabilidad y las asignaturas de Cálculo de primer y segundo "
                "curso. En particular, conviene manejar con soltura el cálculo de integrales múltiples, las "
                "funciones generatrices de momentos, los distintos modos de convergencia de variables aleatorias "
                "y el teorema central del límite.",
                "Para la prueba de evaluación continua se usará R o una hoja de cálculo. No hace falta experiencia "
                "previa en programación: en el curso virtual hay una guía de iniciación y ejemplos comentados.")),
        ]),
        bloque("equipo", "3. Equipo docente", "EQUIPO DOCENTE", [
            campo("Coordinación de la asignatura", "Dra. Lucía Herrero Vidal (nombre ficticio)"),
            campo("Equipo docente", "Dr. Tomás Ferrer Gil (nombre ficticio)"),
            campo("Reparto", "La coordinadora atiende los temas 1 a 3 y la organización de la asignatura; "
                             "el resto del equipo docente atiende los temas 4 a 6 y la prueba de evaluación continua."),
        ]),
        bloque("atencion", "4. Horario de atención al estudiante", "HORARIO DE ATENCIÓN AL ESTUDIANTE", [
            campo("Foros", parrafos(
                "La vía principal de comunicación son los foros del curso virtual. Hay un foro por cada tema para "
                "las dudas de contenido y un foro general para las cuestiones de organización (fechas, evaluación, "
                "funcionamiento del curso). El equipo docente responde en un plazo máximo de 48 horas lectivas.",
                "Antes de abrir un hilo nuevo, conviene comprobar si la duda ya se ha planteado: muchas preguntas "
                "frecuentes están resueltas en el hilo fijado al principio de cada foro.")),
            campo("Guardias del equipo docente", "Martes de 10:00 a 14:00, por teléfono o videoconferencia, previa "
                                                 "cita solicitada a través del curso virtual."),
            campo("Asuntos personales", "Las cuestiones que afecten a un estudiante concreto (por ejemplo, una "
                                         "revisión de calificación) se tratan por correo electrónico desde el curso "
                                         "virtual, no en los foros."),
        ]),
        bloque("tutorizacion", "5. Tutorización en centros asociados", "TUTORIZACIÓN EN CENTROS ASOCIADOS", [
            campo("", parrafos(
                "La asignatura cuenta con una tutoría intercampus quincenal por videoconferencia, los jueves de "
                "18:00 a 19:00, a cargo de una tutora del centro asociado. Las sesiones se dedican a resolver "
                "problemas y a aclarar dudas del temario; se graban y quedan disponibles en el curso virtual.",
                "La tutora no corrige la prueba de evaluación continua, pero puede orientar sobre su planteamiento. "
                "La calificación de la PEC corresponde al equipo docente.")),
        ]),
        bloque("competencias", "6. Competencias que adquiere el estudiante", "COMPETENCIAS QUE ADQUIERE EL ESTUDIANTE", [
            campo("Competencias generales", lista(
                "CG1. Capacidad de análisis y síntesis de problemas complejos.",
                "CG2. Razonamiento crítico y capacidad para evaluar la validez de un argumento.",
                "CG3. Comunicación de resultados técnicos de forma rigurosa y comprensible.")),
            campo("Competencias específicas", lista(
                "CE1. Comprender y utilizar el lenguaje matemático de la inferencia estadística.",
                "CE2. Construir estimadores y estudiar sus propiedades.",
                "CE3. Plantear y resolver tests de hipótesis paramétricos e interpretar sus resultados.",
                "CE4. Aplicar el enfoque bayesiano a problemas de estimación sencillos.",
                "CE5. Usar herramientas informáticas para simular y analizar datos.")),
        ]),
        bloque("resultados", "7. Resultados de aprendizaje", "RESULTADOS DE APRENDIZAJE", [
            campo("", "Al terminar la asignatura, el estudiante será capaz de:\n" + lista(
                "identificar el modelo estadístico adecuado para un problema y sus parámetros;",
                "obtener estimadores por el método de los momentos y por máxima verosimilitud;",
                "estudiar la suficiencia, el sesgo, la eficiencia y la consistencia de un estimador;",
                "calcular la información de Fisher y la cota de Cramér-Rao;",
                "construir tests de hipótesis mediante el lema de Neyman-Pearson y la razón de verosimilitudes;",
                "calcular e interpretar correctamente un p-valor;",
                "obtener distribuciones a posteriori con familias conjugadas;",
                "diseñar un pequeño estudio de simulación y comunicar sus resultados.")),
        ]),
        bloque("contenidos", "8. Contenidos", "CONTENIDOS", [
            campo("Tema 1. Introducción a la inferencia",
                  "Variables y vectores aleatorios, distribución conjunta, muestra aleatoria simple y familias de "
                  "distribuciones paramétricas. Es un tema de repaso y de fijación de la notación; se apoya en la "
                  "asignatura Probabilidad."),
            campo("Tema 2. Familias de distribuciones",
                  "Principales distribuciones discretas (uniforme, Poisson, binomial, multinomial) y continuas "
                  "(uniforme, normal, gamma, beta, Cauchy, Laplace, t de Student). Requiere el tema 1."),
            campo("Tema 3. Estimación de parámetros",
                  "Método de los momentos y de máxima verosimilitud. Estadísticos suficientes, función score e "
                  "información de Fisher, estimadores insesgados y cota de Cramér-Rao, consistencia y propiedades "
                  "asintóticas del estimador de máxima verosimilitud. Requiere los temas 1 y 2."),
            campo("Tema 4. La familia exponencial",
                  "Definición, ejemplos y propiedades de la familia exponencial, y su relación con la suficiencia. "
                  "Requiere el tema 3."),
            campo("Tema 5. Tests de hipótesis",
                  "Errores de tipo 1 y de tipo 2, función de potencia, tamaño y nivel de significación. Lema de "
                  "Neyman-Pearson y tests uniformemente más potentes. Descripción de un test mediante p-valores. "
                  "Tests de la razón de verosimilitudes. Requiere los temas 2 y 3."),
            campo("Tema 6. Estadística bayesiana",
                  "Distribuciones a priori y a posteriori, comparación con el enfoque clásico, familias conjugadas, "
                  "distribución de Jeffreys, convergencia de las distribuciones a posteriori y tests de hipótesis "
                  "bayesianos. Requiere los temas 2, 3 y 5."),
        ]),
        bloque("metodologia", "9. Metodología", "METODOLOGÍA", [
            campo("", parrafos(
                "La asignatura sigue la metodología de la enseñanza a distancia. El material básico son los apuntes "
                "recomendados en la bibliografía, que cubren todo el temario, complementados con vídeos breves de "
                "cada tema y con colecciones de problemas resueltos en el curso virtual.",
                "Se recomienda una dedicación de unas 10 horas semanales, siguiendo el cronograma publicado en el "
                "curso virtual: dos semanas para los temas 1 y 2, cuatro para el tema 3, una para el tema 4, "
                "cuatro para el tema 5 y tres para el tema 6. Al final de cada tema hay un cuestionario de "
                "autoevaluación que permite comprobar si se han entendido los conceptos principales.",
                "La prueba de evaluación continua se desarrolla entre marzo y mayo, en paralelo al estudio de los "
                "temas 3 a 5, y obliga a poner en práctica, mediante simulación, los conceptos de estimación y de "
                "potencia de un test.")),
        ]),
        bloque("presencial", "10. Sistema de evaluación", "TIPO DE PRUEBA PRESENCIAL", [
            campo("Tipo de examen", "Examen mixto: preguntas tipo test y problemas de desarrollo"),
            campo("Preguntas test", "10"),
            campo("Preguntas desarrollo", "2"),
            campo("Duración del examen", "120 (minutos)"),
            campo("Material permitido en el examen", "Calculadora no programable y las tablas estadísticas que se "
                                                     "entregan junto con el examen"),
            campo("Criterios de evaluación", parrafos(
                "Las preguntas tipo test valen 0,5 puntos cada una; las respuestas incorrectas restan 0,15 puntos y "
                "las preguntas en blanco no puntúan. Cada problema vale 2,5 puntos.",
                "En los problemas se valora el planteamiento, la corrección de los cálculos y la justificación de "
                "cada paso. Un resultado numérico sin justificar no puntúa.")),
            campo("% del examen sobre la nota final", "70"),
            campo("Nota del examen para aprobar sin PEC", ""),
            campo("Nota máxima que aporta el examen a la calificación final sin PEC", ""),
            campo("Nota mínima en el examen para sumar la PEC", "5"),
            campo("Comentarios y observaciones", parrafos(
                "Los problemas suelen consistir en obtener un estimador de máxima verosimilitud y estudiar alguna de "
                "sus propiedades, o en construir un test de hipótesis y calcular su potencia. En el curso virtual "
                "hay exámenes de convocatorias anteriores con sus soluciones.")),
        ]),
        bloque("pec", "10. Sistema de evaluación", "PRUEBAS DE EVALUACIÓN CONTINUA (PEC)", [
            campo("¿Hay PEC?", "Sí, PEC no presencial"),
            campo("Descripción", "Trabajo práctico obligatorio, individual o en pareja: estudio por simulación de la "
                                 "potencia de un test de hipótesis, con R o con una hoja de cálculo. Se entrega un "
                                 "informe de diez páginas como máximo, junto con el código o la hoja utilizados."),
            campo("Criterios de evaluación", "Se valoran el planteamiento del estudio de simulación, la corrección del "
                                             "código, la interpretación de los resultados y la claridad del informe."),
            campo("Ponderación de la PEC en la nota final", "30 %"),
            campo("Fecha aproximada de entrega", "15 de mayo"),
            campo("Comentarios y observaciones", "El enunciado se publica en el curso virtual a principios de marzo. "
                                                 "La nota de la PEC se conserva para la convocatoria extraordinaria de "
                                                 "septiembre del mismo curso, pero no para cursos posteriores."),
        ]),
        bloque("otras", "10. Sistema de evaluación", "OTRAS ACTIVIDADES EVALUABLES", [
            campo("¿Hay otra/s actividad/es evaluable/s?", "Sí, no presencial"),
            campo("Descripción", 'Cuestionarios de autoevaluación por tema (en el curso virtual se llaman "PEC de '
                                 'autoevaluación"). Son voluntarios y sirven para practicar.'),
            campo("Criterios de evaluación", "No se califican. Al terminar cada cuestionario, el curso virtual "
                                             "muestra la puntuación obtenida y las respuestas correctas."),
            campo("Ponderación en la nota final", "0 %"),
            campo("Fecha aproximada de entrega", "Disponibles durante todo el semestre"),
            campo("Comentarios y observaciones", ""),
        ]),
        bloque("nota", "10. Sistema de evaluación", "¿CÓMO SE OBTIENE LA NOTA FINAL?", [
            campo("", parrafos(
                "Para aprobar es imprescindible entregar la PEC. La nota final se calcula como 0,7 × nota del examen "
                "+ 0,3 × nota de la PEC, siempre que en el examen se alcance la nota mínima de 5. Si no se alcanza, "
                "la nota final es la del examen.",
                "La asignatura se aprueba con una nota final igual o superior a 5.")),
        ]),
        bloque("bibliografia", "11. Bibliografía básica", "BIBLIOGRAFÍA BÁSICA", [
            campo("", parrafos(
                "Herrera Poyatos, A., Rodríguez Barroso, N., Poyatos Amador, J., Ruiz Martín, M. M. y Suárez Díaz, "
                "J. L. Apuntes de Inferencia Estadística. Universidad de Granada. Disponibles con licencia CC BY 4.0 "
                "en el repositorio libreim/inferencia-estadistica de GitHub.",
                "Estos apuntes cubren todo el temario y son el texto de referencia de la asignatura. El orden de los "
                "temas de esta guía sigue el de sus capítulos.")),
        ]),
        bloque("complementaria", "12. Bibliografía complementaria", "BIBLIOGRAFÍA COMPLEMENTARIA", [
            campo("", lista(
                "Casella, G. y Berger, R. L. (2002). Statistical Inference (2.ª ed.). Duxbury.",
                "DeGroot, M. H. y Schervish, M. J. (2012). Probability and Statistics (4.ª ed.). Pearson.",
                "Rohatgi, V. K. y Saleh, A. K. Md. E. (2015). An Introduction to Probability and Statistics "
                "(3.ª ed.). Wiley.")),
        ]),
        bloque("recursos", "13. Recursos de apoyo y webgrafía", "RECURSOS DE APOYO Y WEBGRAFÍA", [
            campo("", parrafos(
                "En el curso virtual el estudiante encontrará: vídeos breves de cada tema, colecciones de problemas "
                "resueltos, los cuestionarios de autoevaluación, el enunciado y la plantilla de la PEC, exámenes de "
                "convocatorias anteriores con sus soluciones y las grabaciones de las tutorías.",
                "Para la PEC se recomienda R con el entorno RStudio, ambos de libre distribución. También puede "
                "usarse cualquier hoja de cálculo.")),
        ]),
        bloque("igualdad", "14. Igualdad de género", "IGUALDAD DE GÉNERO", [
            campo("", "En esta guía se usa el masculino genérico para referirse a personas de cualquier sexo, con el "
                      "único fin de facilitar la lectura."),
        ]),
    ],
}


def guia_ie_2526():
    """La guía del curso pasado: la misma plantilla y casi el mismo texto, con estos cambios."""
    guia = copy.deepcopy(GUIA_IE_2627)
    guia["id"] = "guia-ie-2025-26"
    guia["curso"] = "2025/26"
    cambios = {
        "% del examen sobre la nota final": "80",
        "Ponderación de la PEC en la nota final": "20 %",
        "Fecha aproximada de entrega": "20 de mayo",
        "Preguntas test": "12",
        "Preguntas desarrollo": "3",
    }
    for b in guia["bloques"]:
        for c in b["campos"]:
            if c["etiqueta"] in cambios and b["id"] in ("presencial", "pec"):
                c["valor"] = cambios[c["etiqueta"]]
            c["valor"] = c["valor"].replace("los jueves de 18:00 a 19:00", "los miércoles de 17:00 a 18:00")
            c["valor"] = c["valor"].replace("0,7 × nota del examen + 0,3 × nota de la PEC",
                                            "0,8 × nota del examen + 0,2 × nota de la PEC")
            c["valor"] = c["valor"].replace("estudio por simulación de la potencia de un test de hipótesis",
                                            "estudio por simulación del sesgo y la varianza de dos estimadores")
            c["valor"] = c["valor"].replace("Las preguntas tipo test valen 0,5 puntos cada una; las respuestas "
                                            "incorrectas restan 0,15 puntos",
                                            "Las preguntas tipo test valen 0,5 puntos cada una; las respuestas "
                                            "incorrectas no restan")
            c["valor"] = c["valor"].replace("Cada problema vale 2,5 puntos.", "Cada problema vale 1,33 puntos.")
    return guia


# =============================================================================================
# Segunda asignatura (solo para el índice B): misma plantilla, PEC voluntaria que suma hasta 1 punto
# =============================================================================================
GUIA_ML_2627 = {
    "id": "guia-ml-2026-27",
    "tipo": "guía de estudio",
    "asignatura": "Modelos lineales",
    "titulacion": "Grado en Matemáticas",
    "curso": "2026/27",
    "aviso": AVISO,
    "bloques": [
        bloque("presentacion", "1. Presentación y contextualización", "PRESENTACIÓN Y CONTEXTUALIZACIÓN", [
            campo("Presentación", parrafos(
                "Modelos lineales es una asignatura optativa de cuarto curso del Grado en Matemáticas, de 6 créditos "
                "ECTS, que se imparte en el primer semestre. Estudia los modelos de regresión lineal simple y "
                "múltiple y el análisis de la varianza, desde su formulación matricial hasta su aplicación con datos "
                "reales.",
                "Se pone el acento en la diagnosis del modelo y en la interpretación de los resultados, que son las "
                "competencias más demandadas en la práctica profesional.")),
            campo("Contextualización", "Se apoya en Inferencia estadística, de la que utiliza la estimación por "
                                       "máxima verosimilitud y los tests de hipótesis, y en Álgebra lineal."),
        ]),
        bloque("requisitos", "2. Requisitos y recomendaciones", "REQUISITOS Y/O RECOMENDACIONES PARA CURSAR LA ASIGNATURA", [
            campo("Requisitos", "No hay requisitos formales para matricularse en la asignatura."),
            campo("Recomendaciones", "Haber superado Inferencia estadística y Álgebra lineal, y tener nociones "
                                     "básicas de R."),
        ]),
        bloque("equipo", "3. Equipo docente", "EQUIPO DOCENTE", [
            campo("Coordinación de la asignatura", "Dra. Elena Campos Ruiz (nombre ficticio)"),
        ]),
        bloque("atencion", "4. Horario de atención al estudiante", "HORARIO DE ATENCIÓN AL ESTUDIANTE", [
            campo("Foros", "Las dudas se plantean en los foros del curso virtual, que se atienden de lunes a viernes."),
            campo("Guardias del equipo docente", "Lunes de 16:00 a 20:00, por teléfono o videoconferencia."),
        ]),
        bloque("contenidos", "8. Contenidos", "CONTENIDOS", [
            campo("Tema 1. Regresión lineal simple", "Estimación por mínimos cuadrados, inferencia sobre los "
                                                     "coeficientes y predicción."),
            campo("Tema 2. Regresión lineal múltiple", "Formulación matricial, estimación, contrastes sobre los "
                                                       "coeficientes y multicolinealidad."),
            campo("Tema 3. Diagnosis del modelo", "Análisis de residuos, observaciones influyentes y transformaciones."),
            campo("Tema 4. Selección de variables", "Criterios de información y métodos paso a paso."),
            campo("Tema 5. Análisis de la varianza", "Modelos con uno y dos factores y comparaciones múltiples."),
        ]),
        bloque("presencial", "10. Sistema de evaluación", "TIPO DE PRUEBA PRESENCIAL", [
            campo("Tipo de examen", "Examen de desarrollo"),
            campo("Preguntas desarrollo", "4"),
            campo("Duración del examen", "120 (minutos)"),
            campo("Material permitido en el examen", "Calculadora y un formulario oficial que se entrega con el examen"),
            campo("Criterios de evaluación", "Cada problema vale 2,5 puntos. Se valora especialmente la interpretación "
                                             "de los resultados."),
            campo("% del examen sobre la nota final", "100"),
            campo("Nota del examen para aprobar sin PEC", "5"),
            campo("Nota máxima que aporta el examen a la calificación final sin PEC", "10"),
            campo("Nota mínima en el examen para sumar la PEC", "5"),
            campo("Comentarios y observaciones", ""),
        ]),
        bloque("pec", "10. Sistema de evaluación", "PRUEBAS DE EVALUACIÓN CONTINUA (PEC)", [
            campo("¿Hay PEC?", "Sí, PEC no presencial"),
            campo("Descripción", "Análisis de un conjunto de datos reales con un modelo de regresión lineal múltiple "
                                 "en R. Es voluntaria."),
            campo("Criterios de evaluación", "Se valoran la elección del modelo, la diagnosis y la interpretación."),
            campo("Ponderación de la PEC en la nota final", "Hasta 1 punto que se suma a la nota del examen"),
            campo("Fecha aproximada de entrega", "30 de noviembre"),
            campo("Comentarios y observaciones", "Quien no entregue la PEC puede obtener igualmente la máxima "
                                                 "calificación con el examen."),
        ]),
        bloque("otras", "10. Sistema de evaluación", "OTRAS ACTIVIDADES EVALUABLES", [
            campo("¿Hay otra/s actividad/es evaluable/s?", "No"),
        ]),
        bloque("nota", "10. Sistema de evaluación", "¿CÓMO SE OBTIENE LA NOTA FINAL?", [
            campo("", "Si no se entrega la PEC, la nota final es la del examen. Si se entrega, su nota (de 0 a 1 "
                      "punto) se suma a la del examen, siempre que en el examen se obtenga al menos un 5. La nota "
                      "final no puede superar el 10."),
        ]),
        bloque("bibliografia", "11. Bibliografía básica", "BIBLIOGRAFÍA BÁSICA", [
            campo("", "Apuntes del equipo docente, disponibles en el curso virtual."),
        ]),
    ],
}


def guardar_json(datos, nombre):
    ruta = os.path.join(CARPETA_DATOS, nombre)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=2)
    print("Guardado:", os.path.normpath(ruta))


if __name__ == "__main__":
    os.makedirs(CARPETA_DATOS, exist_ok=True)
    guardar_json(GUIA_IE_2627, "guia_ie_2026-27.json")
    guardar_json(guia_ie_2526(), "guia_ie_2025-26.json")
    guardar_json(GUIA_ML_2627, "guia_ml_2026-27.json")
