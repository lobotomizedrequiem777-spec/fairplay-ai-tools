import re
from difflib import SequenceMatcher
import re

def extraer_funciones(codigo):

    patron = r"(?m)^(?:static\s+)?func\s+(\w+)\s*\("

    coincidencias = list(re.finditer(patron, codigo))
    funciones = {}

    for i, coincidencia in enumerate(coincidencias):

        inicio = coincidencia.start()

        fin = (
            coincidencias[i + 1].start()
            if i + 1 < len(coincidencias)
            else len(codigo)
        )

        nombre = coincidencia.group(1)

        funciones[nombre] = codigo[inicio:fin].strip()

    return funciones
def extraer_funciones_proyecto(proyecto):

    resultado = {}

    for archivo, codigo in proyecto.items():

        funciones = extraer_funciones(codigo)

        for nombre, contenido in funciones.items():

            identificador = f"{archivo}::{nombre}"
            resultado[identificador] = contenido

    return resultado

def filtrar_funciones(funciones, minimo_lineas=4):

    resultado = {}

    for nombre, codigo in funciones.items():

        if nombre.startswith("addons/"):
            continue

        lineas = [
            linea for linea in codigo.splitlines()
            if linea.strip()
            and not linea.strip().startswith("#")
        ]

        if len(lineas) >= minimo_lineas:
            resultado[nombre] = codigo

    return resultado

from difflib import SequenceMatcher
import re

def tokenizar_codigo(codigo):

    return re.findall(
        r'\w+|[^\w\s]',
        codigo
    )


def normalizar_codigo(codigo):

    palabras_reservadas = {
        "func", "if", "elif", "else", "for",
        "while", "return", "var", "const",
        "and", "or", "not", "true", "false",
        "void", "float", "int", "bool", "in"
    }

    tokens = tokenizar_codigo(codigo)

    return [
        "NUM" if token.isdigit()
        else "ID" if token.isidentifier()
        and token not in palabras_reservadas
        else token
        for token in tokens
    ]


def similitud_textual(codigo1, codigo2):

    return SequenceMatcher(
        None,
        tokenizar_codigo(codigo1),
        tokenizar_codigo(codigo2),
        autojunk=False
    ).ratio()


def similitud_estructural(codigo1, codigo2):

    return SequenceMatcher(
        None,
        normalizar_codigo(codigo1),
        normalizar_codigo(codigo2),
        autojunk=False
    ).ratio()