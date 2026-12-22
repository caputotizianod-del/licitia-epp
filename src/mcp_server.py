"""
Servidor MCP (Model Context Protocol) de LicitIA-EPP (Hito 4).

Expone las capacidades centrales del sistema como herramientas tipadas usando
`FastMCP`, permitiendo que cualquier cliente MCP (agentes LLM, MCP Inspector,
Claude Desktop, Antigravity, etc.) orqueste de forma autónoma:
1. Ingesta multimodal y extracción estructurada de pliegos licitatorios.
2. Búsqueda semántica y preguntas RAG con trazabilidad de página.
3. Consulta de normativa argentina de seguridad e higiene (EPP por tarea).
4. Auditoría visual de EPP mediante Ultralytics YOLOv8.

Ejecución por transporte stdio (estándar MCP):
    python src/mcp_server.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Aseguramos que la raíz del proyecto esté en sys.path al ejecutar el script directo
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from fastmcp import FastMCP

from src.ingesta_pdf import extraer_paginas_pdf, guardar_extraccion_json
from src.rag_pliegos import (
    FichaLicitacion,
    extraer_ficha_licitacion,
    guardar_ficha_json,
    indexar_pliego,
    normalizar_pliego_id,
    obtener_coleccion_chroma,
    responder_pregunta_rag,
)
from src.schemas.sourcing import ItemPliego
from src.security import (
    DIRECTORIOS_SANDBOX_DEFAULT,
    sanitizar_identificador_seguro,
    validar_ruta_segura,
)
from src.sourcing import (
    buscar_proveedores_b2b_consolidado_sync,
    buscar_proveedores_b2b_sync,
    exportar_sourcing_excel,
    extraer_items_desde_ficha,
)
from src.vision_epp import (
    auditar_imagen_epp,
    extraer_epp_desde_ficha_json,
)

# Instancia principal del servidor MCP
mcp = FastMCP(
    name="LicitIA-EPP",
    instructions=(
        "Servidor de herramientas para análisis de pliegos licitatorios con RAG "
        "y auditoría visual de Elementos de Protección Personal (EPP) con YOLOv8."
    ),
)


# ==============================================================================
# BASE DE CONOCIMIENTO DE NORMATIVA DE SEGURIDAD E HIGIENE (ARGENTINA)
# ==============================================================================

NORMATIVA_EPP_POR_TAREA: dict[str, dict[str, Any]] = {
    "poda en altura": {
        "normativa_aplicable": [
            "Ley Nacional 19.587 de Higiene y Seguridad en el Trabajo",
            "Decreto 911/96 (Reglamento de Higiene y Seguridad para la Industria de la Construcción - Trabajos en altura > 2m)",
            "Resolución SRT 299/11 (Constancia de entrega de ropa de trabajo y EPP certificados)",
        ],
        "epp_obligatorios": [
            "casco",
            "arnes",
            "guantes",
            "gafas de seguridad",
            "calzado de seguridad",
            "chaleco reflectivo",
        ],
        "observaciones": (
            "En poda en altura (>2 metros) el arnés anticaídas con cabo de vida y el "
            "casco con barboquejo son críticos. Se requiere además protección ocular "
            "contra proyección de astillas y guantes anticorte."
        ),
    },
    "obra menor": {
        "normativa_aplicable": [
            "Ley Nacional 19.587 de Higiene y Seguridad en el Trabajo",
            "Decreto 911/96 (Industria de la Construcción)",
            "Resolución SRT 299/11 (Registro obligatorio de entrega de EPP)",
        ],
        "epp_obligatorios": [
            "casco",
            "guantes",
            "gafas de seguridad",
            "calzado de seguridad",
            "chaleco reflectivo",
        ],
        "observaciones": (
            "Para albañilería, refacciones o mantenimiento edilicio se exige casco, "
            "calzado con puntera de seguridad, guantes de trabajo y protección ocular."
        ),
    },
    "riesgo electrico": {
        "normativa_aplicable": [
            "Ley Nacional 19.587 - Decreto 351/79 Anexo VI (Instalaciones Eléctricas)",
            "Resolución SRT 3068/14 (Reglamento para la Ejecución de Trabajos con Tensión)",
            "Resolución SRT 299/11",
        ],
        "epp_obligatorios": [
            "casco",
            "guantes",
            "gafas de seguridad",
            "calzado de seguridad",
        ],
        "observaciones": (
            "Casco dieléctrico (Clase E), guantes aislantes certificados según nivel "
            "de tensión, calzado dieléctrico y protección facial/ocular contra arco eléctrico."
        ),
    },
    "trabajo en altura": {
        "normativa_aplicable": [
            "Ley Nacional 19.587",
            "Decreto 911/96 Art. 52 a 57 (Caída de personas a distinto nivel > 2m)",
            "Resolución SRT 299/11",
        ],
        "epp_obligatorios": [
            "casco",
            "arnes",
            "calzado de seguridad",
            "guantes",
        ],
        "observaciones": (
            "Todo trabajo a más de 2 metros de altura exige arnés de cuerpo completo "
            "anclado a punto fijo independiente y casco con barboquejo."
        ),
    },
}


# ==============================================================================
# FUNCIONES DE NEGOCIO (reutilizables tanto por MCP como por Streamlit)
# ==============================================================================


def consultar_normativa_epp_logica(tarea: str) -> dict[str, Any]:
    """Lógica pura para consultar normativa de seguridad según el tipo de tarea."""
    clave = tarea.strip().lower()
    if clave in NORMATIVA_EPP_POR_TAREA:
        return {"tarea": clave, **NORMATIVA_EPP_POR_TAREA[clave]}

    # Búsqueda parcial flexible
    for nombre_tarea, info in NORMATIVA_EPP_POR_TAREA.items():
        if clave in nombre_tarea or nombre_tarea in clave:
            return {"tarea": nombre_tarea, **info}

    return {
        "tarea": tarea,
        "normativa_aplicable": [
            "Ley Nacional 19.587 de Higiene y Seguridad en el Trabajo",
            "Resolución SRT 299/11",
        ],
        "epp_obligatorios": ["casco", "guantes", "gafas de seguridad", "calzado de seguridad"],
        "observaciones": (
            "No se encontró un perfil específico para esa tarea; se devuelve el kit "
            "básico preventivo. Tareas registradas: "
            + ", ".join(NORMATIVA_EPP_POR_TAREA.keys())
        ),
    }


def listar_pliegos_en_chroma() -> list[str]:
    """Devuelve los identificadores únicos (`pliego_id`) indexados en ChromaDB."""
    coleccion = obtener_coleccion_chroma()
    datos = coleccion.get(include=["metadatas"])
    metadatas = datos.get("metadatas") or []
    ids_unicos = sorted(
        {str(m["pliego_id"]) for m in metadatas if m and "pliego_id" in m}
    )
    return ids_unicos


# ==============================================================================
# HERRAMIENTAS EXPUESTAS POR EL SERVIDOR MCP (FastMCP)
# ==============================================================================


@mcp.tool()
def ingestar_y_analizar_pliego(
    ruta_pdf: str,
    pliego_id: str | None = None,
    forzar_multimodal: bool = False,
) -> dict[str, Any]:
    """
    Procesa un pliego licitatorio en PDF (digital o escaneado/manuscrito),
    lo indexa en ChromaDB con trazabilidad de página y extrae su ficha
    estructurada (presupuesto, plazos, requisitos excluyentes y EPP exigidos).
    """
    pdf_path = validar_ruta_segura(
        ruta=ruta_pdf,
        directorios_permitidos=DIRECTORIOS_SANDBOX_DEFAULT,
        extensiones_permitidas={".pdf"},
        debe_existir=True,
    )
    id_final = (
        sanitizar_identificador_seguro(pliego_id)
        if pliego_id
        else normalizar_pliego_id(pdf_path.name)
    )

    paginas = extraer_paginas_pdf(
        ruta_pdf=pdf_path,
        forzar_multimodal=forzar_multimodal,
        verbose=False,
    )
    ruta_paginas = guardar_extraccion_json(paginas, f"data/salidas/{id_final}_paginas.json")

    resumen_chroma = indexar_pliego(paginas=paginas, pliego_id=id_final)
    ficha = extraer_ficha_licitacion(paginas=paginas, pliego_id=id_final)
    ruta_ficha = guardar_ficha_json(ficha, f"data/salidas/ficha_{id_final}.json")

    return {
        "pliego_id": id_final,
        "archivo_paginas": str(ruta_paginas),
        "archivo_ficha": str(ruta_ficha),
        "indexacion": resumen_chroma,
        "ficha": ficha.model_dump(),
    }


@mcp.tool()
def consultar_pliego_rag(
    pregunta: str,
    pliego_id: str | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """
    Realiza una consulta RAG en lenguaje natural sobre los pliegos indexados
    en ChromaDB, devolviendo la respuesta con citas de página y los fragmentos fuente.
    """
    id_seguro = sanitizar_identificador_seguro(pliego_id) if pliego_id else None
    top_k_acotado = max(1, min(int(top_k), 15))
    return responder_pregunta_rag(
        pregunta=pregunta,
        pliego_id=id_seguro,
        top_k=top_k_acotado,
    )


@mcp.tool()
def consultar_normativa_seguridad_epp(tarea: str) -> dict[str, Any]:
    """
    Consulta la normativa argentina de seguridad e higiene laboral (Ley 19.587,
    Decreto 911/96, Res. SRT 299/11) y devuelve los EPP mínimos exigidos para
    una tarea operativa (ej: 'poda en altura', 'obra menor', 'riesgo electrico',
    'trabajo en altura').
    """
    return consultar_normativa_epp_logica(tarea)


@mcp.tool()
def auditar_epp_imagen(
    ruta_imagen: str,
    epp_exigidos: list[str] | None = None,
    ruta_ficha_json: str | None = None,
    confianza: float = 0.25,
) -> dict[str, Any]:
    """
    Audita visualmente una fotografía de una cuadrilla operativa con YOLOv8,
    verificando si los trabajadores llevan puestos los EPP exigidos por el
    pliego o por normativa, y guarda la imagen anotada con bounding boxes.
    """
    objetivo = list(epp_exigidos or [])
    if ruta_ficha_json:
        ficha_segura = validar_ruta_segura(
            ruta=ruta_ficha_json,
            directorios_permitidos=DIRECTORIOS_SANDBOX_DEFAULT,
            extensiones_permitidas={".json"},
            debe_existir=True,
        )
        for item in extraer_epp_desde_ficha_json(ficha_segura):
            if item not in objetivo:
                objetivo.append(item)

    img_path = validar_ruta_segura(
        ruta=ruta_imagen,
        directorios_permitidos=DIRECTORIOS_SANDBOX_DEFAULT,
        extensiones_permitidas={".jpg", ".jpeg", ".png", ".webp", ".bmp"},
        debe_existir=True,
    )
    stem_seguro = normalizar_pliego_id(img_path.name)
    ruta_salida = f"data/salidas/{stem_seguro}_anotada.jpg"

    reporte = auditar_imagen_epp(
        ruta_imagen=img_path,
        epp_exigidos=objetivo,
        confianza=confianza,
        guardar_imagen_en=ruta_salida,
    )
    return reporte.model_dump()


@mcp.tool()
def listar_pliegos_indexados() -> list[str]:
    """Lista los identificadores (`pliego_id`) de todos los pliegos indexados en ChromaDB."""
    return listar_pliegos_en_chroma()


@mcp.tool()
def buscar_proveedores_b2b_ar(
    items: list[dict[str, Any]] | None = None,
    ruta_ficha_json: str | None = None,
    pliego_id: str | None = None,
    agrupar_por_rubro: bool = True,
    enriquecer_web: bool = True,
    max_proveedores_por_grupo: int = 8,
    exportar_excel: bool = True,
    ruta_salida_excel: str | None = None,
) -> dict[str, Any]:
    """
    Busca fabricantes, importadores, distribuidores oficiales y mayoristas B2B
    en toda Argentina (vía Serper.dev Web + Google Places + ranking Gemini) para
    los ítems/renglones de un pliego licitatorio.

    Por defecto agrupa los ítems por rubro comercial (`agrupar_por_rubro=True`)
    para priorizar proveedores integrales con cotización consolidada y fallback
    automático individual si la cobertura es menor al 70%.
    """
    ficha_obj: FichaLicitacion | None = None
    items_objetivo: list[ItemPliego] = []

    # Validación temprana (fail-fast) de rutas e identificadores antes de operar o llamar APIs
    ruta_ficha: Path | None = None
    if ruta_ficha_json:
        ruta_ficha = validar_ruta_segura(
            ruta=ruta_ficha_json,
            directorios_permitidos=DIRECTORIOS_SANDBOX_DEFAULT,
            extensiones_permitidas={".json"},
            debe_existir=True,
        )

    destino_xlsx_validado: Path | None = None
    if exportar_excel and ruta_salida_excel:
        destino_xlsx_validado = validar_ruta_segura(
            ruta=ruta_salida_excel,
            directorios_permitidos=DIRECTORIOS_SANDBOX_DEFAULT,
            extensiones_permitidas={".xlsx"},
            debe_existir=False,
        )

    id_prevalidado = sanitizar_identificador_seguro(pliego_id) if pliego_id else None

    if items:
        for idx, raw in enumerate(items, start=1):
            payload = dict(raw)
            payload.setdefault("item_id", f"Renglón {idx}")
            items_objetivo.append(ItemPliego.model_validate(payload))

    if ruta_ficha is not None:
        ficha_dict = json.loads(ruta_ficha.read_text(encoding="utf-8"))
        ficha_obj = FichaLicitacion.model_validate(ficha_dict)
        if not items_objetivo:
            items_objetivo = extraer_items_desde_ficha(ficha_obj)

    if not items_objetivo:
        raise ValueError(
            "Debés proveer al menos un ítem en `items` o una `ruta_ficha_json` con renglones/EPP."
        )

    if id_prevalidado:
        id_final = id_prevalidado
    elif ruta_ficha is not None:
        id_final = normalizar_pliego_id(ruta_ficha.stem.replace("ficha_", ""))
    else:
        id_final = "sourcing_manual"

    if agrupar_por_rubro:
        resultado = buscar_proveedores_b2b_consolidado_sync(
            items=items_objetivo,
            pliego_id=id_final,
            enriquecer_web=enriquecer_web,
            max_proveedores_por_rubro=max_proveedores_por_grupo,
        )
    else:
        resultado = buscar_proveedores_b2b_sync(
            items=items_objetivo,
            pliego_id=id_final,
            enriquecer_web=enriquecer_web,
            max_proveedores_por_item=max_proveedores_por_grupo,
        )

    if exportar_excel:
        destino_xlsx = (
            destino_xlsx_validado
            if destino_xlsx_validado is not None
            else Path(f"data/salidas/licitacion_{id_final}_sourcing_b2b.xlsx")
        )
        ruta_guardada = exportar_sourcing_excel(
            resultado=resultado,
            ruta_salida=destino_xlsx,
            ficha=ficha_obj,
        )
        resultado.ruta_excel = str(ruta_guardada)

    return resultado.model_dump()


if __name__ == "__main__":
    # Inicia el servidor MCP sobre transporte estándar stdio
    mcp.run()
