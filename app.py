"""
Interfaz Web de LicitIA-EPP en Streamlit (Hito 4).

Integra de forma visual todos los módulos del proyecto para pruebas y defensa:
- Pestaña 1: Ingesta Multimodal (PyMuPDF + Gemini Vision) y Ficha Estructurada (Pydantic).
- Pestaña 2: Chat RAG sobre pliegos indexados en ChromaDB con citas de página.
- Pestaña 3: Auditoría Visual de EPP con Ultralytics YOLOv8 cruzada contra el pliego.
- Pestaña 4: Panel de Arquitectura MCP (FastMCP) y Consulta de Normativa de Seguridad.

Ejecución:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.ingesta_pdf import extraer_paginas_pdf, guardar_extraccion_json
from src.mcp_server import (
    NORMATIVA_EPP_POR_TAREA,
    consultar_normativa_epp_logica,
    listar_pliegos_en_chroma,
)
from src.rag_pliegos import (
    extraer_ficha_licitacion,
    guardar_ficha_json,
    indexar_pliego,
    normalizar_pliego_id,
    responder_pregunta_rag,
)
from src.schemas.sourcing import (
    ItemPliego,
    PresupuestoEstimadoLicitacion,
    ProveedorB2B,
    ResultadoSourcingB2B,
)
from src.sourcing import (
    buscar_proveedores_b2b_consolidado_sync,
    buscar_proveedores_b2b_sync,
    enviar_cola_whatsapp,
    estimar_presupuesto_licitacion,
    exportar_sourcing_excel,
    extraer_items_desde_ficha,
    formatear_ars,
    generar_excel_bytes,
    recalcular_presupuesto,
)
from src.vision_epp import (
    auditar_imagen_epp,
    normalizar_etiqueta_epp,
    resolver_modelo_yolo,
)

load_dotenv()

st.set_page_config(
    page_title="LicitIA-EPP | Análisis de Pliegos y Auditoría Visual",
    page_icon="🦺",
    layout="wide",
)

# Directorios de trabajo
DIR_PLIEGOS = Path("data/pliegos")
DIR_IMAGENES = Path("data/imagenes_epp")
DIR_SALIDAS = Path("data/salidas")
for carpeta in (DIR_PLIEGOS, DIR_IMAGENES, DIR_SALIDAS):
    carpeta.mkdir(parents=True, exist_ok=True)

EPP_CATALOGO_UI = [
    "casco",
    "arnes",
    "guantes",
    "gafas de seguridad",
    "chaleco reflectivo",
    "calzado de seguridad",
    "proteccion auditiva",
]


# ==============================================================================
# BARRA LATERAL (Estado del sistema)
# ==============================================================================

with st.sidebar:
    st.title("🦺 LicitIA-EPP")
    st.caption("Prototipo TFG · Lic. en IA y Robótica")
    st.divider()

    st.subheader("Estado del sistema")
    api_ok = bool(
        os.getenv("GEMINI_API_KEY")
        and os.getenv("GEMINI_API_KEY") != "tu_api_key_de_google_ai_studio_aqui"
    )
    serper_ok = bool(
        os.getenv("SERPER_API_KEY")
        and os.getenv("SERPER_API_KEY") != "tu_api_key_de_serper_dev_aqui"
    )
    modelo_gemini = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    modelo_yolo, modo_yolo = resolver_modelo_yolo()

    st.write(f"**Gemini API:** {'✅ Configurada' if api_ok else '❌ Falta .env'}")
    st.write(f"**Serper.dev (B2B AR):** {'✅ Configurada' if serper_ok else '⚠️ Falta SERPER_API_KEY'}")
    st.write(f"**Modelo LLM/VLM:** `{modelo_gemini}`")
    if modo_yolo == "custom_epp":
        st.write(f"**YOLOv8:** ✅ Custom EPP (`{modelo_yolo}`)")
    else:
        st.write(f"**YOLOv8:** ⚠️ Base COCO (`{modelo_yolo}`)")
        st.caption(
            "Para detectar cascos/arneses/guantes, colocá tu modelo entrenado en `models/yolov8_epp.pt`."
        )

    pliegos_disponibles = listar_pliegos_en_chroma()
    st.write(f"**Pliegos en ChromaDB:** `{len(pliegos_disponibles)}`")

    if "epp_desde_pliego" in st.session_state and st.session_state["epp_desde_pliego"]:
        st.success(
            "EPP activos del pliego: " + ", ".join(st.session_state["epp_desde_pliego"])
        )


# ==============================================================================
# ENCABEZADO Y PESTAÑAS PRINCIPALES
# ==============================================================================

st.title("LicitIA-EPP: Análisis Multimodal de Pliegos y Auditoría Visual de EPP")
st.write(
    "Sistema modular con **PyMuPDF + Gemini Vision**, **ChromaDB + Pydantic**, "
    "**Ultralytics YOLOv8** y orquestación **FastMCP**."
)

tab_pliego, tab_rag, tab_vision, tab_mcp, tab_sourcing = st.tabs(
    [
        "📄 1. Pliego y Ficha",
        "💬 2. Chat RAG",
        "🦺 3. Auditoría Visual (YOLOv8)",
        "🔌 4. Normativa y MCP",
        "🏭 5. Sourcing B2B (AR)",
    ]
)


# ==============================================================================
# PESTAÑA 1: INGESTA MULTIMODAL + FICHA PYDANTIC
# ==============================================================================

with tab_pliego:
    st.header("Ingesta Multimodal y Extracción Estructurada")
    st.write(
        "Subí un pliego licitatorio en PDF (digital, escaneado o con anotaciones manuscritas). "
        "El sistema extrae cada página, indexa en ChromaDB y genera la ficha con citas verificables."
    )

    col_subir, col_existente = st.columns(2)

    with col_subir:
        archivo_pdf = st.file_uploader(
            "Subir nuevo PDF de licitación",
            type=["pdf"],
            key="uploader_pdf",
        )

    with col_existente:
        pdfs_locales = sorted(p.name for p in DIR_PLIEGOS.glob("*.pdf"))
        pdf_local_sel = st.selectbox(
            "O elegir un PDF ya guardado en data/pliegos/",
            options=["(Ninguno)"] + pdfs_locales,
        )

    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        forzar_vlm = st.checkbox(
            "Forzar Gemini Vision en todas las páginas (recomendado si hay manuscritos)",
            value=False,
        )
    with col_opt2:
        limitar_paginas = st.number_input(
            "Máximo de páginas a procesar (0 = todas)",
            min_value=0,
            max_value=500,
            value=0,
            step=1,
        )

    if st.button("🚀 Analizar e Indexar Pliego", type="primary"):
        ruta_pdf_objetivo: Path | None = None
        if archivo_pdf is not None:
            ruta_pdf_objetivo = DIR_PLIEGOS / archivo_pdf.name
            ruta_pdf_objetivo.write_bytes(archivo_pdf.getvalue())
        elif pdf_local_sel != "(Ninguno)":
            ruta_pdf_objetivo = DIR_PLIEGOS / pdf_local_sel

        if ruta_pdf_objetivo is None:
            st.warning("Primero subí un archivo PDF o elegí uno de la lista.")
        else:
            pliego_id = normalizar_pliego_id(ruta_pdf_objetivo.name)
            max_pags = int(limitar_paginas) if limitar_paginas > 0 else None

            try:
                with st.status(f"Procesando '{ruta_pdf_objetivo.name}'...", expanded=True) as status:
                    st.write("1/3 Extrayendo texto e imágenes con PyMuPDF / Gemini Vision...")
                    paginas = extraer_paginas_pdf(
                        ruta_pdf=ruta_pdf_objetivo,
                        forzar_multimodal=forzar_vlm,
                        max_paginas=max_pags,
                        on_progress=lambda msg: st.write(f"• {msg}"),
                        verbose=False,
                    )
                    guardar_extraccion_json(paginas, DIR_SALIDAS / f"{pliego_id}_paginas.json")

                    st.write("2/3 Indexando fragmentos con trazabilidad de página en ChromaDB...")
                    resumen_idx = indexar_pliego(paginas=paginas, pliego_id=pliego_id)

                    st.write("3/3 Extrayendo ficha estructurada con Pydantic...")
                    ficha = extraer_ficha_licitacion(paginas=paginas, pliego_id=pliego_id)
                    ruta_ficha = guardar_ficha_json(ficha, DIR_SALIDAS / f"ficha_{pliego_id}.json")

                    status.update(
                        label=f"Pliego '{pliego_id}' analizado ({resumen_idx['chunks_indexados']} chunks indexados).",
                        state="complete",
                    )

                st.session_state["ultima_ficha"] = ficha.model_dump()
                st.session_state["ultimo_pliego_id"] = pliego_id
                st.session_state["ultimas_paginas"] = paginas
                st.session_state["ruta_ultima_ficha"] = str(ruta_ficha)

                # Guardamos los EPP detectados en el pliego para precargar la Pestaña 3
                epp_pliego = []
                for e in ficha.exigencias_epp:
                    canon = normalizar_etiqueta_epp(e.elemento)
                    if canon not in epp_pliego:
                        epp_pliego.append(canon)
                st.session_state["epp_desde_pliego"] = epp_pliego

            except Exception as exc:
                st.error(f"Error al procesar el pliego: {exc}")

    # Visualización de la ficha estructurada
    if "ultima_ficha" in st.session_state:
        ficha_dict = st.session_state["ultima_ficha"]
        pliego_actual = st.session_state.get("ultimo_pliego_id", "pliego")

        st.divider()
        st.subheader(f"Ficha Estructurada — `{pliego_actual}`")

        c1, c2, c3 = st.columns(3)
        with c1:
            dato = ficha_dict["organismo_contratante"]
            st.metric("Organismo Contratante", dato["valor"])
            st.caption(f"Página: {dato['pagina']} · *\"{dato['cita_textual']}\"*")
        with c2:
            dato = ficha_dict["presupuesto_oficial"]
            st.metric("Presupuesto Oficial", dato["valor"])
            st.caption(f"Página: {dato['pagina']} · *\"{dato['cita_textual']}\"*")
        with c3:
            dato = ficha_dict["plazo_entrega_o_ejecucion"]
            st.metric("Plazo de Entrega / Ejecución", dato["valor"])
            st.caption(f"Página: {dato['pagina']} · *\"{dato['cita_textual']}\"*")

        st.markdown(
            f"**Objeto de contratación** *(Pág. {ficha_dict['objeto_contratacion']['pagina']})*: "
            f"{ficha_dict['objeto_contratacion']['valor']}"
        )
        st.markdown(
            f"**Mantenimiento de oferta** *(Pág. {ficha_dict['plazo_mantenimiento_oferta']['pagina']})*: "
            f"{ficha_dict['plazo_mantenimiento_oferta']['valor']}"
        )

        col_req, col_epp = st.columns(2)
        with col_req:
            st.subheader("Requisitos Excluyentes")
            if ficha_dict["requisitos_excluyentes"]:
                for req in ficha_dict["requisitos_excluyentes"]:
                    st.markdown(f"- **(Pág. {req['pagina']})** {req['descripcion']}")
                    if req.get("cita_textual"):
                        st.caption(f"Cita: *\"{req['cita_textual']}\"*")
            else:
                st.info("No se identificaron requisitos excluyentes explícitos.")

        with col_epp:
            st.subheader("Exigencias de EPP del Pliego")
            if ficha_dict["exigencias_epp"]:
                for epp in ficha_dict["exigencias_epp"]:
                    estado = "Obligatorio" if epp.get("obligatorio", True) else "Opcional"
                    st.markdown(
                        f"- 🦺 **{epp['elemento']}** ({estado} · **Pág. {epp['pagina']}**) — {epp['contexto_uso']}"
                    )
                    if epp.get("cita_textual"):
                        st.caption(f"Cita: *\"{epp['cita_textual']}\"*")
            else:
                st.info("Este pliego no exige EPP específicos.")

        if ficha_dict.get("items_o_renglones"):
            st.subheader("Ítems / Renglones Detectados para Sourcing B2B")
            for renglon in ficha_dict["items_o_renglones"]:
                pag_txt = f" · Pág. {renglon['pagina']}" if renglon.get("pagina") else ""
                st.markdown(
                    f"- **{renglon['item_id']}**: {renglon['descripcion']} "
                    f"(`{renglon.get('cantidad', 'A definir')} {renglon.get('unidad', 'unidad')}`{pag_txt})"
                )
                if renglon.get("especificaciones_tecnicas"):
                    st.caption(f"Especificaciones: {renglon['especificaciones_tecnicas']}")

        if ficha_dict.get("observaciones"):
            st.caption(f"**Observaciones:** {ficha_dict['observaciones']}")

        st.download_button(
            label="⬇️ Descargar Ficha JSON",
            data=json.dumps(ficha_dict, ensure_ascii=False, indent=2),
            file_name=f"ficha_{pliego_actual}.json",
            mime="application/json",
        )


# ==============================================================================
# PESTAÑA 2: CHAT RAG SOBRE PLIEGOS INDEXADOS
# ==============================================================================

with tab_rag:
    st.header("Consulta RAG con Trazabilidad de Página")
    pliegos_idx = listar_pliegos_en_chroma()

    if not pliegos_idx:
        st.info("Todavía no hay pliegos indexados en ChromaDB. Analizá un PDF en la Pestaña 1.")
    else:
        filtro_pliego = st.selectbox(
            "Pliego sobre el cual consultar",
            options=["(Todos los pliegos)"] + pliegos_idx,
        )
        top_k = st.slider("Cantidad de fragmentos a recuperar (top_k)", 2, 10, 5)

        pregunta_usuario = st.text_input(
            "Escribí tu pregunta sobre el pliego",
            placeholder="Ej: ¿Cuál es el plazo de entrega y qué requisitos hay para facturar?",
        )

        if st.button("🔎 Consultar RAG", type="primary") and pregunta_usuario.strip():
            pliego_param = None if filtro_pliego == "(Todos los pliegos)" else filtro_pliego
            try:
                with st.spinner("Buscando en ChromaDB y generando respuesta con citas..."):
                    res_rag = responder_pregunta_rag(
                        pregunta=pregunta_usuario,
                        pliego_id=pliego_param,
                        top_k=top_k,
                    )

                st.subheader("Respuesta")
                st.markdown(res_rag["respuesta"])

                with st.expander("Ver fragmentos fuente recuperados desde ChromaDB"):
                    for i, fuente in enumerate(res_rag["fuentes"], start=1):
                        st.markdown(
                            f"**#{i} · Pliego `{fuente['pliego_id']}` · Página {fuente['pagina']}** "
                            f"(distancia coseno: `{fuente['distancia']}`)"
                        )
                        st.text(fuente["texto"])
                        st.divider()
            except Exception as exc:
                st.error(f"Error en consulta RAG: {exc}")


# ==============================================================================
# PESTAÑA 3: AUDITORÍA VISUAL DE EPP CON YOLOv8
# ==============================================================================

with tab_vision:
    st.header("Auditoría Visual de EPP en Cuadrillas (YOLOv8)")
    st.write(
        "Subí una fotografía de operarios en campo y contrastá automáticamente las detecciones "
        "de **YOLOv8** contra los EPP exigidos por el pliego o por la normativa de la tarea."
    )

    col_img_up, col_img_loc = st.columns(2)
    with col_img_up:
        foto_subida = st.file_uploader(
            "Subir fotografía de cuadrilla (JPG / PNG)",
            type=["jpg", "jpeg", "png", "webp"],
            key="uploader_img",
        )
    with col_img_loc:
        imgs_locales = sorted(
            p.name
            for p in DIR_IMAGENES.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        img_local_sel = st.selectbox(
            "O elegir una imagen guardada en data/imagenes_epp/",
            options=["(Ninguna)"] + imgs_locales,
        )

    # Selección de fuente de EPP exigidos (pliego o perfil normativo)
    col_perfil, col_conf = st.columns([2, 1])
    with col_perfil:
        perfil_tarea = st.selectbox(
            "Cargar EPP exigidos desde:",
            options=[
                "Pliego analizado (si tiene EPP)",
                "Normativa: poda en altura",
                "Normativa: obra menor",
                "Normativa: riesgo electrico",
                "Normativa: trabajo en altura",
            ],
        )
    with col_conf:
        confianza_yolo = st.slider("Umbral de confianza YOLO", 0.10, 0.90, 0.25, 0.05)

    if perfil_tarea == "Pliego analizado (si tiene EPP)":
        epp_default = [
            e
            for e in st.session_state.get("epp_desde_pliego", ["casco", "arnes", "guantes"])
            if e in EPP_CATALOGO_UI
        ]
    else:
        nombre_tarea = perfil_tarea.replace("Normativa: ", "")
        epp_default = [
            e
            for e in NORMATIVA_EPP_POR_TAREA[nombre_tarea]["epp_obligatorios"]
            if e in EPP_CATALOGO_UI
        ]

    epp_seleccionados = st.multiselect(
        "EPP exigidos a verificar en la imagen",
        options=EPP_CATALOGO_UI,
        default=epp_default,
    )

    if st.button("🦺 Ejecutar Auditoría Visual", type="primary"):
        ruta_img_objetivo: Path | None = None
        if foto_subida is not None:
            ruta_img_objetivo = DIR_IMAGENES / foto_subida.name
            ruta_img_objetivo.write_bytes(foto_subida.getvalue())
        elif img_local_sel != "(Ninguna)":
            ruta_img_objetivo = DIR_IMAGENES / img_local_sel

        if ruta_img_objetivo is None:
            st.warning("Primero subí una fotografía o elegí una de la lista.")
        else:
            try:
                ruta_anotada = DIR_SALIDAS / f"{ruta_img_objetivo.stem}_anotada.jpg"
                with st.spinner("Ejecutando inferencia YOLOv8..."):
                    reporte = auditar_imagen_epp(
                        ruta_imagen=ruta_img_objetivo,
                        epp_exigidos=epp_seleccionados,
                        confianza=confianza_yolo,
                        guardar_imagen_en=ruta_anotada,
                    )

                # Semáforo principal
                if reporte.cumple_pliego:
                    st.success(f"✅ {reporte.resumen}")
                else:
                    st.error(f"🚨 {reporte.resumen}")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Personas detectadas", reporte.personas_detectadas)
                m2.metric("EPP exigidos", len(reporte.epp_exigidos))
                m3.metric("EPP faltantes", len(reporte.epp_faltantes))
                m4.metric("Nivel de riesgo", reporte.nivel_riesgo)

                col_orig, col_res = st.columns(2)
                with col_orig:
                    st.image(str(ruta_img_objetivo), caption="Imagen original", use_container_width=True)
                with col_res:
                    if reporte.imagen_anotada and Path(reporte.imagen_anotada).exists():
                        st.image(
                            reporte.imagen_anotada,
                            caption=f"Detecciones YOLOv8 ({reporte.modelo_usado})",
                            use_container_width=True,
                        )

                with st.expander("Ver detalle técnico JSON de detecciones"):
                    st.json(reporte.model_dump())

            except Exception as exc:
                st.error(f"Error al auditar imagen: {exc}")


# ==============================================================================
# PESTAÑA 4: NORMATIVA DE SEGURIDAD Y ORQUESTACIÓN MCP
# ==============================================================================

with tab_mcp:
    st.header("Normativa de Seguridad (Argentina) y Servidor MCP")

    st.subheader("Consulta de Normativa de EPP por Tarea")
    tarea_consulta = st.selectbox(
        "Seleccioná una tarea operativa",
        options=list(NORMATIVA_EPP_POR_TAREA.keys()),
    )
    info_norm = consultar_normativa_epp_logica(tarea_consulta)
    st.markdown("**Marco legal aplicable:**")
    for ley in info_norm["normativa_aplicable"]:
        st.markdown(f"- {ley}")
    st.markdown("**EPP obligatorios:** " + ", ".join(f"`{e}`" for e in info_norm["epp_obligatorios"]))
    st.info(info_norm["observaciones"])

    st.divider()
    st.subheader("Herramientas expuestas por el servidor FastMCP (`src/mcp_server.py`)")
    herramientas_mcp = [
        {
            "Tool MCP": "ingestar_y_analizar_pliego",
            "Módulo": "Hito 1 + Hito 2",
            "Descripción": "Extrae PDF (PyMuPDF/Gemini Vision), indexa en ChromaDB y devuelve FichaLicitacion.",
        },
        {
            "Tool MCP": "consultar_pliego_rag",
            "Módulo": "Hito 2",
            "Descripción": "Responde preguntas en lenguaje natural sobre pliegos citando página.",
        },
        {
            "Tool MCP": "consultar_normativa_seguridad_epp",
            "Módulo": "Hito 4",
            "Descripción": "Consulta Ley 19.587 / Decreto 911/96 / Res. SRT 299/11 por tarea operativa.",
        },
        {
            "Tool MCP": "auditar_epp_imagen",
            "Módulo": "Hito 3",
            "Descripción": "Ejecuta YOLOv8 sobre una foto de cuadrilla y cruza contra EPP exigidos.",
        },
        {
            "Tool MCP": "listar_pliegos_indexados",
            "Módulo": "Hito 2",
            "Descripción": "Lista los pliegos almacenados en la base vectorial local ChromaDB.",
        },
        {
            "Tool MCP": "buscar_proveedores_b2b_ar",
            "Módulo": "Hito 5 (Sourcing B2B)",
            "Descripción": "Busca fabricantes, importadores y mayoristas en Argentina (Serper Web/Places + Gemini) y exporta a Excel.",
        },
    ]
    st.table(herramientas_mcp)

    st.markdown("**Cómo iniciar el servidor MCP local (transporte `stdio`):**")
    st.code(".\\.venv\\Scripts\\python.exe src\\mcp_server.py", language="powershell")


# ==============================================================================
# PESTAÑA 5: SOURCING B2B EN ARGENTINA (CONSOLIDADO POR RUBRO + COLA WHATSAPP)
# ==============================================================================


def _render_tarjeta_proveedor_b2b(
    prov: ProveedorB2B,
    idx_prov: int,
    clave_unica: str,
    total_items_rubro: int,
    preseleccionar: bool,
    seleccionados_cola: list[ProveedorB2B],
) -> None:
    """Renderiza una tarjeta de proveedor B2B con checkbox para cola WhatsApp y borrador."""
    with st.container(border=True):
        c_chk, c_info, c_score, c_acciones = st.columns([0.35, 3.0, 1.0, 1.4])
        with c_chk:
            tiene_wa = bool(prov.link_whatsapp_directo)
            marcado = st.checkbox(
                "Sel",
                value=preseleccionar and tiene_wa,
                disabled=not tiene_wa,
                key=f"chk_wa_{clave_unica}",
                label_visibility="collapsed",
                help=(
                    "Incluir en la cola automática de WhatsApp"
                    if tiene_wa
                    else "Este proveedor no tiene teléfono móvil AR válido para WhatsApp"
                ),
            )
            if marcado and tiene_wa:
                seleccionados_cola.append(prov)

        with c_info:
            ubic = prov.provincia_ciudad or "Argentina (ubicación no especificada)"
            insignias = [f"`{prov.tipo_proveedor}`"]
            if prov.es_proveedor_integral:
                insignias.append("⭐ **Integral**")
            if prov.origen_busqueda == "Búsqueda Individual (Fallback)":
                insignias.append("`Fallback Individual`")

            st.markdown(
                f"**#{idx_prov} · {prov.razon_social_o_nombre}** · "
                + " · ".join(insignias)
                + f" · 📍 {ubic}"
            )
            if prov.items_cubiertos:
                cant_cub = min(len(prov.items_cubiertos), max(1, total_items_rubro))
                st.caption(
                    f"Cobertura de lote: **{prov.cobertura_lote_pct}%** "
                    f"({cant_cub}/{max(1, total_items_rubro)} ítems) · "
                    f"Incluye: {', '.join(prov.items_cubiertos)}"
                )
            st.write(prov.justificacion_match)

            detalles_contacto = []
            if prov.sitio_web:
                detalles_contacto.append(f"🌐 [{prov.sitio_web}]({prov.sitio_web})")
            else:
                detalles_contacto.append("🌐 *Sin sitio web (opera vía Maps/teléfono)*")
            if prov.contacto_telefono_whatsapp:
                detalles_contacto.append(f"📞 `{prov.contacto_telefono_whatsapp}`")
            if prov.contacto_email:
                detalles_contacto.append(f"✉️ `{prov.contacto_email}`")
            st.markdown(" &nbsp;|&nbsp; ".join(detalles_contacto))

        with c_score:
            st.metric("Cobertura", f"{prov.cobertura_lote_pct}%")
            st.caption(f"Match técnico: **{prov.nivel_coincidencia}/10**")

        with c_acciones:
            if prov.link_whatsapp_directo:
                st.link_button(
                    "💬 Enviar WhatsApp",
                    url=prov.link_whatsapp_directo,
                    use_container_width=True,
                )
            else:
                st.caption("Sin móvil AR para WhatsApp directo")
            if prov.sitio_web:
                st.link_button(
                    "🌐 Abrir Web",
                    url=prov.sitio_web,
                    use_container_width=True,
                )

        with st.expander("✉️ Ver / copiar borrador consolidado de pedido de cotización"):
            st.text_area(
                label="Borrador listo para enviar",
                value=prov.borrador_pedido_cotizacion,
                height=140,
                key=f"borrador_{clave_unica}",
                label_visibility="collapsed",
            )


with tab_sourcing:
    st.header("Sourcing B2B Consolidado por Rubro (Argentina) y Cola WhatsApp")
    st.write(
        "Agrupa automáticamente los renglones del pliego por **rubro comercial**, prioriza "
        "**proveedores integrales** que coticen el lote completo (con fallback individual si la "
        "cobertura es menor al 70%), exporta a Excel (`Proveedores_B2B`) y permite enviar "
        "los pedidos de cotización en **cola automática por WhatsApp Web** con pausas anti-bloqueo."
    )

    origen_items = st.radio(
        "Origen de los ítems a cotizar",
        options=[
            "Desde el pliego analizado (Pestaña 1)",
            "Carga manual de un ítem / renglón",
        ],
        horizontal=True,
    )

    items_disponibles: list[ItemPliego] = []
    pliego_id_sourcing = st.session_state.get("ultimo_pliego_id", "consulta_manual")

    if origen_items == "Desde el pliego analizado (Pestaña 1)":
        if "ultima_ficha" in st.session_state:
            items_disponibles = extraer_items_desde_ficha(st.session_state["ultima_ficha"])
            if not items_disponibles:
                st.warning("La ficha actual no contiene renglones ni EPP detectados. Probá con carga manual.")
        else:
            st.info(
                "Todavía no analizaste un pliego en la Pestaña 1. "
                "Podés analizar un PDF primero o cambiar a 'Carga manual de un ítem / renglón'."
            )
    else:
        col_m1, col_m2, col_m3 = st.columns([1, 2, 1])
        with col_m1:
            manual_id = st.text_input("ID del renglón", value="Renglón 1", key="sourcing_manual_id")
        with col_m2:
            manual_desc = st.text_input(
                "Producto / Insumo / EPP",
                placeholder="Ej: Botín de seguridad puntera de acero",
                key="sourcing_manual_desc",
            )
        with col_m3:
            manual_cant = st.text_input("Cantidad", value="50", key="sourcing_manual_cant")

        col_m4, col_m5 = st.columns([3, 1])
        with col_m4:
            manual_spec = st.text_area(
                "Especificaciones técnicas del pliego",
                placeholder="Ej: Norma IRAM 3610, suela bidensidad dieléctrica, cuero flor, talles 38 al 46",
                height=80,
                key="sourcing_manual_spec",
            )
        with col_m5:
            manual_unidad = st.text_input("Unidad", value="pares", key="sourcing_manual_unidad")

        if manual_desc.strip():
            items_disponibles = [
                ItemPliego(
                    item_id=manual_id.strip() or "Renglón 1",
                    descripcion=manual_desc.strip(),
                    especificaciones_tecnicas=manual_spec.strip(),
                    cantidad=manual_cant.strip() or "A definir",
                    unidad=manual_unidad.strip() or "unidades",
                )
            ]
            pliego_id_sourcing = "busqueda_manual"

    items_a_buscar: list[ItemPliego] = []
    if items_disponibles:
        if len(items_disponibles) > 1:
            etiquetas_map = {
                f"{it.item_id}: {it.descripcion} ({it.cantidad} {it.unidad})": it
                for it in items_disponibles
            }
            seleccionados = st.multiselect(
                "Seleccioná los ítems a buscar (por defecto lote completo)",
                options=list(etiquetas_map.keys()),
                default=list(etiquetas_map.keys()),
                key="sourcing_items_sel",
            )
            items_a_buscar = [etiquetas_map[et] for et in seleccionados]
        else:
            items_a_buscar = items_disponibles
            it0 = items_disponibles[0]
            st.caption(
                f"Ítem listo para buscar: **{it0.item_id}** — {it0.descripcion} "
                f"(`{it0.cantidad} {it0.unidad}`)"
            )

    col_cfg1, col_cfg2, col_cfg3, col_cfg4 = st.columns(4)
    with col_cfg1:
        modo_consolidado_ui = st.checkbox(
            "Agrupar por rubro comercial (cotización consolidada)",
            value=True,
            key="sourcing_modo_consolidado",
        )
    with col_cfg2:
        enriquecer_web_ui = st.checkbox(
            "Enriquecer contactos visitando web /contacto (timeout 5s)",
            value=True,
            key="sourcing_enriquecer_web",
        )
    with col_cfg3:
        incluir_precios_ui = st.checkbox(
            "Estimar precios de mercado (ARS) junto al sourcing",
            value=False,
            key="sourcing_incluir_precios",
        )
    with col_cfg4:
        max_prov_ui = st.slider(
            "Máx. proveedores B2B por rubro/ítem",
            min_value=3,
            max_value=12,
            value=6,
            key="sourcing_max_prov",
        )

    col_btn_sourcing, col_btn_precio = st.columns(2)
    with col_btn_sourcing:
        click_buscar_b2b = st.button(
            "🔍 Buscar Proveedores B2B",
            type="primary",
            disabled=not bool(items_a_buscar),
            key="btn_buscar_proveedores_b2b",
            use_container_width=True,
        )
    with col_btn_precio:
        click_estimar_precios = st.button(
            "💰 Estimar Precio Aproximado del Pliego",
            disabled=not bool(items_a_buscar),
            key="btn_estimar_precios_pliego",
            use_container_width=True,
        )

    ficha_para_excel = (
        st.session_state.get("ultima_ficha")
        if origen_items == "Desde el pliego analizado (Pestaña 1)"
        else None
    )

    if click_buscar_b2b:
        try:
            with st.status("Ejecutando Sourcing B2B en Argentina...", expanded=True) as status:
                if modo_consolidado_ui:
                    resultado_sourcing = buscar_proveedores_b2b_consolidado_sync(
                        items=items_a_buscar,
                        pliego_id=pliego_id_sourcing,
                        enriquecer_web=enriquecer_web_ui,
                        max_proveedores_por_rubro=max_prov_ui,
                        on_progress=lambda msg: st.write(f"• {msg}"),
                    )
                else:
                    resultado_sourcing = buscar_proveedores_b2b_sync(
                        items=items_a_buscar,
                        pliego_id=pliego_id_sourcing,
                        enriquecer_web=enriquecer_web_ui,
                        max_proveedores_por_item=max_prov_ui,
                        on_progress=lambda msg: st.write(f"• {msg}"),
                    )

                presupuesto_generado: PresupuestoEstimadoLicitacion | None = None
                if incluir_precios_ui:
                    st.write("• Estimando precios aproximados de mercado en ARS...")
                    presupuesto_generado = estimar_presupuesto_licitacion(
                        items=items_a_buscar,
                        margen_pct=25.0,
                        flete_ars=0.0,
                        auto_estimar_flete=True,
                        on_progress=lambda msg: st.write(f"• {msg}"),
                    )
                    st.session_state["ultimo_presupuesto_estimado"] = presupuesto_generado.model_dump()
                    st.session_state["presupuesto_margen_ui"] = float(presupuesto_generado.margen_sugerido_pct)
                    st.session_state["presupuesto_flete_ui"] = float(presupuesto_generado.flete_estimado_ars)
                    st.session_state["ultimo_sourcing_pliego_id"] = pliego_id_sourcing
                elif "ultimo_presupuesto_estimado" in st.session_state:
                    presupuesto_generado = PresupuestoEstimadoLicitacion.model_validate(
                        st.session_state["ultimo_presupuesto_estimado"]
                    )

                ruta_xlsx = DIR_SALIDAS / f"licitacion_{pliego_id_sourcing}_sourcing_b2b.xlsx"
                exportar_sourcing_excel(
                    resultado=resultado_sourcing,
                    ruta_salida=ruta_xlsx,
                    ficha=ficha_para_excel,
                    presupuesto=presupuesto_generado,
                )
                resultado_sourcing.ruta_excel = str(ruta_xlsx)
                status.update(
                    label=(
                        f"Sourcing completado: {resultado_sourcing.total_proveedores} "
                        f"proveedores B2B encontrados."
                    ),
                    state="complete",
                )

            # Persistimos en session_state para evitar re-ejecuciones y consumo de créditos
            st.session_state["ultimo_sourcing_b2b"] = resultado_sourcing.model_dump()
            st.session_state["ultimo_sourcing_pliego_id"] = pliego_id_sourcing
            st.session_state.pop("ultimo_log_whatsapp", None)
        except Exception as exc:
            st.error(f"Error en Sourcing B2B: {exc}")

    if click_estimar_precios:
        try:
            with st.status("Estimando precios de mercado en Argentina (ARS)...", expanded=True) as status_p:
                presupuesto_est = estimar_presupuesto_licitacion(
                    items=items_a_buscar,
                    margen_pct=25.0,
                    flete_ars=0.0,
                    auto_estimar_flete=True,
                    on_progress=lambda msg: st.write(f"• {msg}"),
                )
                res_actual = (
                    ResultadoSourcingB2B.model_validate(st.session_state["ultimo_sourcing_b2b"])
                    if "ultimo_sourcing_b2b" in st.session_state
                    else None
                )
                ruta_xlsx = DIR_SALIDAS / f"licitacion_{pliego_id_sourcing}_sourcing_b2b.xlsx"
                exportar_sourcing_excel(
                    resultado=res_actual,
                    ruta_salida=ruta_xlsx,
                    ficha=ficha_para_excel,
                    presupuesto=presupuesto_est,
                )
                status_p.update(
                    label=(
                        f"Estimación lista: oferta sugerida "
                        f"{formatear_ars(presupuesto_est.precio_oferta_sugerido_total)}"
                    ),
                    state="complete",
                )

            st.session_state["ultimo_presupuesto_estimado"] = presupuesto_est.model_dump()
            st.session_state["presupuesto_margen_ui"] = float(presupuesto_est.margen_sugerido_pct)
            st.session_state["presupuesto_flete_ui"] = float(presupuesto_est.flete_estimado_ars)
            st.session_state["ultimo_sourcing_pliego_id"] = pliego_id_sourcing
        except Exception as exc:
            st.error(f"Error al estimar precios de mercado: {exc}")

    # ==========================================================================
    # BLOQUE DE ESTIMACIÓN DE PRECIOS Y PRESUPUESTO TOTAL (EN VIVO SIN CRÉDITOS)
    # ==========================================================================
    presupuesto_vivo: PresupuestoEstimadoLicitacion | None = None
    if "ultimo_presupuesto_estimado" in st.session_state:
        pres_base = PresupuestoEstimadoLicitacion.model_validate(
            st.session_state["ultimo_presupuesto_estimado"]
        )
        pliego_pres = st.session_state.get("ultimo_sourcing_pliego_id", pliego_id_sourcing)

        st.divider()
        st.subheader("💰 Estimación Aproximada de Precios de Mercado y Presupuesto Total (ARS)")
        st.caption(
            "Ajustá el **% de margen** y el **flete a San Juan** en tiempo real para recalcular "
            "la oferta sin volver a consultar Serper ni consumir créditos."
        )

        col_aj1, col_aj2 = st.columns(2)
        with col_aj1:
            margen_vivo = st.slider(
                "Margen comercial sugerido (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(st.session_state.get("presupuesto_margen_ui", pres_base.margen_sugerido_pct)),
                step=1.0,
                key="presupuesto_margen_ui",
            )
        with col_aj2:
            flete_vivo = st.number_input(
                "Flete + estructura estimada a San Juan (ARS)",
                min_value=0.0,
                value=float(st.session_state.get("presupuesto_flete_ui", pres_base.flete_estimado_ars)),
                step=5000.0,
                key="presupuesto_flete_ui",
            )

        presupuesto_vivo = recalcular_presupuesto(
            pres_base,
            margen_pct=float(margen_vivo),
            flete_ars=float(flete_vivo),
        )

        m_costo, m_flete, m_oferta = st.columns(3)
        m_costo.metric(
            "Costo Tope Minorista (Total)",
            formatear_ars(presupuesto_vivo.total_costo_mayorista_est),
        )
        m_flete.metric(
            "Flete + Estructura Estimada",
            formatear_ars(presupuesto_vivo.flete_estimado_ars),
        )
        m_oferta.metric(
            f"Precio Oferta Sugerido (+{presupuesto_vivo.margen_sugerido_pct:.0f}%)",
            formatear_ars(presupuesto_vivo.precio_oferta_sugerido_total),
        )

        filas_precios = [
            {
                "Ítem": it.item_id,
                "Descripción": it.descripcion,
                "Cantidad": it.cantidad,
                "Precio Unit. Tope Minorista": formatear_ars(it.precio_unitario_mayorista_est),
                "Subtotal Tope Minorista": formatear_ars(it.subtotal_mayorista_est),
                "Rango Min-Max Unit.": it.rango_min_max_unitario,
                "Confianza": it.nivel_confianza,
                "Nota de Cálculo": it.nota_calculo,
            }
            for it in presupuesto_vivo.items_estimados
        ]
        st.dataframe(filas_precios, use_container_width=True, hide_index=True)

        # Si todavía no se ejecutó el Sourcing B2B, ofrecemos descarga directa del Excel con fórmulas
        if "ultimo_sourcing_b2b" not in st.session_state:
            excel_solo_pres = generar_excel_bytes(
                resultado=None,
                ficha=ficha_para_excel,
                presupuesto=presupuesto_vivo,
            )
            st.download_button(
                label="📥 Descargar Excel (Presupuesto_Estimado con fórmulas)",
                data=excel_solo_pres,
                file_name=f"presupuesto_estimado_{pliego_pres}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="dl_excel_solo_presupuesto",
            )

    # Renderizado persistente desde st.session_state (sin consumir créditos en re-renders)
    if "ultimo_sourcing_b2b" in st.session_state:
        res_cache = ResultadoSourcingB2B.model_validate(st.session_state["ultimo_sourcing_b2b"])
        pliego_cache = st.session_state.get("ultimo_sourcing_pliego_id", res_cache.pliego_id)

        st.divider()
        col_res_hdr, col_res_dl = st.columns([3, 1])
        with col_res_hdr:
            st.subheader(
                f"Resultados de Sourcing B2B — `{pliego_cache}` "
                f"({res_cache.total_proveedores} proveedores)"
            )
        with col_res_dl:
            excel_bytes = generar_excel_bytes(
                resultado=res_cache,
                ficha=ficha_para_excel,
                presupuesto=presupuesto_vivo,
            )
            st.download_button(
                label=(
                    "📥 Descargar Excel (Proveedores + Presupuesto)"
                    if presupuesto_vivo is not None
                    else "📥 Descargar Excel (Proveedores_B2B)"
                ),
                data=excel_bytes,
                file_name=f"proveedores_b2b_{pliego_cache}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="dl_excel_sourcing_b2b",
            )

        proveedores_seleccionados_wa: list[ProveedorB2B] = []

        # --- Vista consolidada por Rubro ---
        if res_cache.resultados_por_rubro:
            for idx_rubro, res_rubro in enumerate(res_cache.resultados_por_rubro):
                grupo = res_rubro.grupo
                n_items = len(grupo.items)
                max_cob = max((p.cobertura_lote_pct for p in res_rubro.proveedores), default=0)
                n_integrales = sum(1 for p in res_rubro.proveedores if p.es_proveedor_integral)

                with st.expander(
                    f"🏭 Rubro: {grupo.nombre_rubro} · {n_items} ítem(s) · "
                    f"{len(res_rubro.proveedores)} proveedor(es) ({n_integrales} integrales · "
                    f"máx. cobertura {max_cob}%)",
                    expanded=True,
                ):
                    st.markdown(
                        "**Ítems incluidos en este rubro:** "
                        + " | ".join(
                            f"`{it.item_id}` {it.descripcion} ({it.cantidad} {it.unidad})"
                            for it in grupo.items
                        )
                    )
                    with st.expander(
                        f"Ver queries consolidadas ({res_rubro.candidatos_analizados} candidatos deduplicados)"
                    ):
                        st.write("**Queries Web consolidadas (AR):**", grupo.queries_web_consolidadas)
                        st.write("**Queries Google Maps/Places:**", grupo.queries_maps_consolidadas)
                        for adv in res_rubro.advertencias:
                            st.warning(adv)

                    if not res_rubro.proveedores:
                        st.info("No se encontraron proveedores consolidados para este rubro.")
                    else:
                        for idx_prov, prov in enumerate(res_rubro.proveedores, start=1):
                            # Preseleccionamos los top 3 proveedores integrales del rubro con WhatsApp
                            pre_sel = prov.es_proveedor_integral and idx_prov <= 3
                            _render_tarjeta_proveedor_b2b(
                                prov=prov,
                                idx_prov=idx_prov,
                                clave_unica=f"r{idx_rubro}_p{idx_prov}",
                                total_items_rubro=n_items,
                                preseleccionar=pre_sel,
                                seleccionados_cola=proveedores_seleccionados_wa,
                            )

                    # Bloque de Fallback Individual si la cobertura consolidada fue < 70%
                    if res_rubro.hubo_fallback_individual and res_rubro.resultados_fallback:
                        st.warning(
                            "Se activó **Búsqueda Individual (Fallback)** para ítems con cobertura "
                            "menor al 70%: " + ", ".join(res_rubro.items_en_fallback)
                        )
                        for idx_fb, res_fb in enumerate(res_rubro.resultados_fallback):
                            st.markdown(
                                f"#### 🔎 Fallback Individual: `{res_fb.item.item_id}` — "
                                f"{res_fb.item.descripcion}"
                            )
                            for idx_fp, prov_fb in enumerate(res_fb.proveedores, start=1):
                                _render_tarjeta_proveedor_b2b(
                                    prov=prov_fb,
                                    idx_prov=idx_fp,
                                    clave_unica=f"r{idx_rubro}_fb{idx_fb}_p{idx_fp}",
                                    total_items_rubro=1,
                                    preseleccionar=(idx_fp == 1),
                                    seleccionados_cola=proveedores_seleccionados_wa,
                                )

        # --- Vista clásica por Ítem (compatibilidad) ---
        if res_cache.resultados_por_item:
            for idx_item, res_item in enumerate(res_cache.resultados_por_item):
                st.markdown(
                    f"### 📦 {res_item.item.item_id} — {res_item.item.descripcion} "
                    f"(`{res_item.item.cantidad} {res_item.item.unidad}`)"
                )
                with st.expander(
                    f"Ver queries generadas ({res_item.candidatos_analizados} candidatos deduplicados)"
                ):
                    st.write("**Queries Web (AR):**", res_item.queries.queries_web)
                    st.write("**Queries Google Maps/Places:**", res_item.queries.queries_maps)
                    for adv in res_item.advertencias:
                        st.warning(adv)

                if not res_item.proveedores:
                    st.info("No se encontraron proveedores B2B calificados para este ítem.")
                    continue

                for idx_prov, prov in enumerate(res_item.proveedores, start=1):
                    _render_tarjeta_proveedor_b2b(
                        prov=prov,
                        idx_prov=idx_prov,
                        clave_unica=f"i{idx_item}_p{idx_prov}",
                        total_items_rubro=1,
                        preseleccionar=(idx_prov <= 2),
                        seleccionados_cola=proveedores_seleccionados_wa,
                    )

        # --- Panel de Cola Automática de WhatsApp (Playwright + Anti-bloqueo) ---
        st.divider()
        st.subheader("📲 Cola de Envío Automático por WhatsApp Web (Playwright)")
        st.caption(
            "Usa sesión persistente en `.whatsapp_session/` (si es la primera vez, el código QR "
            "aparecerá aquí mismo para escanearlo desde WhatsApp en tu celular). Requiere haber "
            "ejecutado una vez: `playwright install chromium`."
        )

        col_wa1, col_wa2, col_wa3 = st.columns([1.2, 1.2, 2.0])
        with col_wa1:
            delay_min_ui = st.number_input(
                "Pausa mínima anti-ban (seg)",
                min_value=3,
                max_value=60,
                value=8,
                step=1,
                key="wa_delay_min",
            )
        with col_wa2:
            delay_max_ui = st.number_input(
                "Pausa máxima anti-ban (seg)",
                min_value=int(delay_min_ui),
                max_value=120,
                value=max(16, int(delay_min_ui)),
                step=1,
                key="wa_delay_max",
            )
        with col_wa3:
            st.write(f"**Proveedores seleccionados en cola:** `{len(proveedores_seleccionados_wa)}`")
            disparar_cola = st.button(
                "🚀 Enviar WhatsApp automáticamente a seleccionados",
                type="primary",
                disabled=not bool(proveedores_seleccionados_wa),
                key="btn_enviar_cola_whatsapp",
                use_container_width=True,
            )

        if disparar_cola:
            barra_progreso = st.progress(0.0, text="Preparando cola de envíos por WhatsApp Web...")
            estado_vivo = st.empty()
            qr_vivo = st.empty()
            tabla_viva = st.empty()
            filas_log: list[dict[str, Any]] = []

            def _on_progress_wa(msg: str) -> None:
                estado_vivo.info(msg)

            def _on_qr_wa(qr_png: bytes | None) -> None:
                if not qr_png:
                    qr_vivo.empty()
                    return
                ancho_display = 340
                if len(qr_png) >= 24 and qr_png[:8] == b"\x89PNG\r\n\x1a\n":
                    img_w, _ = struct.unpack(">II", qr_png[16:24])
                    ancho_display = 320 if img_w <= 500 else 720
                qr_vivo.image(
                    qr_png,
                    caption=(
                        "Escaneá este código QR desde WhatsApp en tu celular "
                        "(Dispositivos vinculados → Vincular un dispositivo). "
                        "Se actualiza automáticamente cada 3 segundos."
                    ),
                    width=ancho_display,
                )

            def _on_registro_wa(reg: Any, idx_actual: int, total_cola: int) -> None:
                filas_log.append(
                    {
                        "Hora": reg.timestamp,
                        "Proveedor": reg.razon_social_o_nombre,
                        "Rubro": reg.rubro_relacionado,
                        "Teléfono": reg.telefono_normalizado or reg.telefono_original or "—",
                        "Estado": reg.estado,
                        "Detalle": reg.detalle,
                    }
                )
                barra_progreso.progress(
                    idx_actual / max(1, total_cola),
                    text=f"Procesado {idx_actual}/{total_cola}: {reg.razon_social_o_nombre} ({reg.estado})",
                )
                tabla_viva.table(filas_log)

            try:
                registros = enviar_cola_whatsapp(
                    destinatarios=proveedores_seleccionados_wa,
                    delay_min=int(delay_min_ui),
                    delay_max=int(delay_max_ui),
                    on_progress=_on_progress_wa,
                    on_registro=_on_registro_wa,
                    on_qr=_on_qr_wa,
                )
                qr_vivo.empty()
                st.session_state["ultimo_log_whatsapp"] = [
                    {
                        "Hora": r.timestamp,
                        "Proveedor": r.razon_social_o_nombre,
                        "Rubro": r.rubro_relacionado,
                        "Teléfono": r.telefono_normalizado or r.telefono_original or "—",
                        "Estado": r.estado,
                        "Detalle": r.detalle,
                    }
                    for r in registros
                ]
                enviados_ok = sum(1 for r in registros if r.estado == "Enviado")
                estado_vivo.success(
                    f"Cola finalizada: {enviados_ok}/{len(registros)} mensaje(s) enviado(s)."
                )
            except Exception as exc:
                qr_vivo.empty()
                estado_vivo.error(f"Error en cola de WhatsApp: {exc}")

        if "ultimo_log_whatsapp" in st.session_state and st.session_state["ultimo_log_whatsapp"]:
            st.markdown("**Último registro de envíos por WhatsApp:**")
            st.table(st.session_state["ultimo_log_whatsapp"])
