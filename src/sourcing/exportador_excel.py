"""
Exportador a Excel (`.xlsx`) para LicitIA-EPP con pestaña `"Proveedores_B2B"`.

Características:
- Si se entrega una ruta a un `.xlsx` existente, agrega o actualiza únicamente
  la pestaña `"Proveedores_B2B"` preservando el resto de las hojas.
- Si se crea un archivo nuevo y se provee `ficha`, genera además `"Resumen_Pliego"`
  y `"Renglones"`.
- Formatea encabezados, congela la fila superior, activa autofiltro, ajusta
  anchos de columna y configura hipervínculos clicables para Sitio Web,
  WhatsApp Directo (`wa.me` con mensaje precargado) y Email (`mailto:`).
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from src.rag_pliegos import FichaLicitacion
from src.schemas.sourcing import (
    PresupuestoEstimadoLicitacion,
    ProveedorB2B,
    ResultadoSourcingB2B,
)

NOMBRE_HOJA_PROVEEDORES = "Proveedores_B2B"
NOMBRE_HOJA_PRESUPUESTO = "Presupuesto_Estimado"

# Paleta sobria para reportes técnicos/comerciales
FILL_HEADER = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
FONT_HEADER = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
FONT_LINK = Font(name="Calibri", size=10, color="0563C1", underline="single")
FONT_WA_LINK = Font(name="Calibri", size=10, bold=True, color="128C7E", underline="single")
FONT_NORMAL = Font(name="Calibri", size=10, color="1F2937")
FONT_BOLD = Font(name="Calibri", size=10, bold=True, color="111827")

FILL_SCORE_ALTO = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
FILL_SCORE_MEDIO = PatternFill(start_color="FEF9C3", end_color="FEF9C3", fill_type="solid")
FILL_SCORE_BAJO = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
FILL_ZEBRA = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
FILL_EDITABLE = PatternFill(start_color="FEFCE8", end_color="FEFCE8", fill_type="solid")
FILL_TOTAL = PatternFill(start_color="DBEAFE", end_color="DBEAFE", fill_type="solid")

FORMATO_ARS = '"$" #,##0'
FORMATO_PCT = "0.0%"
FORMATO_CANT = "#,##0.##"

COLUMNAS_PRESUPUESTO = [
    ("Ítem ID", 16),
    ("Descripción", 36),
    ("Cantidad", 14),
    ("Precio Unit. Minorista Ref. (ARS)", 24),
    ("Precio Unit. Tope Minorista / Real (ARS)", 28),
    ("Subtotal Tope (ARS)", 24),
    ("Rango Unitario Ref.", 24),
    ("Confianza", 14),
    ("Nota de Cálculo y Fuentes", 52),
]

BORDE_SUAVE = Border(
    left=Side(style="thin", color="E2E8F0"),
    right=Side(style="thin", color="E2E8F0"),
    top=Side(style="thin", color="E2E8F0"),
    bottom=Side(style="thin", color="E2E8F0"),
)

COLUMNAS_PROVEEDORES = [
    ("Rubro", 26),
    ("Cobertura (%)", 15),
    ("Ítems Incluidos en el Pedido", 34),
    ("Origen Búsqueda", 24),
    ("Razón Social / Nombre", 28),
    ("Tipo Proveedor", 20),
    ("Provincia / Ciudad", 24),
    ("Sitio Web", 32),
    ("Teléfono / WhatsApp", 22),
    ("WhatsApp Directo", 20),
    ("Email Comercial", 28),
    ("Coincidencia (1-10)", 18),
    ("Justificación Match", 42),
    ("Borrador Pedido Cotización", 56),
]


def _estilizar_encabezado(ws: Worksheet, columnas: list[tuple[str, int]]) -> None:
    """Escribe y estiliza la fila 1 de encabezados."""
    for col_idx, (titulo, ancho) in enumerate(columnas, start=1):
        celda = ws.cell(row=1, column=col_idx, value=titulo)
        celda.font = FONT_HEADER
        celda.fill = FILL_HEADER
        celda.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        celda.border = BORDE_SUAVE
        ws.column_dimensions[get_column_letter(col_idx)].width = ancho
    ws.row_dimensions[1].height = 28
    ws.freeze_panes = "A2"


def _escribir_hoja_resumen(ws: Worksheet, ficha: FichaLicitacion) -> None:
    """Completa la hoja `Resumen_Pliego` con los datos principales de la licitación."""
    _estilizar_encabezado(
        ws,
        [("Campo", 30), ("Valor", 55), ("Página", 12), ("Cita Textual", 60)],
    )
    filas = [
        ("Organismo Contratante", ficha.organismo_contratante),
        ("Objeto de Contratación", ficha.objeto_contratacion),
        ("Presupuesto Oficial", ficha.presupuesto_oficial),
        ("Plazo de Entrega / Ejecución", ficha.plazo_entrega_o_ejecucion),
        ("Mantenimiento de Oferta", ficha.plazo_mantenimiento_oferta),
    ]
    for fila_idx, (etiqueta, dato) in enumerate(filas, start=2):
        ws.cell(row=fila_idx, column=1, value=etiqueta).font = FONT_BOLD
        ws.cell(row=fila_idx, column=2, value=dato.valor).font = FONT_NORMAL
        ws.cell(row=fila_idx, column=3, value=dato.pagina).font = FONT_NORMAL
        ws.cell(row=fila_idx, column=4, value=dato.cita_textual).font = FONT_NORMAL
        for col in range(1, 5):
            celda = ws.cell(row=fila_idx, column=col)
            celda.alignment = Alignment(vertical="top", wrap_text=True)
            celda.border = BORDE_SUAVE

    if ficha.items_o_renglones:
        fila_ini = len(filas) + 3
        ws.cell(row=fila_ini, column=1, value="Renglones Detectados").font = FONT_BOLD
        for idx, item in enumerate(ficha.items_o_renglones, start=1):
            r = fila_ini + idx
            ws.cell(row=r, column=1, value=item.item_id).font = FONT_BOLD
            ws.cell(
                row=r,
                column=2,
                value=f"{item.descripcion} ({item.cantidad} {item.unidad})",
            ).font = FONT_NORMAL
            ws.cell(row=r, column=3, value=item.pagina).font = FONT_NORMAL
            ws.cell(row=r, column=4, value=item.especificaciones_tecnicas).font = FONT_NORMAL
            for col in range(1, 5):
                ws.cell(row=r, column=col).alignment = Alignment(vertical="top", wrap_text=True)
                ws.cell(row=r, column=col).border = BORDE_SUAVE


def _extraer_lista_proveedores(
    resultado: ResultadoSourcingB2B | list[ProveedorB2B],
) -> list[tuple[str, ProveedorB2B]]:
    """Normaliza la entrada (por rubro o por ítem) a pares `(rubro_o_item, ProveedorB2B)`."""
    if isinstance(resultado, ResultadoSourcingB2B):
        pares: list[tuple[str, ProveedorB2B]] = []
        if resultado.resultados_por_rubro:
            for res_rubro in resultado.resultados_por_rubro:
                nombre_rubro = res_rubro.grupo.nombre_rubro
                for prov in res_rubro.proveedores:
                    pares.append((nombre_rubro, prov))
                for fb_item in res_rubro.resultados_fallback:
                    for prov in fb_item.proveedores:
                        pares.append((nombre_rubro, prov))
        if resultado.resultados_por_item:
            for res_item in resultado.resultados_por_item:
                etiqueta = f"{res_item.item.item_id} - {res_item.item.descripcion}"
                for prov in res_item.proveedores:
                    pares.append((prov.rubro_relacionado or etiqueta, prov))
        return pares
    return [(prov.rubro_relacionado or prov.item_relacionado, prov) for prov in resultado]


def _escribir_hoja_proveedores(
    ws: Worksheet,
    pares_proveedores: list[tuple[str, ProveedorB2B]],
) -> None:
    """Completa y formatea la pestaña `Proveedores_B2B`."""
    _estilizar_encabezado(ws, COLUMNAS_PROVEEDORES)

    for fila_idx, (etiqueta_rubro, prov) in enumerate(pares_proveedores, start=2):
        es_par = fila_idx % 2 == 0

        items_texto = (
            ", ".join(prov.items_cubiertos)
            if prov.items_cubiertos
            else prov.item_relacionado
        )

        c_rubro = ws.cell(row=fila_idx, column=1, value=prov.rubro_relacionado or etiqueta_rubro)
        c_cob = ws.cell(row=fila_idx, column=2, value=f"{int(prov.cobertura_lote_pct)}%")
        c_items = ws.cell(row=fila_idx, column=3, value=items_texto)
        c_origen = ws.cell(row=fila_idx, column=4, value=prov.origen_busqueda)
        c_nombre = ws.cell(row=fila_idx, column=5, value=prov.razon_social_o_nombre)
        c_tipo = ws.cell(row=fila_idx, column=6, value=prov.tipo_proveedor)
        c_ubic = ws.cell(row=fila_idx, column=7, value=prov.provincia_ciudad or "No especificada")

        # Sitio web clicable (o etiqueta explícita si opera solo por Maps/teléfono)
        if prov.sitio_web:
            c_web = ws.cell(row=fila_idx, column=8, value=prov.sitio_web)
            c_web.hyperlink = prov.sitio_web
            c_web.font = FONT_LINK
        else:
            c_web = ws.cell(row=fila_idx, column=8, value="Sin sitio web (Maps/Tel)")
            c_web.font = FONT_NORMAL

        c_tel = ws.cell(
            row=fila_idx,
            column=9,
            value=prov.contacto_telefono_whatsapp or "No disponible",
        )

        # Enlace directo a WhatsApp (wa.me con mensaje precargado)
        if prov.link_whatsapp_directo:
            c_wa = ws.cell(row=fila_idx, column=10, value="💬 Enviar WhatsApp")
            c_wa.hyperlink = prov.link_whatsapp_directo
            c_wa.font = FONT_WA_LINK
        else:
            c_wa = ws.cell(row=fila_idx, column=10, value="—")
            c_wa.font = FONT_NORMAL

        # Email clicable mailto:
        if prov.contacto_email:
            c_email = ws.cell(row=fila_idx, column=11, value=prov.contacto_email)
            c_email.hyperlink = f"mailto:{prov.contacto_email}"
            c_email.font = FONT_LINK
        else:
            c_email = ws.cell(row=fila_idx, column=11, value="No disponible")
            c_email.font = FONT_NORMAL

        c_score = ws.cell(row=fila_idx, column=12, value=int(prov.nivel_coincidencia))
        c_just = ws.cell(row=fila_idx, column=13, value=prov.justificacion_match)
        c_borrador = ws.cell(row=fila_idx, column=14, value=prov.borrador_pedido_cotizacion)

        for celda in (c_rubro, c_items, c_origen, c_tipo, c_ubic, c_tel, c_just, c_borrador):
            celda.font = FONT_NORMAL
        c_nombre.font = FONT_BOLD
        c_cob.font = FONT_BOLD
        c_score.font = FONT_BOLD

        for col_idx in range(1, len(COLUMNAS_PROVEEDORES) + 1):
            celda = ws.cell(row=fila_idx, column=col_idx)
            celda.border = BORDE_SUAVE
            celda.alignment = Alignment(vertical="top", wrap_text=True)
            if not es_par:
                celda.fill = FILL_ZEBRA

        c_cob.alignment = Alignment(horizontal="center", vertical="top")
        c_origen.alignment = Alignment(horizontal="center", vertical="top", wrap_text=True)
        c_tipo.alignment = Alignment(horizontal="center", vertical="top", wrap_text=True)
        c_wa.alignment = Alignment(horizontal="center", vertical="top", wrap_text=True)
        c_score.alignment = Alignment(horizontal="center", vertical="top")

        if prov.cobertura_lote_pct >= 70:
            c_cob.fill = FILL_SCORE_ALTO
        elif prov.cobertura_lote_pct >= 40:
            c_cob.fill = FILL_SCORE_MEDIO
        else:
            c_cob.fill = FILL_SCORE_BAJO

        if prov.nivel_coincidencia >= 8:
            c_score.fill = FILL_SCORE_ALTO
        elif prov.nivel_coincidencia >= 5:
            c_score.fill = FILL_SCORE_MEDIO
        else:
            c_score.fill = FILL_SCORE_BAJO

        ws.row_dimensions[fila_idx].height = 68

    ultima_col = get_column_letter(len(COLUMNAS_PROVEEDORES))
    ultima_fila = max(1, len(pares_proveedores) + 1)
    ws.auto_filter.ref = f"A1:{ultima_col}{ultima_fila}"


def _escribir_hoja_presupuesto(
    ws: Worksheet,
    presupuesto: PresupuestoEstimadoLicitacion,
) -> None:
    """
    Completa la pestaña `Presupuesto_Estimado` con fórmulas dinámicas de Excel:
    - Columna F (Subtotal): `=C{fila}*E{fila}`
    - Total Costo Mayorista: `=SUM(F2:F{ultima_fila_item})`
    - Subtotal Costo + Flete: `=F{fila_total}+F{fila_flete}`
    - Precio Oferta Sugerido Total: `=F{fila_cost_flete}*(1+F{fila_margen})`

    Las celdas en amarillo suave (Precio Unitario en col E, Flete y Margen) están
    pensadas para pisarse con los precios reales recibidos por WhatsApp y recalcular
    toda la oferta automáticamente.
    """
    _estilizar_encabezado(ws, COLUMNAS_PRESUPUESTO)

    items = presupuesto.items_estimados
    for fila_idx, est in enumerate(items, start=2):
        c_id = ws.cell(row=fila_idx, column=1, value=est.item_id)
        c_desc = ws.cell(row=fila_idx, column=2, value=est.descripcion)
        c_cant = ws.cell(row=fila_idx, column=3, value=float(est.cantidad))
        c_min_ref = ws.cell(
            row=fila_idx,
            column=4,
            value=float(est.precio_unitario_minorista_ref)
            if est.precio_unitario_minorista_ref is not None
            else None,
        )
        c_may = ws.cell(row=fila_idx, column=5, value=float(est.precio_unitario_mayorista_est))
        c_sub = ws.cell(row=fila_idx, column=6, value=f"=C{fila_idx}*E{fila_idx}")
        c_rango = ws.cell(row=fila_idx, column=7, value=est.rango_min_max_unitario)
        c_conf = ws.cell(row=fila_idx, column=8, value=est.nivel_confianza)

        fuentes_txt = " | ".join(est.fuentes_referencia[:3])
        nota_completa = est.nota_calculo
        if fuentes_txt:
            nota_completa = f"{nota_completa}\nFuentes: {fuentes_txt}".strip()
        c_nota = ws.cell(row=fila_idx, column=9, value=nota_completa)

        for col_idx in range(1, len(COLUMNAS_PRESUPUESTO) + 1):
            celda = ws.cell(row=fila_idx, column=col_idx)
            celda.font = FONT_NORMAL
            celda.border = BORDE_SUAVE
            celda.alignment = Alignment(vertical="top", wrap_text=True)

        c_id.font = FONT_BOLD
        c_cant.number_format = FORMATO_CANT
        c_cant.alignment = Alignment(horizontal="right", vertical="top")
        if c_min_ref.value is not None:
            c_min_ref.number_format = FORMATO_ARS
            c_min_ref.alignment = Alignment(horizontal="right", vertical="top")
        c_may.number_format = FORMATO_ARS
        c_may.font = FONT_BOLD
        c_may.fill = FILL_EDITABLE
        c_may.alignment = Alignment(horizontal="right", vertical="top")
        c_sub.number_format = FORMATO_ARS
        c_sub.font = FONT_BOLD
        c_sub.alignment = Alignment(horizontal="right", vertical="top")
        c_conf.alignment = Alignment(horizontal="center", vertical="top")

        if est.nivel_confianza == "Alta":
            c_conf.fill = FILL_SCORE_ALTO
        elif est.nivel_confianza == "Media":
            c_conf.fill = FILL_SCORE_MEDIO
        else:
            c_conf.fill = FILL_SCORE_BAJO

        ws.row_dimensions[fila_idx].height = 48

    ultima_fila_item = max(2, len(items) + 1)
    fila_total = ultima_fila_item + 2
    fila_flete = fila_total + 1
    fila_costo_flete = fila_flete + 1
    fila_margen = fila_costo_flete + 1
    fila_oferta = fila_margen + 1

    formula_suma = f"=SUM(F2:F{ultima_fila_item})" if items else "=0"
    resumen_filas = [
        (fila_total, "Total Costo Tope Minorista (ARS)", formula_suma, FORMATO_ARS, False, False),
        (
            fila_flete,
            "Flete / Logística Estimada a San Juan (ARS) [Editable]",
            float(presupuesto.flete_estimado_ars),
            FORMATO_ARS,
            True,
            False,
        ),
        (
            fila_costo_flete,
            "Subtotal Costo + Flete (ARS)",
            f"=F{fila_total}+F{fila_flete}",
            FORMATO_ARS,
            False,
            False,
        ),
        (
            fila_margen,
            "Margen Comercial Sugerido (%) [Editable]",
            float(presupuesto.margen_sugerido_pct) / 100.0,
            FORMATO_PCT,
            True,
            False,
        ),
        (
            fila_oferta,
            "PRECIO OFERTA SUGERIDO TOTAL (ARS)",
            f"=F{fila_costo_flete}*(1+F{fila_margen})",
            FORMATO_ARS,
            False,
            True,
        ),
    ]

    for fila, etiqueta, valor, num_fmt, es_editable, es_final in resumen_filas:
        ws.merge_cells(start_row=fila, start_column=2, end_row=fila, end_column=5)
        c_lbl = ws.cell(row=fila, column=2, value=etiqueta)
        c_lbl.font = FONT_BOLD
        c_lbl.alignment = Alignment(horizontal="right", vertical="center")
        c_val = ws.cell(row=fila, column=6, value=valor)
        c_val.font = FONT_BOLD
        c_val.number_format = num_fmt
        c_val.alignment = Alignment(horizontal="right", vertical="center")

        for col_idx in range(2, 7):
            celda = ws.cell(row=fila, column=col_idx)
            celda.border = BORDE_SUAVE
            if es_final:
                celda.fill = FILL_TOTAL
        if es_editable:
            c_val.fill = FILL_EDITABLE
        ws.row_dimensions[fila].height = 24

    if presupuesto.resumen_ejecutivo:
        fila_nota = fila_oferta + 2
        ws.merge_cells(start_row=fila_nota, start_column=1, end_row=fila_nota, end_column=9)
        c_res = ws.cell(row=fila_nota, column=1, value=f"Nota: {presupuesto.resumen_ejecutivo}")
        c_res.font = FONT_NORMAL
        c_res.alignment = Alignment(vertical="top", wrap_text=True)
        ws.row_dimensions[fila_nota].height = 36

    ultima_col = get_column_letter(len(COLUMNAS_PRESUPUESTO))
    ws.auto_filter.ref = f"A1:{ultima_col}{max(1, len(items) + 1)}"


def construir_workbook_sourcing(
    resultado: ResultadoSourcingB2B | list[ProveedorB2B] | None = None,
    ficha: FichaLicitacion | dict[str, Any] | None = None,
    ruta_excel_existente: str | Path | None = None,
    presupuesto: PresupuestoEstimadoLicitacion | dict[str, Any] | None = None,
) -> Workbook:
    """
    Construye un `openpyxl.Workbook` con la pestaña `"Proveedores_B2B"` y/o
    `"Presupuesto_Estimado"` (con fórmulas dinámicas). Si `ruta_excel_existente`
    existe, carga ese archivo y actualiza/crea las pestañas correspondientes.
    """
    presupuesto_obj: PresupuestoEstimadoLicitacion | None = None
    if presupuesto is not None:
        presupuesto_obj = (
            presupuesto
            if isinstance(presupuesto, PresupuestoEstimadoLicitacion)
            else PresupuestoEstimadoLicitacion.model_validate(presupuesto)
        )

    if ruta_excel_existente and Path(ruta_excel_existente).exists():
        wb = load_workbook(Path(ruta_excel_existente))
        if resultado is not None:
            if NOMBRE_HOJA_PROVEEDORES in wb.sheetnames:
                del wb[NOMBRE_HOJA_PROVEEDORES]
            ws_prov = wb.create_sheet(title=NOMBRE_HOJA_PROVEEDORES)
            _escribir_hoja_proveedores(ws_prov, _extraer_lista_proveedores(resultado))
        if presupuesto_obj is not None:
            if NOMBRE_HOJA_PRESUPUESTO in wb.sheetnames:
                del wb[NOMBRE_HOJA_PRESUPUESTO]
            ws_pres = wb.create_sheet(title=NOMBRE_HOJA_PRESUPUESTO)
            _escribir_hoja_presupuesto(ws_pres, presupuesto_obj)
        return wb

    wb = Workbook()
    hoja_activa_usada = False

    if ficha is not None:
        ficha_obj = (
            ficha
            if isinstance(ficha, FichaLicitacion)
            else FichaLicitacion.model_validate(ficha)
        )
        ws_resumen = wb.active
        ws_resumen.title = "Resumen_Pliego"
        _escribir_hoja_resumen(ws_resumen, ficha_obj)
        hoja_activa_usada = True

    if resultado is not None:
        ws_prov = wb.create_sheet(title=NOMBRE_HOJA_PROVEEDORES) if hoja_activa_usada else wb.active
        ws_prov.title = NOMBRE_HOJA_PROVEEDORES
        _escribir_hoja_proveedores(ws_prov, _extraer_lista_proveedores(resultado))
        hoja_activa_usada = True

    if presupuesto_obj is not None:
        ws_pres = wb.create_sheet(title=NOMBRE_HOJA_PRESUPUESTO) if hoja_activa_usada else wb.active
        ws_pres.title = NOMBRE_HOJA_PRESUPUESTO
        _escribir_hoja_presupuesto(ws_pres, presupuesto_obj)
        hoja_activa_usada = True

    if not hoja_activa_usada:
        wb.active.title = NOMBRE_HOJA_PROVEEDORES
        _escribir_hoja_proveedores(wb.active, [])

    return wb


def exportar_sourcing_excel(
    resultado: ResultadoSourcingB2B | list[ProveedorB2B] | None,
    ruta_salida: str | Path,
    ficha: FichaLicitacion | dict[str, Any] | None = None,
    actualizar_si_existe: bool = True,
    presupuesto: PresupuestoEstimadoLicitacion | dict[str, Any] | None = None,
) -> Path:
    """Guarda el archivo `.xlsx` con `"Proveedores_B2B"` y/o `"Presupuesto_Estimado"`."""
    salida = Path(ruta_salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    wb = construir_workbook_sourcing(
        resultado=resultado,
        ficha=ficha,
        ruta_excel_existente=salida if (actualizar_si_existe and salida.exists()) else None,
        presupuesto=presupuesto,
    )
    wb.save(salida)
    return salida


def generar_excel_bytes(
    resultado: ResultadoSourcingB2B | list[ProveedorB2B] | None = None,
    ficha: FichaLicitacion | dict[str, Any] | None = None,
    presupuesto: PresupuestoEstimadoLicitacion | dict[str, Any] | None = None,
) -> bytes:
    """Genera el `.xlsx` en memoria (ideal para `st.download_button` en Streamlit)."""
    wb = construir_workbook_sourcing(
        resultado=resultado,
        ficha=ficha,
        presupuesto=presupuesto,
    )
    buffer = BytesIO()
    wb.save(buffer)
    return buffer.getvalue()
