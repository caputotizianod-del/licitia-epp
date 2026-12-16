"""
Módulo de Estimación de Precios de Mercado y Presupuesto Total (`estimador_precios.py`)
para LicitIA-EPP (Argentina - ARS).

Permite calcular un precio aproximado de mercado por renglón y el total ofertable
de una licitación en pesos argentinos (ARS) antes de recibir cotizaciones formales:
1. Reutiliza `ClienteSerperAR` (`gl="ar"`, `hl="es"`, `num=10`) consultando precios
   vigentes en Argentina (incluyendo catálogos abiertos y `site:mercadolibre.com.ar`).
2. Reutiliza el cliente Gemini con reintentos/fallback (`_generar_con_reintento`)
   para filtrar precios absurdos o cuotas mal parseadas, determinar el techo
   minorista de referencia y estimar el precio unitario mayorista B2B según rubro
   y escala.
3. Calcula determinísticamente en Python todos los subtotales, el costo mayorista
   total, el flete orientativo a San Juan y el precio de oferta sugerido con margen.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from typing import Any

import httpx
from google import genai
from google.genai import types

from src.rag_pliegos import (
    MODELO_GEMINI_DEFAULT,
    _crear_cliente_gemini,
    _generar_con_reintento,
)
from src.schemas.sourcing import (
    EstimacionItem,
    ItemPliego,
    PresupuestoEstimadoLicitacion,
)
from src.sourcing.sourcing_b2b import ClienteSerperAR

REGEX_PRECIO_ARS = re.compile(
    r"(?:ARS|AR\$|\$)\s*\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{1,2})?",
    re.IGNORECASE,
)


def parsear_cantidad_numerica(cantidad_raw: str | float | int | None) -> float:
    """
    Extrae una cantidad numérica positiva a partir de textos típicos de pliegos
    argentinos (ej: `'50'`, `'120 pares'`, `'1.500'`, `'2,5'`).
    Si no se encuentra un número válido, devuelve `1.0` como respaldo seguro.
    """
    if isinstance(cantidad_raw, (int, float)):
        return float(cantidad_raw) if cantidad_raw > 0 else 1.0
    if not cantidad_raw or not isinstance(cantidad_raw, str):
        return 1.0

    texto = cantidad_raw.strip()
    match = re.search(r"\d+(?:[.,]\d+)*", texto)
    if not match:
        return 1.0

    token = match.group(0)
    # Caso "1.500" o "12.000" (separador de miles con punto y 3 dígitos)
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", token):
        val = float(token.replace(".", ""))
    # Caso "1.500,50" (miles con punto, decimal con coma)
    elif "." in token and "," in token:
        val = float(token.replace(".", "").replace(",", "."))
    # Caso "2,5" (decimal con coma)
    elif "," in token:
        partes = token.split(",")
        if len(partes) == 2 and len(partes[1]) == 3 and len(partes[0]) <= 3:
            val = float(token.replace(",", ""))
        else:
            val = float(token.replace(",", "."))
    else:
        val = float(token)

    return val if val > 0 else 1.0


def formatear_ars(monto: float | None) -> str:
    """Formatea un número en pesos argentinos legible (`$ 42.500`)."""
    if monto is None:
        return "—"
    entero = round(monto)
    return f"$ {entero:,}".replace(",", ".")


def construir_queries_precio_ar(item: ItemPliego) -> list[str]:
    """
    Genera consultas orientadas a precios visibles en ARS en Argentina:
    1) Búsqueda abierta en catálogos de Argentina.
    2) Consulta específica en `site:mercadolibre.com.ar` para capturar techo minorista.
    """
    desc = item.descripcion.strip()
    spec_limpia = (item.especificaciones_tecnicas or "").strip()
    # Tomamos hasta 6 palabras clave técnicas para no sobre-restringir la búsqueda
    spec_corta = " ".join(spec_limpia.split()[:6])
    base = f"{desc} {spec_corta}".strip() if spec_corta else desc

    return [
        f"{base} precio Argentina",
        f"site:mercadolibre.com.ar {base}",
    ]


def estimar_flete_orientativo_san_juan(total_costo_mayorista: float) -> float:
    """
    Calcula una estimación orientativa de flete/logística hacia San Juan (~5% del
    costo mayorista con piso de $35.000 ARS) cuando el usuario no ingresó un monto.
    """
    if total_costo_mayorista <= 0:
        return 0.0
    estimado = max(35_000.0, total_costo_mayorista * 0.05)
    return float(round(estimado, -2))


def recalcular_presupuesto(
    presupuesto: PresupuestoEstimadoLicitacion,
    margen_pct: float | None = None,
    flete_ars: float | None = None,
) -> PresupuestoEstimadoLicitacion:
    """
    Recalcula determinísticamente el total mayorista y el precio oferta sugerido
    al ajustar `margen_pct` o `flete_ars` (sin volver a llamar a Serper ni Gemini).
    """
    total_mayorista = round(
        sum(round(it.cantidad * it.precio_unitario_mayorista_est, 2) for it in presupuesto.items_estimados),
        2,
    )
    flete_final = float(presupuesto.flete_estimado_ars if flete_ars is None else max(0.0, flete_ars))
    margen_final = float(presupuesto.margen_sugerido_pct if margen_pct is None else max(0.0, margen_pct))
    precio_oferta = round((total_mayorista + flete_final) * (1.0 + margen_final / 100.0), 2)

    return presupuesto.model_copy(
        update={
            "total_costo_mayorista_est": total_mayorista,
            "flete_estimado_ars": flete_final,
            "margen_sugerido_pct": margen_final,
            "precio_oferta_sugerido_total": precio_oferta,
        }
    )


def _estimar_item_con_llm(
    item: ItemPliego,
    cantidad_num: float,
    referencias_serper: list[dict[str, Any]],
    modelo_gemini: str = MODELO_GEMINI_DEFAULT,
    cliente_gemini: genai.Client | None = None,
) -> EstimacionItem:
    """Usa Gemini con salida estructurada (`EstimacionItem`) para depurar precios de AR."""
    referencias_compactas = []
    for ref in referencias_serper[:14]:
        snippet = str(ref.get("snippet") or "")
        titulo = str(ref.get("title") or "")
        precios_detectados = REGEX_PRECIO_ARS.findall(f"{titulo} {snippet}")
        referencias_compactas.append(
            {
                "title": titulo,
                "link": ref.get("link") or "",
                "snippet": snippet,
                "price_field": ref.get("price"),
                "precios_detectados_regex": precios_detectados[:4],
            }
        )

    prompt = f"""
Sos un analista de costos y presupuestos licitatorios en Argentina (precios en Pesos Argentinos - ARS).
Analizá los resultados de búsqueda de mercado en Argentina para el siguiente renglón y devolvé el **precio unitario minorista de mercado (precio tope)** en ARS, SIN aplicar ningún descuento mayorista.

Reglas estrictas:
1. `item_id` debe ser exactamente "{item.item_id}", `descripcion` "{item.descripcion}" y `cantidad` {cantidad_num}.
2. Filtrá precios absurdos, cuotas mensuales mal parseadas (ej. "6 cuotas de $ 5.000"), productos usados o accesorios que no correspondan al ítem real del pliego.
3. `precio_unitario_minorista_ref`: precio unitario minorista vigente en ARS observado en catálogos abiertos/marketplaces de Argentina (o `null` si no hay ninguna referencia clara).
4. `precio_unitario_mayorista_est`: colocá el **MISMO precio unitario minorista de referencia (precio tope)** en ARS, SIN aplicar ningún descuento del 25% ni rebajas mayoristas, ya que se usa como costo máximo conservador hasta recibir cotizaciones formales. Si no hubiera precios exactos en los snippets, estimá un precio minorista prudente de mercado argentino y marcá `nivel_confianza: "Baja"`.
5. `subtotal_mayorista_est`: `cantidad * precio_unitario_mayorista_est`.
6. `rango_min_max_unitario`: rango minorista legible en ARS, ej. `"$ 42.000 - $ 51.000"`.
7. `nivel_confianza`: `"Alta"` (3+ referencias consistentes del producto exacto), `"Media"` (1-2 referencias o productos muy similares) o `"Baja"` (sin referencias directas, estimación orientativa).
8. `fuentes_referencia`: hasta 4 URLs o títulos reales tomados de las referencias provistas (nunca inventes URLs).
9. `nota_calculo`: breve aclaración del precio tope minorista tomado como referencia (ej. "Precio tope minorista vigente en MercadoLibre/catálogos AR, sin descuento mayorista").

RENGLÓN DEL PLIEGO:
- ID: {item.item_id}
- Descripción: {item.descripcion}
- Especificaciones técnicas: {item.especificaciones_tecnicas or "No detalladas"}
- Cantidad: {cantidad_num} {item.unidad} (texto original: "{item.cantidad}")

REFERENCIAS DE MERCADO ENCONTRADAS EN ARGENTINA (JSON):
{json.dumps(referencias_compactas, ensure_ascii=False, indent=2)}
""".strip()

    cliente = cliente_gemini or _crear_cliente_gemini()
    respuesta = _generar_con_reintento(
        cliente=cliente,
        modelo=modelo_gemini,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=EstimacionItem,
        ),
    )

    estimado = EstimacionItem.model_validate_json((respuesta.text or "").strip())

    # Usamos el precio minorista de referencia como tope conservador (sin descuento)
    precio_min_ref = (
        max(0.0, round(float(estimado.precio_unitario_minorista_ref), 2))
        if estimado.precio_unitario_minorista_ref is not None
        else None
    )
    precio_base = (
        precio_min_ref
        if (precio_min_ref is not None and precio_min_ref > 0)
        else max(0.0, round(float(estimado.precio_unitario_mayorista_est), 2))
    )
    subtotal = round(cantidad_num * precio_base, 2)

    return estimado.model_copy(
        update={
            "item_id": item.item_id,
            "descripcion": item.descripcion,
            "cantidad": cantidad_num,
            "precio_unitario_minorista_ref": precio_min_ref,
            "precio_unitario_mayorista_est": precio_base,
            "subtotal_mayorista_est": subtotal,
        }
    )


async def estimar_presupuesto_licitacion_async(
    items: list[ItemPliego | dict[str, Any]],
    margen_pct: float = 25.0,
    flete_ars: float = 0.0,
    auto_estimar_flete: bool = False,
    serper_api_key: str | None = None,
    modelo_gemini: str = MODELO_GEMINI_DEFAULT,
    cliente_serper: ClienteSerperAR | None = None,
    cliente_gemini: genai.Client | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> PresupuestoEstimadoLicitacion:
    """
    Versión asíncrona del estimador de precios de mercado en Argentina (ARS).
    Busca referencias en Serper.dev y estima precio mayorista + total ofertable con Gemini.
    """
    items_norm = [
        it if isinstance(it, ItemPliego) else ItemPliego.model_validate(it)
        for it in items
    ]
    if not items_norm:
        return PresupuestoEstimadoLicitacion(
            items_estimados=[],
            total_costo_mayorista_est=0.0,
            flete_estimado_ars=max(0.0, float(flete_ars)),
            margen_sugerido_pct=max(0.0, float(margen_pct)),
            precio_oferta_sugerido_total=0.0,
            resumen_ejecutivo="No se recibieron ítems para estimar.",
        )

    serper = cliente_serper or ClienteSerperAR(api_key=serper_api_key)
    gemini = cliente_gemini or _crear_cliente_gemini()

    estimaciones: list[EstimacionItem] = []

    async with httpx.AsyncClient() as http_client:
        for item in items_norm:
            cantidad_num = parsear_cantidad_numerica(item.cantidad)
            queries = construir_queries_precio_ar(item)

            if on_progress:
                on_progress(
                    f"[{item.item_id}] Buscando precios de referencia en Argentina para '{item.descripcion}'..."
                )

            resultados_busqueda = await asyncio.gather(
                *[
                    serper.buscar_precios_raw_ar(q, num=10, http_client=http_client)
                    for q in queries
                ],
                return_exceptions=True,
            )

            referencias: list[dict[str, Any]] = []
            links_vistos: set[str] = set()
            for res in resultados_busqueda:
                if isinstance(res, Exception):
                    continue
                for ref in res:
                    clave = ref.get("link") or ref.get("title") or ""
                    if clave and clave not in links_vistos:
                        links_vistos.add(clave)
                        referencias.append(ref)

            if on_progress:
                on_progress(
                    f"[{item.item_id}] Calculando precio mayorista estimado a partir de "
                    f"{len(referencias)} referencia(s)..."
                )

            est_item = await asyncio.to_thread(
                _estimar_item_con_llm,
                item,
                cantidad_num,
                referencias,
                modelo_gemini,
                gemini,
            )
            estimaciones.append(est_item)

    total_mayorista = round(sum(e.subtotal_mayorista_est for e in estimaciones), 2)
    flete_final = (
        estimar_flete_orientativo_san_juan(total_mayorista)
        if (auto_estimar_flete and flete_ars <= 0.0)
        else max(0.0, float(flete_ars))
    )
    margen_final = max(0.0, float(margen_pct))
    precio_oferta = round((total_mayorista + flete_final) * (1.0 + margen_final / 100.0), 2)

    altas = sum(1 for e in estimaciones if e.nivel_confianza == "Alta")
    medias = sum(1 for e in estimaciones if e.nivel_confianza == "Media")
    bajas = sum(1 for e in estimaciones if e.nivel_confianza == "Baja")

    resumen = (
        f"Estimación tope minorista sobre {len(estimaciones)} renglón(es) en ARS "
        f"(confianza: {altas} Alta, {medias} Media, {bajas} Baja). "
        f"Costo tope minorista est.: {formatear_ars(total_mayorista)} | "
        f"Flete est. a San Juan: {formatear_ars(flete_final)} | "
        f"Oferta sugerida (+{margen_final:.1f}%): {formatear_ars(precio_oferta)}."
    )

    return PresupuestoEstimadoLicitacion(
        items_estimados=estimaciones,
        total_costo_mayorista_est=total_mayorista,
        flete_estimado_ars=flete_final,
        margen_sugerido_pct=margen_final,
        precio_oferta_sugerido_total=precio_oferta,
        resumen_ejecutivo=resumen,
    )


def estimar_presupuesto_licitacion(
    items: list[ItemPliego | dict[str, Any]],
    margen_pct: float = 25.0,
    flete_ars: float = 0.0,
    auto_estimar_flete: bool = False,
    serper_api_key: str | None = None,
    modelo_gemini: str = MODELO_GEMINI_DEFAULT,
    cliente_serper: ClienteSerperAR | None = None,
    cliente_gemini: genai.Client | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> PresupuestoEstimadoLicitacion:
    """
    Calcula el presupuesto orientativo de mercado en ARS para una lista de
    renglones (`ItemPliego`), reutilizando Serper.dev (Argentina) y Gemini.
    """
    return asyncio.run(
        estimar_presupuesto_licitacion_async(
            items=items,
            margen_pct=margen_pct,
            flete_ars=flete_ars,
            auto_estimar_flete=auto_estimar_flete,
            serper_api_key=serper_api_key,
            modelo_gemini=modelo_gemini,
            cliente_serper=cliente_serper,
            cliente_gemini=cliente_gemini,
            on_progress=on_progress,
        )
    )
