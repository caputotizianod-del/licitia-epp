"""
Motor de Sourcing B2B en Argentina (`sourcing_b2b`) para LicitIA-EPP.

Flujo completo:
1. Toma ítems/renglones estructurados de un pliego (`ItemPliego`) o de una `FichaLicitacion`.
2. Expande consultas comerciales argentinas (Web + Google Maps/Places) con Gemini (`QueryB2B`).
3. Ejecuta búsquedas asíncronas geolocalizadas en Argentina mediante Serper.dev
   (`/search` y `/places` con `gl="ar"`, `hl="es"`), filtrando ruido minorista.
4. Deduplica candidatos por dominio raíz (o por razón social + teléfono cuando
   el proveedor opera solo por Google Maps/Places sin sitio web propio).
5. Opcionalmente enriquece los top candidatos con scraping ligero (`httpx` +
   `BeautifulSoup`, timeout 5s, User-Agent estándar de navegador) para detectar
   emails comerciales y WhatsApp/teléfonos argentinos.
6. Rankea, clasifica y redacta borradores de pedido de cotización con Gemini
   (`list[ProveedorB2B]`), generando automáticamente enlaces `wa.me` precargados.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import unicodedata
from collections.abc import Callable
from typing import Any
from urllib.parse import parse_qs, quote, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.rag_pliegos import (
    MODELO_GEMINI_DEFAULT,
    FichaLicitacion,
    _crear_cliente_gemini,
    _generar_con_reintento,
)
from src.schemas.sourcing import (
    CandidatoCrudoB2B,
    GrupoRubroB2B,
    ItemPliego,
    ListaGruposRubroLLM,
    ListaProveedoresB2B,
    OrigenBusquedaB2B,
    ProveedorB2B,
    QueryB2B,
    ResultadoSourcingB2B,
    ResultadoSourcingItem,
    ResultadoSourcingRubro,
)
from src.security import es_url_publica_segura

load_dotenv()

SERPER_WEB_URL = "https://google.serper.dev/search"
SERPER_PLACES_URL = "https://google.serper.dev/places"

USER_AGENT_NAVEGADOR = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

HEADERS_SCRAPING_DEFAULT = {
    "User-Agent": USER_AGENT_NAVEGADOR,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "es-AR,es;q=0.9,en;q=0.5",
}

# Sufijos compuestos frecuentes en Argentina y Latinoamérica para extraer dominio raíz
SUFIJOS_DOBLES_TLD = {
    "com.ar",
    "net.ar",
    "org.ar",
    "gob.ar",
    "gov.ar",
    "edu.ar",
    "tur.ar",
    "int.ar",
    "mil.ar",
    "com.uy",
    "com.br",
    "com.cl",
    "com.py",
    "com.bo",
    "com.pe",
    "com.mx",
    "com.co",
    "co.uk",
}

# Dominios de venta minorista, marketplaces de consumo final, noticias y redes personales
DOMINIOS_RUIDO_B2B: frozenset[str] = frozenset(
    {
        # Marketplaces y retail masivo
        "mercadolibre.com.ar",
        "mercadolibre.com",
        "mercadopago.com.ar",
        "mercadoshops.com.ar",
        "amazon.com",
        "amazon.es",
        "ebay.com",
        "aliexpress.com",
        "alibaba.com",
        "temu.com",
        "shein.com",
        "tiendamia.com",
        "fravega.com",
        "garbarino.com",
        "musimundo.com",
        "cetrogar.com.ar",
        "megatone.net",
        "naldo.com.ar",
        "oncity.com",
        "easy.com.ar",
        "sodimac.com.ar",
        "carrefour.com.ar",
        "coto.com.ar",
        "cotodigital3.com.ar",
        "jumbo.com.ar",
        "vea.com.ar",
        "disco.com.ar",
        "changomas.com.ar",
        "falabella.com.ar",
        "linio.com.ar",
        "dafiti.com.ar",
        "dexter.com.ar",
        "stockcenter.com.ar",
        "farmacity.com",
        "rappi.com.ar",
        "pedidosya.com.ar",
        # Redes sociales y portales de contenido/noticias
        "facebook.com",
        "fb.com",
        "instagram.com",
        "tiktok.com",
        "youtube.com",
        "youtu.be",
        "twitter.com",
        "x.com",
        "pinterest.com",
        "reddit.com",
        "linkedin.com",
        "wikipedia.org",
        "infobae.com",
        "clarin.com",
        "lanacion.com.ar",
        "pagina12.com.ar",
        "ambito.com",
        "cronista.com",
        "iprofesional.com",
        "tn.com.ar",
        "perfil.com",
        "telam.com.ar",
        "minutouno.com",
        "ole.com.ar",
        # Portales de empleo / clasificados genéricos
        "computrabajo.com.ar",
        "bumeran.com.ar",
        "zonajobs.com.ar",
        "glassdoor.com",
        "indeed.com",
        "olx.com.ar",
        "boletinoficial.gob.ar",
    }
)

REGEX_EMAIL = re.compile(
    r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b"
)
REGEX_TELEFONO_AR = re.compile(
    r"(?:\+?54\s*(?:9\s*)?)?(?:\(?0?\d{2,4}\)?[\s.-]*)(?:15[\s.-]*)?\d{3,4}[\s.-]?\d{4}"
)

DOMINIOS_EMAIL_DESCARTAR = (
    "example.com",
    "sentry.io",
    "wixpress.com",
    "wordpress.org",
    "w3.org",
    "schema.org",
    "googleusercontent.com",
)


# ==============================================================================
# 1. UTILIDADES DE DOMINIOS, TEXTO Y NORMALIZACIÓN DE TELÉFONOS AR -> wa.me
# ==============================================================================


def _normalizar_texto_clave(texto: str) -> str:
    """Normaliza un texto a minúsculas sin tildes ni símbolos para deduplicación."""
    sin_tildes = "".join(
        c for c in unicodedata.normalize("NFKD", texto or "") if not unicodedata.combining(c)
    )
    return re.sub(r"[^a-z0-9]+", " ", sin_tildes.lower()).strip()


def extraer_dominio_raiz(url: str | None) -> str | None:
    """
    Extrae el dominio raíz (eTLD+1) de una URL, contemplando sufijos compuestos
    argentinos (ej: `www.ventas.empresa.com.ar/contacto` -> `empresa.com.ar`).
    """
    if not url or not isinstance(url, str):
        return None
    candidata = url.strip()
    if not candidata:
        return None
    if "://" not in candidata:
        candidata = f"https://{candidata}"

    try:
        parsed = urlparse(candidata)
    except ValueError:
        return None

    host = (parsed.hostname or "").lower().strip(".")
    if not host or "." not in host:
        return None
    if host.startswith("www."):
        host = host[4:]

    partes = host.split(".")
    if len(partes) >= 3 and ".".join(partes[-2:]) in SUFIJOS_DOBLES_TLD:
        return ".".join(partes[-3:])
    if len(partes) >= 2:
        return ".".join(partes[-2:])
    return host


def limpiar_url_principal(url: str | None) -> str | None:
    """Limpia y normaliza una URL para mostrarla y almacenarla sin tracking innecesario."""
    if not url or not isinstance(url, str):
        return None
    candidata = url.strip()
    if not candidata:
        return None
    if "://" not in candidata:
        candidata = f"https://{candidata}"
    try:
        parsed = urlparse(candidata)
    except ValueError:
        return None
    if not parsed.hostname or "." not in parsed.hostname:
        return None
    esquema = parsed.scheme if parsed.scheme in ("http", "https") else "https"
    return f"{esquema}://{parsed.netloc}{parsed.path}".rstrip("/")


def es_dominio_ruido(url_o_dominio: str | None) -> bool:
    """Determina si una URL o dominio pertenece a retail masivo, noticias o redes personales."""
    dominio = extraer_dominio_raiz(url_o_dominio)
    if not dominio:
        return False
    return dominio in DOMINIOS_RUIDO_B2B


def _quitar_15_argentino(numero_12: str) -> str | None:
    """
    Dada una cadena de 12 dígitos correspondiente a `codigo_area + 15 + abonado`,
    remueve el prefijo `15` y devuelve los 10 dígitos nacionales.
    """
    if len(numero_12) != 12:
        return None
    # AMBA (código de área 11 + 15 + 8 dígitos)
    if numero_12.startswith("11") and numero_12[2:4] == "15":
        return "11" + numero_12[4:]
    # Interior con código de área de 3 dígitos (2xx / 3xx + 15 + 7 dígitos)
    if numero_12[0] in ("2", "3") and numero_12[3:5] == "15":
        return numero_12[:3] + numero_12[5:]
    # Interior con código de área de 4 dígitos (2xxx / 3xxx + 15 + 6 dígitos)
    if numero_12[0] in ("2", "3") and numero_12[4:6] == "15":
        return numero_12[:4] + numero_12[6:]
    return None


def normalizar_telefono_whatsapp_ar(telefono: str | None) -> str | None:
    """
    Normaliza un número telefónico o enlace de WhatsApp argentino al formato
    internacional requerido por `wa.me`: `549 + código de área sin 0 + número sin 15`
    (13 dígitos totales, ej: `5491155551234`, `5492644123456`, `5493516123456`).

    Devuelve `None` si el número corresponde a un 0800/0810 o no tiene longitud válida.
    """
    if not telefono or not isinstance(telefono, str):
        return None

    raw = telefono.strip()
    if not raw:
        return None

    # Si ya viene como URL de WhatsApp (wa.me o api.whatsapp.com)
    if "wa.me/" in raw.lower() or "whatsapp.com" in raw.lower():
        parsed = urlparse(raw if "://" in raw else f"https://{raw}")
        query_phone = parse_qs(parsed.query).get("phone", [])
        if query_phone:
            raw = query_phone[0]
        else:
            raw = parsed.path.strip("/").split("/")[0]

    digitos = re.sub(r"\D+", "", raw)
    if not digitos:
        return None

    # Descartamos líneas gratuitas/cobro compartido que no usan WhatsApp
    if digitos.startswith(("0800", "0810", "800", "810", "54800", "54810")):
        return None

    if digitos.startswith("0054"):
        digitos = digitos[2:]

    nacional: str | None = None

    if digitos.startswith("549"):
        resto = digitos[3:].lstrip("0")
        if len(resto) == 10:
            nacional = resto
        elif len(resto) == 12:
            nacional = _quitar_15_argentino(resto)
    elif digitos.startswith("54"):
        resto = digitos[2:].lstrip("0")
        if len(resto) == 10:
            nacional = resto
        elif len(resto) == 12:
            nacional = _quitar_15_argentino(resto)
    else:
        sin_cero = digitos[1:] if digitos.startswith("0") else digitos
        # Atajo común en AMBA: "15-XXXX-XXXX" sin código de área explícito
        if len(sin_cero) == 10 and sin_cero.startswith("15"):
            nacional = "11" + sin_cero[2:]
        elif len(sin_cero) == 12:
            nacional = _quitar_15_argentino(sin_cero)
        elif len(sin_cero) == 10:
            nacional = sin_cero

    if not nacional or len(nacional) != 10:
        return None

    # Validación básica de prefijo nacional argentino (11, 2xx, 3xx)
    if not (nacional.startswith("11") or nacional[0] in ("2", "3")):
        return None

    return f"549{nacional}"


def construir_link_whatsapp(
    telefono: str | None,
    borrador_mensaje: str | None = None,
) -> str | None:
    """
    Construye un enlace directo `https://wa.me/{numero}?text={mensaje}` listo
    para enviar solicitud de cotización por WhatsApp.
    """
    numero_norm = normalizar_telefono_whatsapp_ar(telefono)
    if not numero_norm:
        return None
    if borrador_mensaje and borrador_mensaje.strip():
        return f"https://wa.me/{numero_norm}?text={quote(borrador_mensaje.strip(), safe='')}"
    return f"https://wa.me/{numero_norm}"


# ==============================================================================
# 2. PUENTE CON EXTRACTOR DE PLIEGOS ACTUAL (`FichaLicitacion`)
# ==============================================================================


def extraer_items_desde_ficha(ficha: FichaLicitacion | dict[str, Any]) -> list[ItemPliego]:
    """
    Extrae ítems estructurados (`list[ItemPliego]`) desde una `FichaLicitacion`
    (o su diccionario JSON serializado).

    Prioridad:
    1. `ficha.items_o_renglones` si el pliego detalló renglones de compra.
    2. `ficha.exigencias_epp` convertidos a ítems de provisión de EPP.
    3. `ficha.objeto_contratacion` como ítem único de respaldo si es específico.
    """
    if isinstance(ficha, dict):
        ficha_obj = FichaLicitacion.model_validate(ficha)
    else:
        ficha_obj = ficha

    if ficha_obj.items_o_renglones:
        return list(ficha_obj.items_o_renglones)

    items: list[ItemPliego] = []
    if ficha_obj.exigencias_epp:
        vistos: set[str] = set()
        for idx, epp in enumerate(ficha_obj.exigencias_epp, start=1):
            clave = _normalizar_texto_clave(epp.elemento)
            if not clave or clave in vistos:
                continue
            vistos.add(clave)
            items.append(
                ItemPliego(
                    item_id=f"EPP-{idx}",
                    descripcion=epp.elemento,
                    especificaciones_tecnicas=(
                        f"Uso exigido en pliego: {epp.contexto_uso}. "
                        f"Certificación IRAM / Resolución SRT 299/11."
                    ),
                    cantidad="A definir",
                    unidad="unidades",
                    pagina=epp.pagina,
                    cita_textual=epp.cita_textual,
                )
            )
        return items

    objeto = (ficha_obj.objeto_contratacion.valor or "").strip()
    if objeto and objeto.lower() != "no especificado en el pliego":
        items.append(
            ItemPliego(
                item_id="OBJ-1",
                descripcion=objeto,
                especificaciones_tecnicas=ficha_obj.observaciones or "",
                cantidad="A definir",
                unidad="lote",
                pagina=ficha_obj.objeto_contratacion.pagina,
                cita_textual=ficha_obj.objeto_contratacion.cita_textual,
            )
        )
    return items


# ==============================================================================
# 3. GENERADOR DE QUERIES B2B (QUERY EXPANSION CON LLM)
# ==============================================================================


def generar_queries_b2b(
    item_pliego: ItemPliego | dict[str, Any],
    modelo_gemini: str = MODELO_GEMINI_DEFAULT,
    cliente_gemini: genai.Client | None = None,
) -> QueryB2B:
    """
    Traduce un renglón/ítem técnico de licitación en consultas comerciales B2B
    optimizadas para buscadores web y Google Maps en Argentina.
    """
    item = (
        item_pliego
        if isinstance(item_pliego, ItemPliego)
        else ItemPliego.model_validate(item_pliego)
    )

    prompt = f"""
Sos un comprador industrial B2B senior en Argentina especializado en licitaciones públicas y privadas.
A partir del siguiente renglón de un pliego licitatorio, generá consultas de búsqueda en español de Argentina para encontrar EXCLUSIVAMENTE fabricantes, importadores, distribuidores oficiales y mayoristas en todo el país.

Reglas estrictas:
1. `item_id` debe ser exactamente: "{item.item_id}".
2. `queries_web`: generá entre 2 y 3 consultas optimizadas para Google Argentina combinando el nombre comercial real del producto en el mercado argentino con operadores/términos B2B como "fabricante", "mayorista", "distribuidor oficial", "venta por mayor", "fábrica" o "importador" y exclusiones como `-mercadolibre -fravega` cuando sume precisión.
3. Eliminá jerga burocrática del pliego (como "provisión de", "renglón", "según anexo técnico", "artículo 4") y traducí las especificaciones rígidas a términos comerciales reales en Argentina (ej: "botín de seguridad puntera de acero IRAM 3610" en lugar de "calzado protector con puntera metálica conforme norma").
4. `queries_maps`: generá 1 o 2 consultas cortas (3 a 6 palabras) orientadas a fichas de Google Maps/Places en Argentina (ej: "fábrica calzado de seguridad Argentina", "distribuidora EPP mayorista").

RENGLÓN DEL PLIEGO:
- ID: {item.item_id}
- Descripción: {item.descripcion}
- Especificaciones técnicas: {item.especificaciones_tecnicas or "No detalladas"}
- Cantidad: {item.cantidad} {item.unidad}
""".strip()

    cliente = cliente_gemini or _crear_cliente_gemini()
    respuesta = _generar_con_reintento(
        cliente=cliente,
        modelo=modelo_gemini,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json",
            response_schema=QueryB2B,
        ),
    )

    texto_json = (respuesta.text or "").strip()
    resultado = QueryB2B.model_validate_json(texto_json)
    resultado.item_id = item.item_id
    return resultado


def agrupar_items_por_rubro(
    items: list[ItemPliego | dict[str, Any]],
    modelo_gemini: str = MODELO_GEMINI_DEFAULT,
    cliente_gemini: genai.Client | None = None,
) -> list[GrupoRubroB2B]:
    """
    Agrupa todos los renglones del pliego por rubro comercial argentino (ej.
    'Membranas e Impermeabilizantes', 'Pinturería y Revestimientos',
    'EPP / Seguridad Industrial') y genera queries consolidadas Web + Maps
    para priorizar proveedores integrales que coticen el lote completo.
    """
    items_norm = [
        it if isinstance(it, ItemPliego) else ItemPliego.model_validate(it)
        for it in items
    ]
    if not items_norm:
        return []

    catalogo_json = [
        {
            "item_id": it.item_id,
            "descripcion": it.descripcion,
            "especificaciones_tecnicas": it.especificaciones_tecnicas,
            "cantidad": it.cantidad,
            "unidad": it.unidad,
        }
        for it in items_norm
    ]

    prompt = f"""
Sos un jefe de compras industriales B2B en Argentina especializado en licitaciones.
Recibís la lista completa de renglones de un pliego y debés agruparlos por **rubro comercial** para pedir cotizaciones consolidadas a proveedores integrales (fabricantes, distribuidores oficiales o mayoristas que trabajen toda la familia de productos juntos, optimizando precio por volumen y un único flete).

Reglas estrictas:
1. Agrupá ítems afines bajo rubros comerciales claros de Argentina (ej. "Pinturería y Revestimientos", "Membranas e Impermeabilizantes", "Ferretería Industrial", "EPP / Seguridad Industrial", "Electricidad e Iluminación").
2. Cada `item_id` de entrada debe aparecer en exactamente un grupo dentro de `item_ids`. No inventes ni omitas ningún `item_id`.
3. En `queries_web_consolidadas`, generá 2 a 3 consultas para Google Argentina buscando proveedores integrales del rubro completo (usando términos como `"distribuidor"`, `"fábrica"`, `"mayorista"`, `"venta por mayor"`, `"Argentina"` y evitando retail como `-mercadolibre`).
4. En `queries_maps_consolidadas`, generá 1 a 2 consultas cortas orientadas a categorías de Google Maps/Places (ej. `"fábrica de membranas impermeabilizantes"`, `"distribuidora pinturería mayorista"`).

RENGLONES DEL PLIEGO (JSON):
{json.dumps(catalogo_json, ensure_ascii=False, indent=2)}
""".strip()

    cliente = cliente_gemini or _crear_cliente_gemini()
    respuesta = _generar_con_reintento(
        cliente=cliente,
        modelo=modelo_gemini,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json",
            response_schema=ListaGruposRubroLLM,
        ),
    )

    texto_json = (respuesta.text or "").strip()
    parsed = ListaGruposRubroLLM.model_validate_json(texto_json)

    # Hidratamos con los ItemPliego originales preservando 100% de fidelidad
    mapa_items = {it.item_id.strip().lower(): it for it in items_norm}
    asignados: set[str] = set()
    grupos_finales: list[GrupoRubroB2B] = []

    for idx, grp in enumerate(parsed.grupos, start=1):
        items_grupo: list[ItemPliego] = []
        for raw_id in grp.item_ids:
            clave = raw_id.strip().lower()
            if clave in mapa_items and clave not in asignados:
                items_grupo.append(mapa_items[clave])
                asignados.add(clave)
        if not items_grupo:
            continue
        grupos_finales.append(
            GrupoRubroB2B(
                rubro_id=grp.rubro_id.strip() or f"RUBRO-{idx}",
                nombre_rubro=grp.nombre_rubro.strip() or f"Rubro {idx}",
                items=items_grupo,
                queries_web_consolidadas=grp.queries_web_consolidadas,
                queries_maps_consolidadas=grp.queries_maps_consolidadas,
            )
        )

    # Respaldo defensivo: si el LLM omitió algún ítem, lo agrupamos sin perderlo
    faltantes = [it for k, it in mapa_items.items() if k not in asignados]
    if faltantes:
        desc_resumen = " ".join(it.descripcion for it in faltantes[:2])[:80]
        grupos_finales.append(
            GrupoRubroB2B(
                rubro_id=f"RUBRO-{len(grupos_finales) + 1}",
                nombre_rubro="Otros Insumos del Pliego",
                items=faltantes,
                queries_web_consolidadas=[
                    f"distribuidor mayorista {desc_resumen} Argentina -mercadolibre",
                    f"fábrica {desc_resumen} venta por mayor Argentina",
                ],
                queries_maps_consolidadas=[f"mayorista {desc_resumen}"[:60]],
            )
        )

    return grupos_finales


# ==============================================================================
# 4. MOTOR DE BÚSQUEDA GEOLOCALIZADO EN ARGENTINA (SERPER.DEV)
# ==============================================================================


class ClienteSerperAR:
    """
    Cliente asíncrono para la API de Serper.dev geolocalizado en Argentina
    (`gl="ar"`, `hl="es"`), con control de concurrencia y pre-filtrado de ruido.
    """

    def __init__(
        self,
        api_key: str | None = None,
        timeout_seg: float = 15.0,
        max_concurrencia: int = 3,
        pausa_rate_limit_seg: float = 0.25,
    ) -> None:
        clave = api_key if api_key is not None else os.getenv("SERPER_API_KEY")
        if not clave or clave == "tu_api_key_de_serper_dev_aqui":
            raise ValueError(
                "No se encontró una SERPER_API_KEY válida en .env. "
                "Obtené tu clave en https://serper.dev y configurala antes de buscar proveedores."
            )
        self.api_key = clave
        self.timeout_seg = timeout_seg
        self.pausa_rate_limit_seg = pausa_rate_limit_seg
        self._semaforo = asyncio.Semaphore(max(1, max_concurrencia))

    async def _post_serper(
        self,
        endpoint: str,
        payload: dict[str, Any],
        http_client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        headers = {
            "X-API-KEY": self.api_key,
            "Content-Type": "application/json",
        }
        async with self._semaforo:
            if http_client is not None:
                resp = await http_client.post(
                    endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_seg,
                )
            else:
                async with httpx.AsyncClient(timeout=self.timeout_seg) as client:
                    resp = await client.post(endpoint, headers=headers, json=payload)

            if self.pausa_rate_limit_seg > 0:
                await asyncio.sleep(self.pausa_rate_limit_seg)

            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, dict) else {}

    async def buscar_web_ar(
        self,
        query: str,
        num: int = 15,
        http_client: httpx.AsyncClient | None = None,
    ) -> list[CandidatoCrudoB2B]:
        """
        Ejecuta búsqueda orgánica web en Argentina vía `https://google.serper.dev/search`
        (`gl="ar"`, `hl="es"`, `num=15`), descartando dominios minoristas/ruido.
        """
        payload = {"q": query, "gl": "ar", "hl": "es", "num": num}
        data = await self._post_serper(SERPER_WEB_URL, payload, http_client=http_client)
        organicos = data.get("organic") or []

        candidatos: list[CandidatoCrudoB2B] = []
        for res in organicos:
            link = limpiar_url_principal(res.get("link"))
            if not link or es_dominio_ruido(link):
                continue

            snippet = str(res.get("snippet") or "").strip()
            titulo = str(res.get("title") or "").strip()
            if not titulo:
                continue

            emails_snip = _extraer_emails_de_texto(snippet)
            tel_snip = _extraer_telefono_de_texto(snippet)

            candidatos.append(
                CandidatoCrudoB2B(
                    fuente="web",
                    nombre=titulo,
                    sitio_web=link,
                    dominio_raiz=extraer_dominio_raiz(link),
                    telefono=tel_snip,
                    email=emails_snip[0] if emails_snip else None,
                    snippet=snippet,
                )
            )
        return candidatos

    async def buscar_precios_raw_ar(
        self,
        query: str,
        num: int = 10,
        http_client: httpx.AsyncClient | None = None,
    ) -> list[dict[str, Any]]:
        """
        Ejecuta búsqueda orgánica en Argentina (`gl="ar"`, `hl="es"`, `num=10`)
        conservando catálogos abiertos y marketplaces (como MercadoLibre) para
        capturar referencias de precios unitarios vigentes en ARS.
        """
        payload = {"q": query, "gl": "ar", "hl": "es", "num": num}
        data = await self._post_serper(SERPER_WEB_URL, payload, http_client=http_client)
        organicos = data.get("organic") or []

        resultados: list[dict[str, Any]] = []
        for res in organicos:
            titulo = str(res.get("title") or "").strip()
            link = limpiar_url_principal(res.get("link"))
            snippet = str(res.get("snippet") or "").strip()
            if not titulo and not snippet:
                continue
            item_res: dict[str, Any] = {
                "title": titulo,
                "link": link or "",
                "snippet": snippet,
            }
            if res.get("priceRange") or res.get("price"):
                item_res["price"] = res.get("price") or res.get("priceRange")
            if res.get("currency"):
                item_res["currency"] = res.get("currency")
            resultados.append(item_res)
        return resultados

    async def buscar_places_ar(
        self,
        query: str,
        num: int = 10,
        http_client: httpx.AsyncClient | None = None,
    ) -> list[CandidatoCrudoB2B]:
        """
        Ejecuta búsqueda de Google Maps/Places en Argentina vía
        `https://google.serper.dev/places` (`gl="ar"`, `hl="es"`, `num=10`).

        Conserva proveedores que NO tienen sitio web propio (solo ficha de Maps +
        teléfono), descartando únicamente URLs que apunten a dominios de ruido.
        """
        payload = {"q": query, "gl": "ar", "hl": "es", "num": num}
        data = await self._post_serper(SERPER_PLACES_URL, payload, http_client=http_client)
        lugares = data.get("places") or []

        candidatos: list[CandidatoCrudoB2B] = []
        for lugar in lugares:
            titulo = str(lugar.get("title") or "").strip()
            if not titulo:
                continue

            web_raw = limpiar_url_principal(lugar.get("website"))
            if web_raw and es_dominio_ruido(web_raw):
                # Si la ficha de Places enlaza a una red social o marketplace,
                # no descartamos la empresa (puede operar por Maps/teléfono),
                # simplemente dejamos sitio_web=None.
                web_limpia = None
                dominio = None
            else:
                web_limpia = web_raw
                dominio = extraer_dominio_raiz(web_limpia)

            direccion = str(lugar.get("address") or "").strip() or None
            telefono = str(lugar.get("phoneNumber") or "").strip() or None
            categoria = str(lugar.get("category") or "").strip() or None

            # Si no tiene web ni teléfono ni dirección, aporta poco valor comercial
            if not web_limpia and not telefono and not direccion:
                continue

            partes_snippet = [p for p in (categoria, direccion) if p]
            rating_val = lugar.get("rating")
            reviews_val = lugar.get("ratingCount") or lugar.get("reviews")

            candidatos.append(
                CandidatoCrudoB2B(
                    fuente="places",
                    nombre=titulo,
                    sitio_web=web_limpia,
                    dominio_raiz=dominio,
                    direccion=direccion,
                    provincia_ciudad=_inferir_ubicacion_ar(direccion),
                    telefono=telefono,
                    categoria=categoria,
                    snippet=" | ".join(partes_snippet),
                    rating=float(rating_val) if rating_val is not None else None,
                    reviews=int(reviews_val) if reviews_val is not None else None,
                )
            )
        return candidatos


# ==============================================================================
# 5. DEDUPLICACIÓN Y SCRAPING LIGERO DE CONTACTO
# ==============================================================================


def _inferir_ubicacion_ar(direccion: str | None) -> str | None:
    """Extrae una referencia legible de ciudad/provincia desde una dirección de Places."""
    if not direccion:
        return None
    partes = [p.strip() for p in direccion.split(",") if p.strip()]
    if not partes:
        return None
    # Quitamos "Argentina" al final si aparece
    if partes[-1].lower() == "argentina":
        partes = partes[:-1]
    if not partes:
        return None
    return ", ".join(partes[-2:]) if len(partes) >= 2 else partes[-1]


def _extraer_emails_de_texto(texto: str) -> list[str]:
    """Extrae emails comerciales válidos filtrando dominios técnicos o de ejemplo."""
    encontrados: list[str] = []
    for email in REGEX_EMAIL.findall(texto or ""):
        limpio = email.strip().lower()
        if any(limpio.endswith(dom) or dom in limpio for dom in DOMINIOS_EMAIL_DESCARTAR):
            continue
        if limpio.endswith((".png", ".jpg", ".jpeg", ".webp", ".svg", ".gif", ".css", ".js")):
            continue
        if limpio not in encontrados:
            encontrados.append(limpio)
    return encontrados


def _extraer_telefono_de_texto(texto: str) -> str | None:
    """Extrae el primer número telefónico con formato argentino plausible de un texto."""
    for match in REGEX_TELEFONO_AR.finditer(texto or ""):
        candidato = match.group(0).strip()
        digitos = re.sub(r"\D+", "", candidato)
        if 10 <= len(digitos) <= 13:
            return candidato
    return None


def _fusionar_candidatos(base: CandidatoCrudoB2B, nuevo: CandidatoCrudoB2B) -> CandidatoCrudoB2B:
    """Combina información complementaria de Web y Places para una misma empresa."""
    fuente = base.fuente
    if base.fuente != nuevo.fuente:
        fuente = "web+places"

    # Preferimos el nombre de Places (suele ser el nombre comercial real, sin título SEO largo)
    nombre = base.nombre
    if nuevo.fuente == "places" and base.fuente == "web":
        nombre = nuevo.nombre

    snippet = base.snippet
    if nuevo.snippet and nuevo.snippet not in snippet:
        snippet = f"{snippet} | {nuevo.snippet}".strip(" |")

    return base.model_copy(
        update={
            "fuente": fuente,
            "nombre": nombre,
            "sitio_web": base.sitio_web or nuevo.sitio_web,
            "dominio_raiz": base.dominio_raiz or nuevo.dominio_raiz,
            "direccion": base.direccion or nuevo.direccion,
            "provincia_ciudad": base.provincia_ciudad or nuevo.provincia_ciudad,
            "telefono": base.telefono or nuevo.telefono,
            "whatsapp": base.whatsapp or nuevo.whatsapp,
            "email": base.email or nuevo.email,
            "categoria": base.categoria or nuevo.categoria,
            "snippet": snippet[:500],
            "rating": base.rating if base.rating is not None else nuevo.rating,
            "reviews": base.reviews if base.reviews is not None else nuevo.reviews,
        }
    )


def deduplicar_candidatos(candidatos: list[CandidatoCrudoB2B]) -> list[CandidatoCrudoB2B]:
    """
    Deduplica candidatos B2B:
    - Si tiene `dominio_raiz`: deduplica por dominio raíz fusionando Web + Places.
    - Si NO tiene sitio web: deduplica por combinación normalizada de
      `(razon_social_o_nombre, telefono)` (o nombre + dirección si falta teléfono),
      preservando proveedores que operan únicamente por Google Maps/Places.
    """
    por_clave: dict[str, CandidatoCrudoB2B] = {}

    for cand in candidatos:
        dominio = cand.dominio_raiz or extraer_dominio_raiz(cand.sitio_web)
        if dominio and not es_dominio_ruido(dominio):
            clave = f"dom:{dominio}"
        else:
            nombre_norm = _normalizar_texto_clave(cand.nombre)
            tel_norm = normalizar_telefono_whatsapp_ar(cand.whatsapp or cand.telefono)
            if not tel_norm:
                tel_norm = re.sub(r"\D+", "", cand.telefono or "")
            if tel_norm:
                clave = f"sinweb:{nombre_norm}|{tel_norm}"
            else:
                dir_norm = _normalizar_texto_clave(cand.direccion or cand.provincia_ciudad or "")
                clave = f"sinweb:{nombre_norm}|{dir_norm}"

        if clave in por_clave:
            por_clave[clave] = _fusionar_candidatos(por_clave[clave], cand)
        else:
            por_clave[clave] = cand

    return list(por_clave.values())


def _extraer_contacto_desde_html(html: str) -> dict[str, str | None]:
    """Analiza HTML con BeautifulSoup para extraer email comercial, WhatsApp y teléfono."""
    soup = BeautifulSoup(html, "html.parser")

    email_encontrado: str | None = None
    whatsapp_encontrado: str | None = None
    telefono_encontrado: str | None = None

    for enlace in soup.find_all("a", href=True):
        href = str(enlace["href"]).strip()
        href_low = href.lower()

        if href_low.startswith("mailto:") and not email_encontrado:
            posible = href[7:].split("?")[0].strip().lower()
            validos = _extraer_emails_de_texto(posible)
            if validos:
                email_encontrado = validos[0]

        elif ("wa.me/" in href_low or "whatsapp.com" in href_low) and not whatsapp_encontrado:
            num_wa = normalizar_telefono_whatsapp_ar(href)
            if num_wa:
                whatsapp_encontrado = f"+{num_wa}"

        elif href_low.startswith("tel:") and not telefono_encontrado:
            tel = href[4:].strip()
            if len(re.sub(r"\D+", "", tel)) >= 8:
                telefono_encontrado = tel

    texto_visible = soup.get_text(separator=" ", strip=True)
    if not email_encontrado:
        emails = _extraer_emails_de_texto(texto_visible)
        # Priorizamos emails comerciales típicos
        for pref in ("ventas@", "cotizaciones@", "presupuestos@", "comercial@", "info@", "contacto@"):
            match_pref = next((e for e in emails if e.startswith(pref)), None)
            if match_pref:
                email_encontrado = match_pref
                break
        if not email_encontrado and emails:
            email_encontrado = emails[0]

    if not telefono_encontrado and not whatsapp_encontrado:
        telefono_encontrado = _extraer_telefono_de_texto(texto_visible)

    return {
        "email": email_encontrado,
        "whatsapp": whatsapp_encontrado,
        "telefono": telefono_encontrado,
    }


async def enriquecer_contacto_web(
    candidato: CandidatoCrudoB2B,
    timeout_seg: float = 5.0,
    http_client: httpx.AsyncClient | None = None,
) -> CandidatoCrudoB2B:
    """
    Realiza un fetch ligero a la home y `/contacto` del candidato (timeout corto de 5s)
    usando un User-Agent estándar de navegador para evitar bloqueos 403 básicos.
    Ante cualquier error HTTP o timeout falla silenciosamente y devuelve el candidato intacto.
    """
    if not candidato.sitio_web:
        return candidato
    # Si ya tenemos email y algún teléfono/WhatsApp, evitamos tráfico innecesario
    if candidato.email and (candidato.whatsapp or candidato.telefono):
        return candidato

    urls_a_probar = [candidato.sitio_web]
    url_contacto = urljoin(candidato.sitio_web.rstrip("/") + "/", "contacto")
    if url_contacto != candidato.sitio_web:
        urls_a_probar.append(url_contacto)

    email = candidato.email
    whatsapp = candidato.whatsapp
    telefono = candidato.telefono

    async def _consultar_url(client: httpx.AsyncClient, url: str) -> str | None:
        url_actual = url
        try:
            for _ in range(4):
                if not es_url_publica_segura(url_actual):
                    return None
                resp = await client.get(
                    url_actual,
                    headers=HEADERS_SCRAPING_DEFAULT,
                    timeout=timeout_seg,
                    follow_redirects=False,
                )
                if resp.status_code in {301, 302, 303, 307, 308}:
                    loc = resp.headers.get("location")
                    if not loc:
                        return None
                    url_actual = urljoin(url_actual, loc)
                    continue
                if resp.status_code != 200:
                    return None
                ctype = resp.headers.get("content-type", "").lower()
                if "text/html" not in ctype and "application/xhtml" not in ctype:
                    return None
                return resp.text[:250_000]
            return None
        except Exception:
            # Captura silenciosa de timeouts, SSL, 403/5xx o errores de red
            return None

    if http_client is not None:
        for url in urls_a_probar:
            html = await _consultar_url(http_client, url)
            if html:
                datos = _extraer_contacto_desde_html(html)
                email = email or datos["email"]
                whatsapp = whatsapp or datos["whatsapp"]
                telefono = telefono or datos["telefono"]
            if email and (whatsapp or telefono):
                break
    else:
        async with httpx.AsyncClient(timeout=timeout_seg, follow_redirects=True) as client:
            for url in urls_a_probar:
                html = await _consultar_url(client, url)
                if html:
                    datos = _extraer_contacto_desde_html(html)
                    email = email or datos["email"]
                    whatsapp = whatsapp or datos["whatsapp"]
                    telefono = telefono or datos["telefono"]
                if email and (whatsapp or telefono):
                    break

    return candidato.model_copy(
        update={
            "email": email,
            "whatsapp": whatsapp,
            "telefono": telefono,
        }
    )


# ==============================================================================
# 6. RANKING, CLASIFICACIÓN Y REDACCIÓN DE COTIZACIÓN CON LLM
# ==============================================================================


def _postprocesar_proveedores(
    proveedores: list[ProveedorB2B],
    item: ItemPliego,
    rubro_relacionado: str = "General",
    origen_busqueda: OrigenBusquedaB2B = "Individual",
) -> list[ProveedorB2B]:
    """Limpia URLs, genera enlaces `wa.me` deterministas y ordena por coincidencia."""
    procesados: list[ProveedorB2B] = []
    for prov in proveedores:
        web_limpia = limpiar_url_principal(prov.sitio_web)
        if web_limpia and es_dominio_ruido(web_limpia):
            web_limpia = None

        link_wa = construir_link_whatsapp(
            telefono=prov.contacto_telefono_whatsapp,
            borrador_mensaje=prov.borrador_pedido_cotizacion,
        )
        items_cubiertos = prov.items_cubiertos or [f"{item.item_id}: {item.descripcion}"]

        procesados.append(
            prov.model_copy(
                update={
                    "item_relacionado": prov.item_relacionado or item.descripcion,
                    "rubro_relacionado": rubro_relacionado,
                    "items_cubiertos": items_cubiertos,
                    "cobertura_lote_pct": prov.cobertura_lote_pct or 100,
                    "es_proveedor_integral": prov.es_proveedor_integral,
                    "origen_busqueda": origen_busqueda,
                    "sitio_web": web_limpia,
                    "link_whatsapp_directo": link_wa,
                }
            )
        )

    procesados.sort(key=lambda p: p.nivel_coincidencia, reverse=True)
    return procesados


def _postprocesar_proveedores_rubro(
    proveedores: list[ProveedorB2B],
    grupo: GrupoRubroB2B,
) -> list[ProveedorB2B]:
    """
    Limpia URLs, construye enlaces `wa.me`, normaliza cobertura de lote y ordena
    priorizando proveedores integrales del rubro y mayor porcentaje de cobertura.
    """
    total_items = max(1, len(grupo.items))
    resumen_lote = f"{grupo.nombre_rubro} ({total_items} ítems)"
    procesados: list[ProveedorB2B] = []

    for prov in proveedores:
        web_limpia = limpiar_url_principal(prov.sitio_web)
        if web_limpia and es_dominio_ruido(web_limpia):
            web_limpia = None

        link_wa = construir_link_whatsapp(
            telefono=prov.contacto_telefono_whatsapp,
            borrador_mensaje=prov.borrador_pedido_cotizacion,
        )

        cobertura = max(0, min(100, int(prov.cobertura_lote_pct)))
        es_integral = bool(prov.es_proveedor_integral or cobertura >= 70)

        procesados.append(
            prov.model_copy(
                update={
                    "item_relacionado": prov.item_relacionado or resumen_lote,
                    "rubro_relacionado": grupo.nombre_rubro,
                    "cobertura_lote_pct": cobertura,
                    "es_proveedor_integral": es_integral,
                    "origen_busqueda": "Consolidada por Rubro",
                    "sitio_web": web_limpia,
                    "link_whatsapp_directo": link_wa,
                }
            )
        )

    # Prioridad: 1) Integral, 2) Mayor cobertura %, 3) Mayor nivel de coincidencia
    procesados.sort(
        key=lambda p: (p.es_proveedor_integral, p.cobertura_lote_pct, p.nivel_coincidencia),
        reverse=True,
    )
    return procesados


def rankear_y_clasificar_proveedores(
    item_pliego: ItemPliego,
    candidatos: list[CandidatoCrudoB2B],
    max_proveedores: int = 8,
    modelo_gemini: str = MODELO_GEMINI_DEFAULT,
    cliente_gemini: genai.Client | None = None,
) -> list[ProveedorB2B]:
    """
    Evalúa candidatos deduplicados con Gemini en salida estructurada (`ListaProveedoresB2B`),
    descarta minoristas encubiertos, asigna `nivel_coincidencia` (1-10) y redacta
    un `borrador_pedido_cotizacion` listo para enviar por WhatsApp o email.
    """
    if not candidatos:
        return []

    resumen_candidatos = [
        {
            "nombre": c.nombre,
            "fuente": c.fuente,
            "sitio_web": c.sitio_web,
            "provincia_ciudad": c.provincia_ciudad,
            "direccion": c.direccion,
            "categoria": c.categoria,
            "telefono": c.whatsapp or c.telefono,
            "email": c.email,
            "snippet": c.snippet,
        }
        for c in candidatos[:20]
    ]

    prompt = f"""
Sos un especialista en compras B2B y abastecimiento para licitaciones en Argentina.
Analizá la siguiente lista de candidatos encontrados para un renglón de pliego y seleccioná hasta {max_proveedores} proveedores B2B reales (fabricantes, importadores, distribuidores oficiales o mayoristas en Argentina).

Reglas estrictas:
1. DESCARTÁ comercios minoristas de consumo final, blogs, noticias o directorios genéricos que no vendan al por mayor/empresas.
2. NO descartes empresas solo porque tengan `sitio_web: null` si tienen ficha comercial válida de Google Maps/Places y teléfono en Argentina (muchas fábricas y distribuidores del interior operan así).
3. Clasificá `tipo_proveedor` exactamente en uno de: "Fabricante", "Importador", "Distribuidor Oficial", "Mayorista", "Otro".
4. Asigná `nivel_coincidencia` entero de 1 a 10 según qué tan bien coincide el rubro/producto del proveedor con las especificaciones técnicas del pliego.
5. Conservá exactamente los datos de contacto reales presentes en los candidatos (`sitio_web`, `contacto_telefono_whatsapp`, `contacto_email`, `provincia_ciudad`). Nunca inventes emails, teléfonos ni URLs.
6. En `borrador_pedido_cotizacion`, redactá un mensaje breve, formal y listo para enviar por WhatsApp o email en español de Argentina solicitando cotización formal para licitación, indicando el producto, cantidad ({item_pliego.cantidad} {item_pliego.unidad}), especificaciones técnicas clave, consulta de stock, plazo de entrega y factura A.
7. Dejá `link_whatsapp_directo` en `null` (se calcula automáticamente después).

RENGLÓN DEL PLIEGO:
- ID: {item_pliego.item_id}
- Producto: {item_pliego.descripcion}
- Especificaciones técnicas: {item_pliego.especificaciones_tecnicas or "No detalladas"}
- Cantidad: {item_pliego.cantidad} {item_pliego.unidad}

CANDIDATOS ENCONTRADOS (JSON):
{json.dumps(resumen_candidatos, ensure_ascii=False, indent=2)}
""".strip()

    cliente = cliente_gemini or _crear_cliente_gemini()
    respuesta = _generar_con_reintento(
        cliente=cliente,
        modelo=modelo_gemini,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=ListaProveedoresB2B,
        ),
    )

    texto_json = (respuesta.text or "").strip()
    lista = ListaProveedoresB2B.model_validate_json(texto_json)
    return _postprocesar_proveedores(lista.proveedores[:max_proveedores], item_pliego)


def rankear_y_clasificar_proveedores_rubro(
    grupo: GrupoRubroB2B,
    candidatos: list[CandidatoCrudoB2B],
    max_proveedores: int = 8,
    modelo_gemini: str = MODELO_GEMINI_DEFAULT,
    cliente_gemini: genai.Client | None = None,
) -> list[ProveedorB2B]:
    """
    Evalúa candidatos deduplicados a nivel de rubro (`GrupoRubroB2B`), priorizando
    proveedores integrales que cubran todos los ítems del lote en un único pedido
    y redactando un borrador consolidado con viñetas.
    """
    if not candidatos:
        return []

    items_rubro_json = [
        {
            "item_id": it.item_id,
            "descripcion": it.descripcion,
            "especificaciones_tecnicas": it.especificaciones_tecnicas or "No detalladas",
            "cantidad": it.cantidad,
            "unidad": it.unidad,
        }
        for it in grupo.items
    ]

    resumen_candidatos = [
        {
            "nombre": c.nombre,
            "fuente": c.fuente,
            "sitio_web": c.sitio_web,
            "provincia_ciudad": c.provincia_ciudad,
            "direccion": c.direccion,
            "categoria": c.categoria,
            "telefono": c.whatsapp or c.telefono,
            "email": c.email,
            "snippet": c.snippet,
        }
        for c in candidatos[:22]
    ]

    prompt = f"""
Sos un especialista en compras B2B y abastecimiento para licitaciones en Argentina.
Analizá los candidatos encontrados para el rubro **"{grupo.nombre_rubro}"** y seleccioná hasta {max_proveedores} proveedores B2B reales (fabricantes, importadores, distribuidores oficiales o mayoristas en Argentina).

Reglas estrictas de prioridad y evaluación consolidada:
1. PRIORIZÁ primero a los proveedores integrales que puedan cotizar **todos o la mayoría de los ítems del rubro juntos** (un solo proveedor = mejor precio por volumen y un único envío/flete), y luego a los parciales.
2. DESCARTÁ comercios minoristas de consumo final, blogs, noticias o directorios genéricos.
3. NO descartes empresas solo porque tengan `sitio_web: null` si tienen ficha comercial válida de Google Maps/Places y teléfono en Argentina.
4. Completá exactamente:
   - `rubro_relacionado`: "{grupo.nombre_rubro}"
   - `items_cubiertos`: lista con los `item_id` (ej. `["Renglón 1", "Renglón 2"]`) que este proveedor comercializa/fabrica.
   - `cobertura_lote_pct`: entero de 0 a 100 según el porcentaje de ítems del rubro que cubre.
   - `es_proveedor_integral`: `true` si cubre el 100% o al menos el 70% de los ítems del rubro, `false` en caso contrario.
   - `item_relacionado`: resumen claro del lote (ej. "{grupo.nombre_rubro} (Lote completo)" o los ítems cubiertos).
5. Clasificá `tipo_proveedor` en: "Fabricante", "Importador", "Distribuidor Oficial", "Mayorista" u "Otro".
6. Conservá exactamente los datos de contacto reales presentes en los candidatos. Nunca inventes emails, teléfonos ni URLs.
7. En `borrador_pedido_cotizacion`, redactá **UN ÚNICO mensaje consolidado** profesional en español de Argentina listo para WhatsApp o email, pidiendo cotización formal para licitación por el lote de ítems que cubre este proveedor, listando cada ítem en viñetas (`- [Cantidad Unidad] Descripción (especificaciones)`), consultando stock, plazo de entrega, bonificación por volumen y Factura A.
8. Dejá `link_whatsapp_directo` en `null` (se genera automáticamente).

ÍTEMS DEL RUBRO "{grupo.nombre_rubro}" ({len(grupo.items)} ítems):
{json.dumps(items_rubro_json, ensure_ascii=False, indent=2)}

CANDIDATOS ENCONTRADOS (JSON):
{json.dumps(resumen_candidatos, ensure_ascii=False, indent=2)}
""".strip()

    cliente = cliente_gemini or _crear_cliente_gemini()
    respuesta = _generar_con_reintento(
        cliente=cliente,
        modelo=modelo_gemini,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=ListaProveedoresB2B,
        ),
    )

    texto_json = (respuesta.text or "").strip()
    lista = ListaProveedoresB2B.model_validate_json(texto_json)
    return _postprocesar_proveedores_rubro(lista.proveedores[:max_proveedores], grupo)


# ==============================================================================
# 7. ORQUESTADOR DE ALTO NIVEL (ASYNC + SYNC)
# ==============================================================================


async def buscar_proveedores_b2b_item(
    item: ItemPliego,
    cliente_serper: ClienteSerperAR,
    enriquecer_web: bool = True,
    max_candidatos_enriquecer: int = 8,
    max_proveedores: int = 8,
    modelo_gemini: str = MODELO_GEMINI_DEFAULT,
    cliente_gemini: genai.Client | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> ResultadoSourcingItem:
    """Ejecuta el pipeline completo de sourcing B2B para un único renglón del pliego."""
    advertencias: list[str] = []

    if on_progress:
        on_progress(f"[{item.item_id}] Generando consultas B2B para '{item.descripcion}'...")
    queries = await asyncio.to_thread(
        generar_queries_b2b,
        item,
        modelo_gemini,
        cliente_gemini,
    )

    candidatos_brutos: list[CandidatoCrudoB2B] = []

    async with httpx.AsyncClient() as http_client:
        if on_progress:
            on_progress(
                f"[{item.item_id}] Buscando en Serper.dev AR "
                f"({len(queries.queries_web)} web + {len(queries.queries_maps)} Maps)..."
            )

        tareas_busqueda = [
            cliente_serper.buscar_web_ar(q, http_client=http_client)
            for q in queries.queries_web
        ] + [
            cliente_serper.buscar_places_ar(q, http_client=http_client)
            for q in queries.queries_maps
        ]

        resultados_busqueda = await asyncio.gather(*tareas_busqueda, return_exceptions=True)
        for res in resultados_busqueda:
            if isinstance(res, Exception):
                advertencias.append(f"Error parcial en búsqueda Serper: {res}")
            else:
                candidatos_brutos.extend(res)

        deduplicados = deduplicar_candidatos(candidatos_brutos)

        if enriquecer_web and deduplicados:
            if on_progress:
                on_progress(
                    f"[{item.item_id}] Enriqueciendo contactos en hasta "
                    f"{min(len(deduplicados), max_candidatos_enriquecer)} sitios web..."
                )
            a_enriquecer = deduplicados[:max_candidatos_enriquecer]
            restantes = deduplicados[max_candidatos_enriquecer:]
            enriquecidos = await asyncio.gather(
                *[
                    enriquecer_contacto_web(c, timeout_seg=5.0, http_client=http_client)
                    for c in a_enriquecer
                ]
            )
            deduplicados = list(enriquecidos) + restantes

    if on_progress:
        on_progress(
            f"[{item.item_id}] Rankeando {len(deduplicados)} candidatos B2B con Gemini..."
        )

    proveedores = await asyncio.to_thread(
        rankear_y_clasificar_proveedores,
        item,
        deduplicados,
        max_proveedores,
        modelo_gemini,
        cliente_gemini,
    )

    return ResultadoSourcingItem(
        item=item,
        queries=queries,
        candidatos_analizados=len(deduplicados),
        proveedores=proveedores,
        advertencias=advertencias,
    )


async def buscar_proveedores_b2b_items(
    items: list[ItemPliego | dict[str, Any]],
    pliego_id: str = "consulta_manual",
    serper_api_key: str | None = None,
    enriquecer_web: bool = True,
    max_candidatos_enriquecer: int = 8,
    max_proveedores_por_item: int = 8,
    modelo_gemini: str = MODELO_GEMINI_DEFAULT,
    cliente_serper: ClienteSerperAR | None = None,
    cliente_gemini: genai.Client | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> ResultadoSourcingB2B:
    """
    Orquesta la búsqueda B2B en Argentina para un lote de renglones/ítems de pliego.
    """
    items_norm = [
        it if isinstance(it, ItemPliego) else ItemPliego.model_validate(it)
        for it in items
    ]
    if not items_norm:
        return ResultadoSourcingB2B(pliego_id=pliego_id, resultados_por_item=[], total_proveedores=0)

    serper = cliente_serper or ClienteSerperAR(api_key=serper_api_key)
    gemini = cliente_gemini or _crear_cliente_gemini()

    resultados: list[ResultadoSourcingItem] = []
    for item in items_norm:
        res_item = await buscar_proveedores_b2b_item(
            item=item,
            cliente_serper=serper,
            enriquecer_web=enriquecer_web,
            max_candidatos_enriquecer=max_candidatos_enriquecer,
            max_proveedores=max_proveedores_por_item,
            modelo_gemini=modelo_gemini,
            cliente_gemini=gemini,
            on_progress=on_progress,
        )
        resultados.append(res_item)

    total = sum(len(r.proveedores) for r in resultados)
    return ResultadoSourcingB2B(
        pliego_id=pliego_id,
        resultados_por_item=resultados,
        total_proveedores=total,
    )


def _detectar_items_descubiertos(
    grupo: GrupoRubroB2B,
    proveedores: list[ProveedorB2B],
) -> list[ItemPliego]:
    """Identifica qué ítems del rubro no fueron cubiertos por ningún proveedor del lote."""
    if not proveedores:
        return list(grupo.items)

    cubiertos_norm: set[str] = set()
    for prov in proveedores:
        for ref in prov.items_cubiertos:
            cubiertos_norm.add(_normalizar_texto_clave(ref))

    descubiertos: list[ItemPliego] = []
    for item in grupo.items:
        id_norm = _normalizar_texto_clave(item.item_id)
        desc_norm = _normalizar_texto_clave(item.descripcion)
        esta_cubierto = any(
            (id_norm and (id_norm == c or id_norm in c))
            or (desc_norm and (desc_norm in c or c in desc_norm))
            for c in cubiertos_norm
            if c
        )
        if not esta_cubierto:
            descubiertos.append(item)

    # Si todos aparecen mencionados pero ningún proveedor alcanzó >=70% de cobertura,
    # devolvemos los ítems del grupo para reforzar con búsqueda individual.
    return descubiertos or list(grupo.items)


async def buscar_proveedores_b2b_rubro(
    grupo: GrupoRubroB2B,
    cliente_serper: ClienteSerperAR,
    enriquecer_web: bool = True,
    max_candidatos_enriquecer: int = 8,
    max_proveedores: int = 8,
    umbral_cobertura_fallback_pct: int = 70,
    habilitar_fallback_individual: bool = True,
    modelo_gemini: str = MODELO_GEMINI_DEFAULT,
    cliente_gemini: genai.Client | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> ResultadoSourcingRubro:
    """
    Ejecuta sourcing B2B consolidado para un `GrupoRubroB2B` (Web + Places AR).
    Si ningún proveedor alcanza el `umbral_cobertura_fallback_pct` (por defecto 70%),
    dispara automáticamente búsquedas individuales de respaldo para los ítems descubiertos.
    """
    advertencias: list[str] = []
    candidatos_brutos: list[CandidatoCrudoB2B] = []

    async with httpx.AsyncClient() as http_client:
        if on_progress:
            on_progress(
                f"[{grupo.nombre_rubro}] Buscando proveedores integrales en Serper.dev AR "
                f"({len(grupo.queries_web_consolidadas)} web + {len(grupo.queries_maps_consolidadas)} Maps)..."
            )

        tareas_busqueda = [
            cliente_serper.buscar_web_ar(q, http_client=http_client)
            for q in grupo.queries_web_consolidadas
        ] + [
            cliente_serper.buscar_places_ar(q, http_client=http_client)
            for q in grupo.queries_maps_consolidadas
        ]

        resultados_busqueda = await asyncio.gather(*tareas_busqueda, return_exceptions=True)
        for res in resultados_busqueda:
            if isinstance(res, Exception):
                advertencias.append(f"Error parcial en búsqueda Serper ({grupo.nombre_rubro}): {res}")
            else:
                candidatos_brutos.extend(res)

        deduplicados = deduplicar_candidatos(candidatos_brutos)

        if enriquecer_web and deduplicados:
            if on_progress:
                on_progress(
                    f"[{grupo.nombre_rubro}] Enriqueciendo contactos en hasta "
                    f"{min(len(deduplicados), max_candidatos_enriquecer)} sitios web..."
                )
            a_enriquecer = deduplicados[:max_candidatos_enriquecer]
            restantes = deduplicados[max_candidatos_enriquecer:]
            enriquecidos = await asyncio.gather(
                *[
                    enriquecer_contacto_web(c, timeout_seg=5.0, http_client=http_client)
                    for c in a_enriquecer
                ]
            )
            deduplicados = list(enriquecidos) + restantes

    if on_progress:
        on_progress(
            f"[{grupo.nombre_rubro}] Rankeando {len(deduplicados)} candidatos por cobertura de lote..."
        )

    proveedores = await asyncio.to_thread(
        rankear_y_clasificar_proveedores_rubro,
        grupo,
        deduplicados,
        max_proveedores,
        modelo_gemini,
        cliente_gemini,
    )

    max_cobertura = max((p.cobertura_lote_pct for p in proveedores), default=0)
    hubo_fallback = False
    items_en_fallback: list[str] = []
    resultados_fallback: list[ResultadoSourcingItem] = []

    if habilitar_fallback_individual and max_cobertura < umbral_cobertura_fallback_pct:
        items_descubiertos = _detectar_items_descubiertos(grupo, proveedores)
        hubo_fallback = True
        items_en_fallback = [it.item_id for it in items_descubiertos]
        advertencias.append(
            f"Ningún proveedor consolidado alcanzó {umbral_cobertura_fallback_pct}% de cobertura "
            f"(máximo: {max_cobertura}%). Se ejecutó búsqueda individual (fallback) para: "
            + ", ".join(items_en_fallback)
        )
        if on_progress:
            on_progress(
                f"[{grupo.nombre_rubro}] Cobertura máxima {max_cobertura}% < {umbral_cobertura_fallback_pct}%. "
                f"Ejecutando fallback individual para {len(items_descubiertos)} ítem(s)..."
            )

        for it_fb in items_descubiertos:
            res_fb = await buscar_proveedores_b2b_item(
                item=it_fb,
                cliente_serper=cliente_serper,
                enriquecer_web=enriquecer_web,
                max_candidatos_enriquecer=min(5, max_candidatos_enriquecer),
                max_proveedores=min(4, max_proveedores),
                modelo_gemini=modelo_gemini,
                cliente_gemini=cliente_gemini,
                on_progress=on_progress,
            )
            res_fb.proveedores = [
                p.model_copy(
                    update={
                        "rubro_relacionado": grupo.nombre_rubro,
                        "origen_busqueda": "Búsqueda Individual (Fallback)",
                        "items_cubiertos": [f"{it_fb.item_id}: {it_fb.descripcion}"],
                    }
                )
                for p in res_fb.proveedores
            ]
            resultados_fallback.append(res_fb)

    return ResultadoSourcingRubro(
        grupo=grupo,
        candidatos_analizados=len(deduplicados),
        proveedores=proveedores,
        hubo_fallback_individual=hubo_fallback,
        items_en_fallback=items_en_fallback,
        resultados_fallback=resultados_fallback,
        advertencias=advertencias,
    )


async def buscar_proveedores_b2b_consolidado(
    items: list[ItemPliego | dict[str, Any]],
    pliego_id: str = "consulta_manual",
    serper_api_key: str | None = None,
    enriquecer_web: bool = True,
    max_candidatos_enriquecer: int = 8,
    max_proveedores_por_rubro: int = 8,
    umbral_cobertura_fallback_pct: int = 70,
    habilitar_fallback_individual: bool = True,
    modelo_gemini: str = MODELO_GEMINI_DEFAULT,
    cliente_serper: ClienteSerperAR | None = None,
    cliente_gemini: genai.Client | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> ResultadoSourcingB2B:
    """
    Orquesta el flujo de **Sourcing B2B Consolidado por Rubro**:
    1. Clasifica y agrupa los ítems del pliego en rubros comerciales (`agrupar_items_por_rubro`).
    2. Busca proveedores integrales por rubro (Web + Maps AR).
    3. Dispara fallback individual únicamente cuando ningún proveedor cubre >= 70% del rubro.
    """
    items_norm = [
        it if isinstance(it, ItemPliego) else ItemPliego.model_validate(it)
        for it in items
    ]
    if not items_norm:
        return ResultadoSourcingB2B(
            pliego_id=pliego_id,
            modo_busqueda="consolidado_rubro",
            resultados_por_rubro=[],
            total_proveedores=0,
        )

    serper = cliente_serper or ClienteSerperAR(api_key=serper_api_key)
    gemini = cliente_gemini or _crear_cliente_gemini()

    if on_progress:
        on_progress(f"Clasificando {len(items_norm)} ítem(s) en rubros comerciales B2B...")

    grupos = await asyncio.to_thread(
        agrupar_items_por_rubro,
        items_norm,
        modelo_gemini,
        gemini,
    )

    resultados_rubro: list[ResultadoSourcingRubro] = []
    for grupo in grupos:
        res_rubro = await buscar_proveedores_b2b_rubro(
            grupo=grupo,
            cliente_serper=serper,
            enriquecer_web=enriquecer_web,
            max_candidatos_enriquecer=max_candidatos_enriquecer,
            max_proveedores=max_proveedores_por_rubro,
            umbral_cobertura_fallback_pct=umbral_cobertura_fallback_pct,
            habilitar_fallback_individual=habilitar_fallback_individual,
            modelo_gemini=modelo_gemini,
            cliente_gemini=gemini,
            on_progress=on_progress,
        )
        resultados_rubro.append(res_rubro)

    total = sum(
        len(r.proveedores) + sum(len(fb.proveedores) for fb in r.resultados_fallback)
        for r in resultados_rubro
    )
    return ResultadoSourcingB2B(
        pliego_id=pliego_id,
        modo_busqueda="consolidado_rubro",
        resultados_por_rubro=resultados_rubro,
        total_proveedores=total,
    )


def buscar_proveedores_b2b_consolidado_sync(
    items: list[ItemPliego | dict[str, Any]],
    pliego_id: str = "consulta_manual",
    serper_api_key: str | None = None,
    enriquecer_web: bool = True,
    max_candidatos_enriquecer: int = 8,
    max_proveedores_por_rubro: int = 8,
    umbral_cobertura_fallback_pct: int = 70,
    habilitar_fallback_individual: bool = True,
    modelo_gemini: str = MODELO_GEMINI_DEFAULT,
    cliente_serper: ClienteSerperAR | None = None,
    cliente_gemini: genai.Client | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> ResultadoSourcingB2B:
    """Envoltorio síncrono para Sourcing B2B Consolidado por Rubro (Streamlit / MCP / CLI)."""
    return asyncio.run(
        buscar_proveedores_b2b_consolidado(
            items=items,
            pliego_id=pliego_id,
            serper_api_key=serper_api_key,
            enriquecer_web=enriquecer_web,
            max_candidatos_enriquecer=max_candidatos_enriquecer,
            max_proveedores_por_rubro=max_proveedores_por_rubro,
            umbral_cobertura_fallback_pct=umbral_cobertura_fallback_pct,
            habilitar_fallback_individual=habilitar_fallback_individual,
            modelo_gemini=modelo_gemini,
            cliente_serper=cliente_serper,
            cliente_gemini=cliente_gemini,
            on_progress=on_progress,
        )
    )


def buscar_proveedores_b2b_sync(
    items: list[ItemPliego | dict[str, Any]],
    pliego_id: str = "consulta_manual",
    serper_api_key: str | None = None,
    enriquecer_web: bool = True,
    max_candidatos_enriquecer: int = 8,
    max_proveedores_por_item: int = 8,
    modelo_gemini: str = MODELO_GEMINI_DEFAULT,
    cliente_serper: ClienteSerperAR | None = None,
    cliente_gemini: genai.Client | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> ResultadoSourcingB2B:
    """Envoltorio síncrono conveniente para Streamlit, CLI y herramientas FastMCP."""
    return asyncio.run(
        buscar_proveedores_b2b_items(
            items=items,
            pliego_id=pliego_id,
            serper_api_key=serper_api_key,
            enriquecer_web=enriquecer_web,
            max_candidatos_enriquecer=max_candidatos_enriquecer,
            max_proveedores_por_item=max_proveedores_por_item,
            modelo_gemini=modelo_gemini,
            cliente_serper=cliente_serper,
            cliente_gemini=cliente_gemini,
            on_progress=on_progress,
        )
    )
