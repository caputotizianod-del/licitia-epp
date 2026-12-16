"""
Módulo de Ingesta Multimodal de Pliegos Licitatorios (Hito 1 - LicitIA-EPP).

Este módulo procesa archivos PDF que pueden combinar:
- Páginas digitales nativas (texto seleccionable).
- Páginas escaneadas de baja calidad o sin capa de texto.
- Páginas con anotaciones manuscritas, sellos o tablas complejas.

Para cada página, decide si extraer el texto directamente con PyMuPDF o
renderizar la página como imagen y transcribirla a Markdown mediante Gemini API
(modelo multimodal con visión), preservando siempre el número de página para
garantizar trazabilidad en el sistema RAG (Hito 2).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pymupdf  # PyMuPDF
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Cargamos las variables de entorno definidas en .env (si existe)
load_dotenv()

# Constantes configurables por defecto
MODELO_GEMINI_DEFAULT = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MODELOS_FALLBACK_GEMINI: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
)
UMBRAL_CARACTERES_DEFAULT = 100
DPI_RENDER_DEFAULT = 200
PAUSA_FREE_TIER_SEG = 4.2  # ~14 RPM para mantenerse debajo del límite de 15 RPM del Free Tier
MAX_REINTENTOS_API = 4

PROMPT_TRANSCRIPCION_PLIEGO = """
Sos un asistente experto en digitalización de pliegos licitatorios y documentación técnica.
Analizá la imagen de esta página de un pliego licitatorio y transcribí TODO su contenido en formato Markdown limpio y estructurado.

Reglas estrictas:
1. Conservá la jerarquía de títulos, subtítulos, artículos, incisos y numeración original.
2. Si hay tablas (por ejemplo: ítems, presupuestos, plazos, exigencias de seguridad o EPP), reconstruilas exactamente como tablas Markdown.
3. No resumas ni omitas cifras, fechas, montos, normativas ni requisitos técnicos.
4. Si detectás anotaciones manuscritas, correcciones a mano, firmas con aclaración o sellos relevantes, transcribilos explícitamente usando el formato:
   `[Nota manuscrita: <texto transcrito>]` o `[Sello: <texto>]`.
5. Si una palabra es parcialmente ilegible, indicá `[ilegible]` sin inventar datos.
6. Devolvé únicamente el contenido en Markdown, sin comentarios introductorios ni bloques ```markdown envolventes.
""".strip()


def _limpiar_texto_nativo(texto: str) -> str:
    """Normaliza saltos de línea y espacios redundantes en texto extraído por PyMuPDF."""
    # Colapsa múltiples líneas en blanco a máximo dos saltos de línea
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    # Limpia espacios sobrantes al final de cada línea
    lineas = [linea.rstrip() for linea in texto.splitlines()]
    return "\n".join(lineas).strip()


def _crear_cliente_gemini(api_key: str | None = None) -> genai.Client:
    """Inicializa el cliente oficial de Google Gemini API."""
    clave = api_key or os.getenv("GEMINI_API_KEY")
    if not clave or clave == "tu_api_key_de_google_ai_studio_aqui":
        raise ValueError(
            "No se encontró una GEMINI_API_KEY válida. "
            "Copiá '.env.example' a '.env' y configurá tu clave de Google AI Studio."
        )
    return genai.Client(api_key=clave)


def _extraer_espera_de_error(mensaje_error: str, espera_default: float) -> float:
    """Lee el tiempo de espera sugerido por Gemini en errores 429 (ej. 'retry in 13.7s')."""
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", mensaje_error, re.IGNORECASE)
    if match:
        return float(match.group(1)) + 1.5
    match_delay = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+)s", mensaje_error)
    if match_delay:
        return float(match_delay.group(1)) + 1.5
    return espera_default


def _transcribir_pagina_con_gemini(
    page: pymupdf.Page,
    client: genai.Client,
    modelo: str = MODELO_GEMINI_DEFAULT,
    dpi: int = DPI_RENDER_DEFAULT,
    on_progress: Callable[[str], None] | None = None,
) -> str:
    """
    Renderiza una página de PDF a imagen PNG en memoria y la transcribe a Markdown
    usando un modelo multimodal de Gemini, con reintento automático ante errores 429.
    """
    # Renderizamos la página a una resolución adecuada para leer letra chica y manuscrita
    pixmap = page.get_pixmap(dpi=dpi)
    imagen_bytes = pixmap.tobytes("png")

    modelos_a_probar: list[str] = [modelo] + [
        m for m in MODELOS_FALLBACK_GEMINI if m != modelo
    ]
    ultimo_error: Exception | None = None

    for idx_modelo, modelo_actual in enumerate(modelos_a_probar):
        intentos_este_modelo = 2 if idx_modelo == 0 else 1
        for intento in range(1, intentos_este_modelo + 1):
            try:
                respuesta = client.models.generate_content(
                    model=modelo_actual,
                    contents=[
                        types.Part.from_bytes(data=imagen_bytes, mime_type="image/png"),
                        PROMPT_TRANSCRIPCION_PLIEGO,
                    ],
                    config=types.GenerateContentConfig(
                        temperature=0.1,  # Baja temperatura para fidelidad literal en transcripción
                    ),
                )
                return (respuesta.text or "").strip()
            except Exception as exc:
                ultimo_error = exc
                msg = str(exc)
                es_503 = any(token in msg for token in ("503", "UNAVAILABLE"))
                es_429 = any(token in msg for token in ("429", "RESOURCE_EXHAUSTED"))
                es_404 = any(token in msg for token in ("404", "NOT_FOUND"))
                if not (es_503 or es_429 or es_404):
                    raise
                if es_404:
                    break
                if intento < intentos_este_modelo:
                    espera = (
                        3.0 * intento
                        if es_503
                        else _extraer_espera_de_error(msg, espera_default=12.0 * intento)
                    )
                    aviso = (
                        f"Modelo {modelo_actual} con alta demanda (intento {intento}/{intentos_este_modelo}). "
                        f"Esperando {espera:.1f}s..."
                    )
                    if on_progress:
                        on_progress(aviso)
                    else:
                        print(f"    [Rate limit] {aviso}")
                    time.sleep(espera)
                else:
                    aviso = f"Modelo {modelo_actual} saturado; cambiando a modelo de respaldo..."
                    if on_progress:
                        on_progress(aviso)
                    else:
                        print(f"    [Fallback] {aviso}")

    if ultimo_error is not None:
        raise ultimo_error
    return ""


def _requiere_ocr_multimodal(
    texto_nativo: str,
    umbral_caracteres: int = UMBRAL_CARACTERES_DEFAULT,
    forzar_multimodal: bool = False,
) -> bool:
    """
    Determina si la página debe procesarse con el modelo multimodal con visión.

    Criterios:
    - Si el usuario activó `forzar_multimodal=True` (útil cuando un PDF digital
      tiene anotaciones manuscritas encima o tablas visuales complejas).
    - Si la cantidad de caracteres alfanuméricos extraídos es menor al umbral
      configurado (típico de páginas escaneadas o imágenes incrustadas).
    """
    if forzar_multimodal:
        return True

    solo_alfanumerico = re.sub(r"\W+", "", texto_nativo)
    return len(solo_alfanumerico) < umbral_caracteres


def extraer_paginas_pdf(
    ruta_pdf: str | Path,
    umbral_caracteres: int = UMBRAL_CARACTERES_DEFAULT,
    forzar_multimodal: bool = False,
    modelo_gemini: str = MODELO_GEMINI_DEFAULT,
    dpi: int = DPI_RENDER_DEFAULT,
    max_paginas: int | None = None,
    pausa_entre_vlm_seg: float = PAUSA_FREE_TIER_SEG,
    on_progress: Callable[[str], None] | None = None,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """
    Procesa un PDF página por página y devuelve una lista estructurada lista
    para indexar en ChromaDB (Hito 2).

    Args:
        ruta_pdf: Ruta al archivo PDF del pliego licitatorio.
        umbral_caracteres: Mínimo de caracteres alfanuméricos para considerar
            que una página tiene texto nativo válido.
        forzar_multimodal: Si es True, procesa todas las páginas con Gemini Vision
            (recomendado si hay anotaciones manuscritas sobre texto digital).
        modelo_gemini: Nombre del modelo multimodal de Gemini a utilizar.
        dpi: Resolución de renderizado para páginas enviadas a visión.
        max_paginas: Opcional. Limita cuántas páginas procesar (útil para pruebas rápidas).
        verbose: Si es True, imprime el progreso por consola.

    Returns:
        Lista de diccionarios con el esquema:
        [
            {
                "pagina": 1,
                "tipo_extraccion": "texto_nativo" | "ocr_multimodal",
                "contenido_markdown": "..."
            },
            ...
        ]
    """
    pdf_path = Path(ruta_pdf)
    if not pdf_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo PDF: {pdf_path}")

    resultados: list[dict[str, Any]] = []
    # El cliente de Gemini se instancia de forma diferida (lazy):
    # si todas las páginas son digitales nativas, ni siquiera exige API key.
    cliente_gemini: genai.Client | None = None
    ultima_llamada_vlm: float = 0.0

    with pymupdf.open(pdf_path) as documento:
        total_paginas = len(documento)
        limite = min(total_paginas, max_paginas) if max_paginas else total_paginas

        if verbose:
            print(f"[Ingesta PDF] Archivo: {pdf_path.name} | Páginas a procesar: {limite}/{total_paginas}")

        for indice in range(limite):
            numero_pagina = indice + 1  # Numeración humana (1-based) para citas
            pagina = documento[indice]

            texto_raw = pagina.get_text("text") or ""
            texto_limpio = _limpiar_texto_nativo(texto_raw)

            if _requiere_ocr_multimodal(
                texto_nativo=texto_limpio,
                umbral_caracteres=umbral_caracteres,
                forzar_multimodal=forzar_multimodal,
            ):
                # Pausa preventiva entre llamadas VLM para no exceder 15 RPM del Free Tier
                if ultima_llamada_vlm > 0 and pausa_entre_vlm_seg > 0:
                    transcurrido = time.monotonic() - ultima_llamada_vlm
                    restante = pausa_entre_vlm_seg - transcurrido
                    if restante > 0:
                        time.sleep(restante)

                msg_prog = f"Página {numero_pagina}/{limite}: transcribiendo con Gemini Vision ({modelo_gemini})..."
                if on_progress:
                    on_progress(msg_prog)
                elif verbose:
                    print(f"  - {msg_prog}")

                if cliente_gemini is None:
                    cliente_gemini = _crear_cliente_gemini()

                contenido_md = _transcribir_pagina_con_gemini(
                    page=pagina,
                    client=cliente_gemini,
                    modelo=modelo_gemini,
                    dpi=dpi,
                    on_progress=on_progress,
                )
                ultima_llamada_vlm = time.monotonic()
                tipo_extraccion = "ocr_multimodal"
            else:
                if verbose and not on_progress:
                    print(f"  - Página {numero_pagina}: texto nativo detectado (PyMuPDF).")
                contenido_md = texto_limpio
                tipo_extraccion = "texto_nativo"

            resultados.append(
                {
                    "pagina": numero_pagina,
                    "tipo_extraccion": tipo_extraccion,
                    "contenido_markdown": contenido_md,
                }
            )

    return resultados


def guardar_extraccion_json(
    paginas: list[dict[str, Any]],
    ruta_salida: str | Path,
) -> Path:
    """Guarda el resultado de la extracción en un archivo JSON UTF-8 legible."""
    salida = Path(ruta_salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    with salida.open("w", encoding="utf-8") as archivo:
        json.dump(paginas, archivo, ensure_ascii=False, indent=2)
    return salida


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LicitIA-EPP (Hito 1) - Ingesta multimodal de pliegos licitatorios en PDF."
    )
    parser.add_argument(
        "ruta_pdf",
        type=str,
        help="Ruta al archivo PDF del pliego a procesar (ej: data/pliegos/pliego.pdf).",
    )
    parser.add_argument(
        "--umbral",
        type=int,
        default=UMBRAL_CARACTERES_DEFAULT,
        help=f"Mínimo de caracteres alfanuméricos para texto nativo (default: {UMBRAL_CARACTERES_DEFAULT}).",
    )
    parser.add_argument(
        "--forzar-vlm",
        action="store_true",
        help="Fuerza el uso de Gemini Vision en todas las páginas (útil si hay notas manuscritas).",
    )
    parser.add_argument(
        "--max-paginas",
        type=int,
        default=None,
        help="Procesa solo las primeras N páginas (ideal para pruebas rápidas y cuidar cuota de API).",
    )
    parser.add_argument(
        "--salida-json",
        type=str,
        default=None,
        help="Ruta opcional para guardar la salida JSON (ej: data/salidas/pliego_extraido.json).",
    )
    return parser


if __name__ == "__main__":
    args = _construir_parser().parse_args()

    paginas_extraidas = extraer_paginas_pdf(
        ruta_pdf=args.ruta_pdf,
        umbral_caracteres=args.umbral,
        forzar_multimodal=args.forzar_vlm,
        max_paginas=args.max_paginas,
        verbose=True,
    )

    print("\n" + "=" * 70)
    print(f"RESUMEN DE EXTRACCIÓN ({len(paginas_extraidas)} páginas procesadas)")
    print("=" * 70)

    for item in paginas_extraidas:
        preview = item["contenido_markdown"][:220].replace("\n", " ")
        print(
            f"\n[Página {item['pagina']}] "
            f"Método: {item['tipo_extraccion']} | "
            f"Caracteres: {len(item['contenido_markdown'])}"
        )
        print(f"Vista previa: {preview}...")

    if args.salida_json:
        ruta_guardada = guardar_extraccion_json(paginas_extraidas, args.salida_json)
        print(f"\nResultado guardado en: {ruta_guardada}")
