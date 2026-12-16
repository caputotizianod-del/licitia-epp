"""
Motor de envío automático en cola por WhatsApp Web con Playwright y control anti-bloqueo.

Características:
- Usa `launch_persistent_context` apuntando a `.whatsapp_session/` para conservar
  la sesión de WhatsApp Web entre ejecuciones (si no está logueado, abre Chromium
  visible y espera a que el usuario escanee el código QR).
- Recorre la cola de proveedores (`ProveedorB2B`), normaliza cada teléfono al
  formato argentino `549...`, navega a `https://web.whatsapp.com/send?phone=...&text=...`
  y dispara el envío con selectores resilientes (ES/EN + fallback a `Enter`).
- Detecta números sin cuenta de WhatsApp activa (modal de número inválido),
  los registra como `Sin WhatsApp` y continúa la cola sin interrumpirse.
- Inserta pausas aleatorias anti-ban (`delay_min` a `delay_max` segundos) entre envíos.

Requisito único de instalación del navegador (primera vez):
    playwright install chromium
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from src.schemas.sourcing import ProveedorB2B, RegistroEnvioWhatsApp
from src.sourcing.sourcing_b2b import normalizar_telefono_whatsapp_ar

CARPETA_SESION_WHATSAPP_DEFAULT = Path(".whatsapp_session")

# Selectores resilientes de WhatsApp Web (soportan interfaz en español e inglés)
SELECTORES_SESION_ACTIVA: tuple[str, ...] = (
    "#pane-side",
    'div[data-testid="chat-list"]',
    'div[aria-label="Lista de chats"]',
    'div[aria-label="Chat list"]',
)

SELECTORES_MODAL_INVALIDO: tuple[str, ...] = (
    'div[data-animate-modal-popup="true"]',
    'div[role="dialog"]',
)

PATRONES_NUMERO_INVALIDO: tuple[str, ...] = (
    "el número de teléfono compartido a través de la dirección url no es válido",
    "el numero de telefono compartido a traves de la direccion url no es valido",
    "phone number shared via url is invalid",
    "número de teléfono no es válido",
    "no está en whatsapp",
    "isn't on whatsapp",
)

SELECTORES_BOTON_ENVIAR: tuple[str, ...] = (
    'button[data-testid="compose-btn-send"]',
    'button[aria-label="Enviar"]',
    'button[aria-label="Send"]',
    'span[data-icon="send"]',
    'span[data-icon="wds-ic-send-filled"]',
)

SELECTORES_CAJA_MENSAJE: tuple[str, ...] = (
    'footer div[contenteditable="true"][role="textbox"]',
    'div[data-testid="conversation-compose-box-input"]',
    'footer div[contenteditable="true"]',
)

SELECTORES_QR: tuple[str, ...] = (
    'canvas[aria-label*="QR" i]',
    'canvas[aria-label*="Scan" i]',
    'canvas[aria-label*="Escanea" i]',
    'div[data-ref] canvas',
    'div[data-testid="qrcode"] canvas',
    'div[data-testid="qrcode"]',
    'div[data-ref]',
    "canvas",
)


def _timestamp_actual() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _buscar_primer_elemento_visible(page: Any, selectores: tuple[str, ...]) -> Any | None:
    """Devuelve el primer locator visible que coincida con la lista de selectores."""
    for selector in selectores:
        try:
            locator = page.locator(selector).first
            if locator.is_visible():
                return locator
        except Exception:
            continue
    return None


def _detectar_numero_sin_whatsapp(page: Any) -> bool:
    """Detecta si WhatsApp Web mostró el cartel de número inválido / sin WhatsApp."""
    for selector in SELECTORES_MODAL_INVALIDO:
        try:
            locator = page.locator(selector).first
            if locator.is_visible():
                texto = (locator.inner_text() or "").strip().lower()
                if any(patron in texto for patron in PATRONES_NUMERO_INVALIDO):
                    return True
        except Exception:
            continue
    return False


def _capturar_qr_png(page: Any) -> bytes | None:
    """
    Captura en PNG el código QR de WhatsApp Web (o la pantalla completa como fallback)
    para poder mostrarlo directamente en la interfaz de Streamlit.
    """
    locator_qr = _buscar_primer_elemento_visible(page, SELECTORES_QR)
    if locator_qr is not None:
        try:
            # Pequeño margen blanco alrededor del QR mejora la lectura con la cámara
            return locator_qr.screenshot(type="png")
        except Exception:
            pass
    try:
        return page.screenshot(type="png")
    except Exception:
        return None


def _esperar_sesion_whatsapp(
    page: Any,
    timeout_qr_seg: int = 120,
    on_progress: Callable[[str], None] | None = None,
    on_qr: Callable[[bytes | None], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    """
    Verifica si WhatsApp Web ya tiene sesión activa o espera a que el usuario
    escanee el código QR dentro de `timeout_qr_seg`.
    """
    page.goto("https://web.whatsapp.com", wait_until="domcontentloaded")
    inicio = time.monotonic()
    aviso_enviado = False
    ultimo_qr_ts = 0.0

    while (time.monotonic() - inicio) < timeout_qr_seg:
        if _buscar_primer_elemento_visible(page, SELECTORES_SESION_ACTIVA) is not None:
            if on_qr:
                on_qr(None)
            return True
        if not aviso_enviado:
            if on_progress:
                on_progress(
                    "Sesión de WhatsApp Web no iniciada. Escaneá el código QR debajo "
                    "(o en la ventana de Chromium) para comenzar la cola de envíos..."
                )
            aviso_enviado = True
        ahora = time.monotonic()
        if on_qr and (ultimo_qr_ts == 0.0 or (ahora - ultimo_qr_ts) >= 3.0):
            qr_png = _capturar_qr_png(page)
            if qr_png:
                on_qr(qr_png)
            ultimo_qr_ts = ahora
        sleep_fn(1.0)

    sesion_ok = _buscar_primer_elemento_visible(page, SELECTORES_SESION_ACTIVA) is not None
    if on_qr:
        on_qr(None)
    return sesion_ok


def _enviar_mensaje_en_chat(
    page: Any,
    telefono_norm: str,
    mensaje: str,
    timeout_chat_seg: int = 25,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str, str]:
    """
    Abre el chat directo con el texto precargado, espera carga del compositor
    o cartel de número inválido, dispara el envío y verifica la salida.

    Returns:
        Tupla `(estado, detalle)` donde estado es `"Enviado"`, `"Sin WhatsApp"` o `"Error/Timeout"`.
    """
    url_chat = (
        f"https://web.whatsapp.com/send?phone={telefono_norm}"
        f"&text={quote(mensaje.strip(), safe='')}"
    )
    page.goto(url_chat, wait_until="domcontentloaded")

    inicio = time.monotonic()
    boton_enviar = None
    caja_mensaje = None

    while (time.monotonic() - inicio) < timeout_chat_seg:
        if _detectar_numero_sin_whatsapp(page):
            return ("Sin WhatsApp", "WhatsApp Web indicó que el número no tiene cuenta activa.")

        boton_enviar = _buscar_primer_elemento_visible(page, SELECTORES_BOTON_ENVIAR)
        caja_mensaje = _buscar_primer_elemento_visible(page, SELECTORES_CAJA_MENSAJE)
        if boton_enviar is not None or caja_mensaje is not None:
            break
        sleep_fn(0.5)

    if _detectar_numero_sin_whatsapp(page):
        return ("Sin WhatsApp", "WhatsApp Web indicó que el número no tiene cuenta activa.")

    if boton_enviar is None and caja_mensaje is None:
        return (
            "Error/Timeout",
            f"No cargó el cuadro de chat tras {timeout_chat_seg}s.",
        )

    try:
        # Pausa breve natural antes de presionar enviar
        sleep_fn(0.8)
        if boton_enviar is not None:
            boton_enviar.click()
        elif caja_mensaje is not None:
            caja_mensaje.click()
            page.keyboard.press("Enter")

        # Breve espera para asegurar que el mensaje salga del navegador
        sleep_fn(1.5)
        return ("Enviado", f"Mensaje despachado a +{telefono_norm}.")
    except Exception as exc:
        return ("Error/Timeout", f"Error al disparar el envío: {exc}")


def enviar_cola_whatsapp(
    destinatarios: list[ProveedorB2B | dict[str, Any]],
    delay_min: int = 8,
    delay_max: int = 16,
    session_dir: str | Path = CARPETA_SESION_WHATSAPP_DEFAULT,
    timeout_qr_seg: int = 120,
    timeout_chat_seg: int = 25,
    on_progress: Callable[[str], None] | None = None,
    on_registro: Callable[[RegistroEnvioWhatsApp, int, int], None] | None = None,
    on_qr: Callable[[bytes | None], None] | None = None,
    playwright_factory: Callable[[], Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[RegistroEnvioWhatsApp]:
    """
    Envía automáticamente en cola los borradores de cotización por WhatsApp Web
    a una lista de proveedores B2B, respetando pausas aleatorias anti-bloqueo.

    Args:
        destinatarios: Lista de `ProveedorB2B` (o dicts equivalentes) seleccionados.
        delay_min: Pausa mínima en segundos entre envíos consecutivos (default: 8).
        delay_max: Pausa máxima en segundos entre envíos consecutivos (default: 16).
        session_dir: Carpeta persistente de perfil Chromium (default: `.whatsapp_session/`).
        timeout_qr_seg: Tiempo máximo en segundos para esperar escaneo de QR si no hay sesión.
        timeout_chat_seg: Timeout en segundos por cada chat individual.
        on_progress: Callback opcional de mensajes de estado en vivo.
        on_registro: Callback opcional `(registro, indice_1based, total)` tras cada proveedor.
        playwright_factory: Inyección opcional para tests mockeados (default: `sync_playwright`).
        sleep_fn: Función de espera inyectable (default: `time.sleep`).

    Returns:
        Lista de `RegistroEnvioWhatsApp` con el estado final de cada destinatario.
    """
    proveedores = [
        p if isinstance(p, ProveedorB2B) else ProveedorB2B.model_validate(p)
        for p in destinatarios
    ]
    if not proveedores:
        return []

    if delay_min < 0 or delay_max < delay_min:
        raise ValueError("`delay_min` debe ser >= 0 y `delay_max` debe ser >= `delay_min`.")

    ruta_sesion = Path(session_dir)
    ruta_sesion.mkdir(parents=True, exist_ok=True)

    if playwright_factory is None:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise RuntimeError(
                "Playwright no está instalado. Ejecutá `pip install playwright` "
                "y luego `playwright install chromium`."
            ) from exc
        playwright_factory = sync_playwright

    registros: list[RegistroEnvioWhatsApp] = []
    total = len(proveedores)

    # Pre-validamos si hay al menos un teléfono válido antes de abrir el navegador
    telefonos_norm = [
        normalizar_telefono_whatsapp_ar(p.contacto_telefono_whatsapp)
        for p in proveedores
    ]
    if not any(telefonos_norm):
        for idx, prov in enumerate(proveedores, start=1):
            reg = RegistroEnvioWhatsApp(
                razon_social_o_nombre=prov.razon_social_o_nombre,
                rubro_relacionado=prov.rubro_relacionado,
                telefono_original=prov.contacto_telefono_whatsapp,
                telefono_normalizado=None,
                estado="Sin teléfono válido",
                detalle="No se detectó un número móvil argentino válido para WhatsApp.",
                timestamp=_timestamp_actual(),
            )
            registros.append(reg)
            if on_registro:
                on_registro(reg, idx, total)
        return registros

    if on_progress:
        on_progress(
            f"Iniciando Chromium persistente en `{ruta_sesion}` para {total} destinatario(s)..."
        )

    with playwright_factory() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=str(ruta_sesion),
            headless=False,
            viewport={"width": 1280, "height": 860},
        )
        try:
            page = context.pages[0] if context.pages else context.new_page()

            sesion_ok = _esperar_sesion_whatsapp(
                page=page,
                timeout_qr_seg=timeout_qr_seg,
                on_progress=on_progress,
                on_qr=on_qr,
                sleep_fn=sleep_fn,
            )
            if not sesion_ok:
                for idx, prov in enumerate(proveedores, start=1):
                    reg = RegistroEnvioWhatsApp(
                        razon_social_o_nombre=prov.razon_social_o_nombre,
                        rubro_relacionado=prov.rubro_relacionado,
                        telefono_original=prov.contacto_telefono_whatsapp,
                        telefono_normalizado=telefonos_norm[idx - 1],
                        estado="Error/Timeout",
                        detalle=f"No se completó el inicio de sesión QR en {timeout_qr_seg}s.",
                        timestamp=_timestamp_actual(),
                    )
                    registros.append(reg)
                    if on_registro:
                        on_registro(reg, idx, total)
                return registros

            if on_progress:
                on_progress("Sesión de WhatsApp Web activa. Comenzando cola de envíos...")

            envios_realizados = 0
            for idx, (prov, tel_norm) in enumerate(zip(proveedores, telefonos_norm), start=1):
                if not tel_norm:
                    reg = RegistroEnvioWhatsApp(
                        razon_social_o_nombre=prov.razon_social_o_nombre,
                        rubro_relacionado=prov.rubro_relacionado,
                        telefono_original=prov.contacto_telefono_whatsapp,
                        telefono_normalizado=None,
                        estado="Sin teléfono válido",
                        detalle="Teléfono ausente o no compatible con WhatsApp Argentina.",
                        timestamp=_timestamp_actual(),
                    )
                    registros.append(reg)
                    if on_registro:
                        on_registro(reg, idx, total)
                    continue

                if on_progress:
                    on_progress(
                        f"[{idx}/{total}] Enviando cotización a {prov.razon_social_o_nombre} (+{tel_norm})..."
                    )

                estado, detalle = _enviar_mensaje_en_chat(
                    page=page,
                    telefono_norm=tel_norm,
                    mensaje=prov.borrador_pedido_cotizacion,
                    timeout_chat_seg=timeout_chat_seg,
                    sleep_fn=sleep_fn,
                )
                reg = RegistroEnvioWhatsApp(
                    razon_social_o_nombre=prov.razon_social_o_nombre,
                    rubro_relacionado=prov.rubro_relacionado,
                    telefono_original=prov.contacto_telefono_whatsapp,
                    telefono_normalizado=tel_norm,
                    estado=estado,  # type: ignore[arg-type]
                    detalle=detalle,
                    timestamp=_timestamp_actual(),
                )
                registros.append(reg)
                if on_registro:
                    on_registro(reg, idx, total)

                if estado == "Enviado":
                    envios_realizados += 1

                # Pausa aleatoria anti-bloqueo entre destinatarios (excepto tras el último)
                if idx < total and any(telefonos_norm[idx:]):
                    pausa = round(random.uniform(delay_min, delay_max), 1)
                    if on_progress:
                        on_progress(
                            f"Pausa anti-bloqueo de {pausa:.1f}s antes del siguiente proveedor..."
                        )
                    sleep_fn(pausa)
        finally:
            context.close()

    return registros
