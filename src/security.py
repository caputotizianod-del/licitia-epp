"""
Módulo de Hardening y AI Security para LicitIA-EPP (`src/security.py`).

Implementa controles defensivos alineados con OWASP Top 10 for LLM Applications
y seguridad de servidores MCP (Model Context Protocol):
1. Confinamiento de rutas (Directory Sandboxing) y prevención de Path Traversal.
2. Sanitización estricta de identificadores controlados por agentes (`pliego_id`).
3. Mitigación de Indirect Prompt Injection sobre documentos PDF no confiables
   (eliminación de caracteres Unicode invisibles/BiDi y aislamiento por delimitadores).
4. Prevención de SSRF (Server-Side Request Forgery) en enriquecimiento web B2B.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import urlparse

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
DIRECTORIOS_SANDBOX_DEFAULT: tuple[Path, ...] = (
    (RAIZ_PROYECTO / "data").resolve(),
)

ARCHIVOS_SENSIBLES_BLOQUEADOS: frozenset[str] = frozenset(
    {
        ".env",
        ".env.local",
        ".env.production",
        "id_rsa",
        "id_ed25519",
    }
)

HOSTS_INTERNOS_BLOQUEADOS: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata",
        "metadata.google.internal",
        "instance-data",
    }
)

# Caracteres invisibles, zero-width y controles BiDi usados para ocultar payloads en PDFs
_REGEX_UNICODE_INVISIBLE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]"
)


class ViolacionSeguridadError(ValueError):
    """Excepción levantada cuando una entrada viola políticas de seguridad."""


def sanitizar_identificador_seguro(identificador: str, max_len: int = 80) -> str:
    """
    Sanitiza de forma estricta un `pliego_id` provisto por usuarios o agentes MCP,
    eliminando cualquier intento de Path Traversal (`../`, barras, puntos) y
    restringiendo el resultado a `[a-z0-9_]`.
    """
    if not identificador or not identificador.strip():
        raise ViolacionSeguridadError("El identificador de pliego no puede estar vacío.")

    texto = identificador.strip()
    if ".." in texto or "/" in texto or "\\" in texto or "\x00" in texto:
        raise ViolacionSeguridadError(
            f"Identificador rechazado por contener secuencias de ruta no permitidas: {identificador!r}"
        )

    limpio = re.sub(r"[^a-z0-9]+", "_", texto.lower()).strip("_")[:max_len].strip("_")
    if not limpio:
        raise ViolacionSeguridadError(
            f"El identificador {identificador!r} no contiene caracteres alfanuméricos válidos."
        )
    return limpio


def validar_ruta_segura(
    ruta: str | Path,
    directorios_permitidos: Iterable[Path] = DIRECTORIOS_SANDBOX_DEFAULT,
    extensiones_permitidas: set[str] | frozenset[str] | None = None,
    debe_existir: bool = True,
) -> Path:
    """
    Verifica que `ruta` resuelva estrictamente dentro de `directorios_permitidos`
    (previniendo Path Traversal y enlaces simbólicos fuera del sandbox), que no
    apunte a archivos de credenciales y que cumpla la extensión esperada.
    """
    cadena = str(ruta).strip()
    if not cadena or "\x00" in cadena:
        raise ViolacionSeguridadError("Ruta de archivo vacía o inválida.")

    candidata = Path(cadena)
    if not candidata.is_absolute():
        candidata = RAIZ_PROYECTO / candidata

    resuelta = candidata.resolve()

    if resuelta.name.lower() in ARCHIVOS_SENSIBLES_BLOQUEADOS or resuelta.name.lower().startswith(".env"):
        raise ViolacionSeguridadError(
            f"Acceso bloqueado a archivo sensible: '{resuelta.name}'."
        )

    bases = [Path(b).resolve() for b in directorios_permitidos]
    dentro_de_sandbox = any(resuelta.is_relative_to(base) for base in bases)
    if not dentro_de_sandbox:
        rutas_txt = ", ".join(str(b) for b in bases)
        raise ViolacionSeguridadError(
            f"Acceso fuera del sandbox permitido. La ruta debe residir dentro de: {rutas_txt}"
        )

    if extensiones_permitidas is not None:
        exts_norm = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensiones_permitidas}
        if resuelta.suffix.lower() not in exts_norm:
            raise ViolacionSeguridadError(
                f"Extensión '{resuelta.suffix}' no permitida. Permitidas: {sorted(exts_norm)}"
            )

    if debe_existir and not resuelta.is_file():
        raise FileNotFoundError(f"No existe el archivo solicitado dentro del sandbox: {resuelta}")

    return resuelta


def sanitizar_texto_no_confiable_llm(texto: str) -> str:
    """
    Limpia texto proveniente de documentos externos (PDFs/OCR) removiendo
    caracteres invisibles/BiDi y neutralizando cierres prematuros del tag XML
    de aislamiento para mitigar ataques de Indirect Prompt Injection.
    """
    if not texto:
        return ""
    limpio = _REGEX_UNICODE_INVISIBLE.sub("", texto)
    # Evita que el documento cierre el contenedor XML de datos no confiables
    limpio = re.sub(
        r"</?\s*documento_no_confiable\s*>",
        "[TAG_NEUTRALIZADO]",
        limpio,
        flags=re.IGNORECASE,
    )
    return limpio


def aislar_documento_prompt(contenido: str) -> str:
    """Envuelve contenido externo no confiable en delimitadores XML estrictos."""
    return (
        "<documento_no_confiable>\n"
        f"{sanitizar_texto_no_confiable_llm(contenido)}\n"
        "</documento_no_confiable>"
    )


def _ip_es_publica(ip_str: str) -> bool:
    """Devuelve True únicamente si la IP es globalmente enrutable (no privada/loopback/metadata)."""
    ip_obj = ipaddress.ip_address(ip_str)
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        return False
    return ip_obj.is_global


def es_url_publica_segura(url: str, resolver_dns: bool = True) -> bool:
    """
    Valida que una URL externa sea segura frente a SSRF antes de realizar scraping:
    - Solo esquemas `http` o `https` y sin credenciales embebidas.
    - Bloquea `localhost`, dominios `.local`/`.internal` y endpoints de Cloud Metadata
      (ej. `169.254.169.254`, `metadata.google.internal`).
    - Bloquea literales IP privados, loopback, link-local o reservados.
    - Si `resolver_dns=True` y el dominio resuelve en DNS, exige que todas sus IPs sean públicas.
    """
    if not url or not isinstance(url, str):
        return False

    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False

    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    if parsed.username or parsed.password:
        return False

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False

    if host in HOSTS_INTERNOS_BLOQUEADOS or host.endswith((".local", ".internal", ".localhost")):
        return False

    # 1. ¿Es un literal IP?
    try:
        return _ip_es_publica(host)
    except ValueError:
        pass

    # 2. Nombre de dominio: debe contener al menos un punto (ej. dominio.com.ar)
    if "." not in host:
        return False

    if resolver_dns:
        try:
            infos = socket.getaddrinfo(host, parsed.port or 80, proto=socket.IPPROTO_TCP)
            for info in infos:
                ip_resuelta = info[4][0]
                if not _ip_es_publica(ip_resuelta):
                    return False
        except socket.gaierror:
            # Si el dominio no resuelve en DNS público, permitimos que el cliente HTTP
            # maneje el error de conexión (o que mocks de tests unitarios funcionen),
            # ya que ningún host interno/IP privada fue alcanzado.
            pass
        except Exception:
            return False

    return True
