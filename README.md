# 🦺 LicitIA-EPP

**Sistema Multimodal con RAG, Visión por Computadora (YOLOv8) y Orquestación MCP para el Análisis de Pliegos Licitatorios y Auditoría Visual de Elementos de Protección Personal (EPP)**

> Prototipo Tecnológico — Trabajo Final de Grado · Licenciatura en Inteligencia Artificial y Robótica (Universidad Siglo 21)  
> **Autor:** Tiziano Caputo

---

## 📌 Problema que Resuelve

En procesos de licitación pública y privada de obras o servicios operativos, los equipos técnicos enfrentan dos cuellos de botella críticos:
1. **Análisis documental complejo y heterogéneo:** Pliegos extensos en PDF que combinan páginas digitales nativas con anexos escaneados, tablas técnicas, sellos y anotaciones manuscritas, donde una omisión o alucinación sin cita verificable puede invalidar una oferta.
2. **Brecha entre pliego y seguridad en campo:** Falta de conexión automatizada entre las cláusulas de Higiene y Seguridad exigidas en el documento (Ley Nacional 19.587, Dec. 911/96, Res. SRT 299/11) y la verificación visual efectiva de EPP en cuadrillas operativas.

**LicitIA-EPP** unifica ambos flujos en una arquitectura modular en Python con trazabilidad estricta por página e interoperabilidad mediante **Model Context Protocol (MCP)**.

---

## 🏗️ Arquitectura Modular

```text
[Pliego PDF] ──► 1. Ingesta Multimodal Híbrida (src/ingesta_pdf.py)
                    ├─ Capa de texto nativa ──► PyMuPDF (extracción local rápida)
                    └─ Escaneado / Manuscrito ─► Gemini Vision (200 DPI → Markdown)
                          │
                          ▼
                 2. Motor RAG & Extracción Estructurada (src/rag_pliegos.py)
                    ├─ Chunking con solapamiento ──► ChromaDB (embeddings locales + similitud coseno)
                    ├─ Consultas RAG con citas verificables por página
                    └─ Structured Outputs validados con Pydantic (FichaLicitacion + ExigenciaEPP)
                          │
[Foto Cuadrilla] ──► 3. Auditoría Visual de EPP (src/vision_epp.py) ◄── Cruce normativo / pliego
                          ├─ Inferencia Ultralytics YOLOv8 + OpenCV
                          ├─ Normalización multiclase de EPP (casco, arnés, guantes, gafas, chaleco, calzado)
                          └─ ReporteAuditoriaEPP + Imagen anotada + Clasificación de riesgo
                          │
                          ▼
                 4. Orquestación e Interfaz
                    ├─ Servidor FastMCP (src/mcp_server.py): 5 herramientas MCP tipadas
                    ├─ Módulo Sourcing B2B & Presupuestación Excel (src/sourcing/)
                    └─ Interfaz Web Interactiva en Streamlit (app.py)
```

---

## 🛠️ Stack Tecnológico

- **Lenguaje:** Python 3.11+
- **Ingesta Multimodal & LLM:** `PyMuPDF (fitz)` + `google-genai` (Gemini Multimodal & Structured Outputs)
- **RAG & Validación de Datos:** `ChromaDB` + `Pydantic v2`
- **Visión por Computadora:** `Ultralytics YOLOv8` + `OpenCV` + `Pillow`
- **Protocolo de Agentes:** `FastMCP 2.0` (transporte `stdio`)
- **Automatización B2B & Reportes:** `HTTPX`, `BeautifulSoup4`, `Playwright`, `OpenPyXL`
- **Frontend & Testing:** `Streamlit` + `Pytest`

---

## 🚀 Instalación y Uso Local

```bash
# 1. Crear y activar entorno virtual
python -m venv .venv
.venv\Scripts\activate   # En Windows

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Configurar variables de entorno
copy .env.example .env
# Completar GEMINI_API_KEY (y opcionalmente SERPER_API_KEY para búsqueda B2B)

# 4. Iniciar la aplicación web en Streamlit
streamlit run app.py
```

### Ejecutar Suite de Pruebas Automatizadas

```bash
pytest
```

### Ejecutar Servidor MCP (`stdio`)

```bash
python -m src.mcp_server
```

---

## 🔒 Privacidad, Hardening MCP & AI Security

El sistema aplica controles defensivos alineados con **OWASP Top 10 for LLM Applications** y seguridad en arquitecturas agénticas (**MCP Hardening**), implementados en `src/security.py` y verificados con `tests/test_ai_security.py`:

- **Confinamiento de archivos (*Directory Sandboxing* & Anti-Path Traversal):** Todas las herramientas expuestas por el servidor `FastMCP` (`src/mcp_server.py`) validan rutas canónicas resueltas (`Path.resolve()` + `is_relative_to()`), bloqueando escapes fuera de `data/`, acceso a `.env`/credenciales, extensiones no autorizadas e inyecciones de ruta en identificadores `pliego_id`.
- **Mitigación de *Indirect Prompt Injection* en PDFs/RAG:** El motor RAG (`src/rag_pliegos.py`) limpia caracteres Unicode invisibles/BiDi utilizados para ocultar payloads en documentos de terceros, neutraliza intentos de escape de etiquetas y aísla todo texto documental dentro de delimitadores `<documento_no_confiable>` gobernados por `system_instruction` de solo-datos.
- **Protección Anti-SSRF en Sourcing B2B:** El enriquecimiento web asíncrono (`src/sourcing/sourcing_b2b.py`) valida esquemas, hosts e IPs antes del fetch y tras redirecciones HTTP (`301/302`), bloqueando `localhost`, redes privadas RFC1918 y endpoints de Cloud Metadata (`169.254.169.254`, `metadata.google.internal`).
- **Higiene de secretos:** El repositorio excluye por diseño (`.gitignore`) cualquier documento licitatorio real (`data/pliegos/`), bases vectoriales generadas (`data/chroma_db/`), reportes presupuestarios (`data/salidas/`), sesiones locales y credenciales (`.env`).
