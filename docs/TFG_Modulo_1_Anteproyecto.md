# TRABAJO FINAL DE GRADO — MÓDULO 1: ANTEPROYECTO Y PLAN DE TRABAJO

---

## 1. Carátula y Ficha Técnica

| Campo | Detalle |
| :--- | :--- |
| **Institución** | Universidad Siglo 21 (Argentina) |
| **Carrera** | Licenciatura en Inteligencia Artificial y Robótica |
| **Modalidad / Tipo de Producto** | Prototipado Tecnológico |
| **Línea Temática** | Inteligencia Artificial Aplicada / Automatización Inteligente de Procesos |
| **Título del Proyecto** | **LicitIA-EPP: Prototipo de Sistema Multimodal con RAG, Visión por Computadora (YOLOv8) y Orquestación MCP para el Análisis de Pliegos Licitatorios y la Auditoría Visual de Elementos de Protección Personal** |
| **Autor** | Tiziano Dante Caputo Flores |
| **Legajo** | *[Completar Legajo]* |
| **Tutor / Director de TFG** | *[Completar Nombre y Apellido del Tutor]* |
| **Año** | 2026 |

---

## 2. Planteamiento del Problema y Justificación

### 2.1. Contexto Operativo Real
En los procesos de contratación pública y privada en la República Argentina —tales como licitaciones, compulsas abreviadas y concursos de precios para servicios de mantenimiento, obra menor, poda en altura o provisión técnica— las organizaciones oferentes y contratantes deben procesar **pliegos de bases y condiciones** habitualmente extensos y heterogéneos. En la práctica cotidiana, estos documentos llegan en formato PDF combinando páginas digitales nativas con anexos escaneados de baja calidad, tablas de especificaciones técnicas, sellos institucionales y anotaciones manuscritas.

De forma complementaria, cuando los pliegos involucran tareas operativas de campo con riesgo laboral (por ejemplo, poda en altura superior a 2 metros, trabajos de albañilería u obra menor, o intervenciones con riesgo eléctrico), los documentos contractuales y la normativa vigente de higiene y seguridad laboral argentina —en particular la **Ley Nacional 19.587**, el **Decreto 911/96**, el **Decreto 351/79** y las **Resoluciones SRT 299/11 y 3068/14**— exigen el uso obligatorio de **Elementos de Protección Personal (EPP)** específicos (casco, arnés anticaídas, guantes, gafas de seguridad, calzado de seguridad y chaleco reflectivo). Sin embargo, en la operación diaria existe una brecha marcada entre lo que exige el documento licitatorio y la verificación efectiva en campo sobre las cuadrillas operativas.

### 2.2. Limitaciones de los Métodos Manuales y Herramientas Tradicionales
El abordaje tradicional de ambos procesos presenta deficiencias críticas:
- **Revisión documental manual lenta y propensa a omisiones:** La lectura manual de decenas o cientos de páginas para detectar presupuestos oficiales, plazos de entrega, plazos de mantenimiento de oferta, requisitos excluyentes y cláusulas de seguridad insume horas técnicas de alto costo y expone a la organización a errores que derivan en la inadmisibilidad de ofertas o incumplimientos contractuales.
- **Falta de trazabilidad verificable y riesgo de alucinación en herramientas genéricas:** Los sistemas de OCR tradicionales pierden la estructura de tablas y fallan frente a anotaciones manuscritas; por otro lado, el uso directo de modelos de lenguaje sin recuperación fundamentada ni esquemas estrictos dificulta auditar en qué página exacta figura cada requisito.
- **Supervisión visual de EPP discontinua y desconectada del pliego:** El control de seguridad en cuadrillas suele depender de inspecciones presenciales esporádicas o revisiones fotográficas manuales, sin un vínculo automatizado entre las exigencias particulares del pliego analizado y la evidencia visual recolectada en obra.

### 2.3. Justificación Técnica de la Arquitectura Propuesta
Para resolver de manera integrada las problemáticas descriptas, el prototipo **LicitIA-EPP** propondrá una arquitectura modular en Python que articulará cuatro pilares tecnológicos complementarios:
1. **Ingesta Multimodal Híbrida (`PyMuPDF` + `Gemini API` con visión):** Permitirá extraer texto nativo de forma local, rápida y sin costo de API cuando el PDF posea capa de texto seleccionable, derivando automáticamente (o de forma forzada ante presencia de manuscritos) únicamente las páginas escaneadas o visualmente complejas a un modelo multimodal con visión (`gemini-3.5-flash-lite`) para transcribirlas a Markdown conservando tablas, sellos y notas manuscritas.
2. **Recuperación Aumentada por Generación (RAG) con ChromaDB y Salida Estructurada con Pydantic:** La indexación en una base vectorial local persistente (`ChromaDB`) mediante fragmentos con solapamiento y metadatos de página habilitará consultas en lenguaje natural con citas explícitas. En paralelo, la validación estricta mediante esquemas **Pydantic** (*Structured Outputs*) garantizará que cada dato crítico extraído incluya su número de página y cita textual literal, mitigando alucinaciones.
3. **Auditoría Visual de EPP mediante Visión por Computadora (`Ultralytics YOLOv8`):** Incorporará detección de objetos para identificar personas y elementos de protección en fotografías de cuadrillas, normalizando etiquetas heterogéneas de datasets de seguridad y contrastándolas automáticamente contra las exigencias de EPP extraídas del pliego o de la normativa argentina aplicable.
4. **Orquestación Estándar mediante MCP (`FastMCP`) e Interfaz Web (`Streamlit`):** Exponer las capacidades centrales como herramientas tipadas bajo el estándar **Model Context Protocol (MCP)** desacoplará la lógica de inteligencia artificial de la interfaz gráfica, permitiendo su consumo tanto por usuarios humanos a través de una aplicación web intuitiva en **Streamlit** como por agentes autónomos compatibles con MCP.

---

## 3. Pregunta Rectora del Desarrollo

> **¿Cómo diseñar e implementar un prototipo modular de Inteligencia Artificial que integre ingesta documental multimodal, recuperación aumentada (RAG) con trazabilidad de página, detección visual de EPP mediante YOLOv8 y orquestación bajo el protocolo MCP, con el fin de automatizar la extracción estructurada de requisitos licitatorios y la verificación visual de cumplimiento de seguridad en cuadrillas operativas con métricas cuantificables de precisión y tiempo de procesamiento?**

---

## 4. Objetivos

### 4.1. Objetivo General
Desarrollar e implementar un prototipo tecnológico modular en Python denominado **LicitIA-EPP** que integre ingesta multimodal de documentos PDF, indexación vectorial y extracción estructurada con trazabilidad de página mediante RAG y Pydantic, auditoría visual automatizada de Elementos de Protección Personal con Ultralytics YOLOv8 y orquestación de herramientas mediante un servidor local FastMCP conectado a una interfaz web en Streamlit.

### 4.2. Objetivos Específicos
1. **Diseñar e implementar un módulo de ingesta multimodal híbrida (`src/ingesta_pdf.py`)** capaz de procesar pliegos licitatorios en PDF distinguiendo automáticamente páginas con texto seleccionable (`PyMuPDF`) de páginas escaneadas o con anotaciones manuscritas (transcripción a Markdown mediante visión multimodal con `google-genai`), preservando en todos los casos la numeración de página y el método de extracción empleado.
2. **Construir un motor de indexación vectorial y extracción estructurada (`src/rag_pliegos.py`)** basado en `ChromaDB` y esquemas `Pydantic` que permita responder consultas en lenguaje natural sobre pliegos indexados y generar una ficha técnica estandarizada (`FichaLicitacion`) con presupuesto oficial, plazos, requisitos excluyentes y exigencias de EPP citando de forma obligatoria la página y cita textual de cada dato.
3. **Desarrollar un módulo de auditoría visual y ajuste de modelos de detección de objetos (`src/vision_epp.py`)** utilizando `Ultralytics YOLOv8` y `OpenCV`, con normalización de etiquetas de EPP, capacidad de *fine-tuning* sobre datasets etiquetados y contraste automático frente a los EPP exigidos por el pliego para emitir un reporte estructurado (`ReporteAuditoriaEPP`) con imagen anotada y clasificación de nivel de riesgo (`BAJO`, `MEDIO`, `ALTO`).
4. **Implementar una capa de orquestación interoperable mediante `FastMCP` (`src/mcp_server.py`) y una interfaz web en `Streamlit` (`app.py`)** que exponga las funciones de análisis de pliegos, búsqueda RAG, consulta de normativa argentina de seguridad e higiene y auditoría visual como herramientas MCP tipadas y como flujos visuales integrados para su demostración operativa.
5. **Evaluar experimentalmente el desempeño integral del prototipo** sobre pliegos licitatorios reales (digitales y escaneados/manuscritos) e imágenes de cuadrillas operativas, midiendo métricas de fidelidad de extracción, exactitud de trazabilidad de página, precisión/mAP en detección visual de EPP y reducción de tiempos de análisis respecto del proceso manual.

---

## 5. Alcance y Delimitación del Prototipo

Con el objetivo de mantener una delimitación técnica realista y acorde a la modalidad de **Prototipado Tecnológico**, se establece la siguiente matriz de alcance:

| Dimensión | Qué incluye el prototipo (*In-Scope*) | Qué queda fuera del alcance (*Out-of-Scope*) |
| :--- | :--- | :--- |
| **Ingesta Documental** | Procesamiento de archivos PDF locales o cargados vía interfaz (digitales nativos, escaneados o con notas manuscritas) mediante extracción híbrida `PyMuPDF` + `Gemini Vision`, devolviendo Markdown por página. | Ingesta automática desde portales de compras públicas mediante *web scraping*, integración directa con sistemas ERP/SAP gubernamentales o procesamiento de formatos propietarios cerrados (CAD/DWG). |
| **RAG y Extracción Estructurada** | Chunking con solapamiento, base vectorial local persistente (`ChromaDB`), consultas RAG con citas de página y extracción validada con `Pydantic` (`FichaLicitacion`: organismo, objeto, presupuesto, plazos, requisitos excluyentes y EPP). | Gestión integral del ciclo administrativo de compras, redacción automática de ofertas económicas completas, firma digital legal o almacenamiento en bases de datos distribuidas en la nube. |
| **Visión por Computadora (EPP)** | Inferencia de `Ultralytics YOLOv8` sobre fotografías estáticas de cuadrillas (JPG/PNG/WebP), normalización de clases de EPP (`casco`, `arnes`, `guantes`, `gafas de seguridad`, `chaleco reflectivo`, `calzado de seguridad`, `proteccion auditiva`), generación de imagen anotada, reporte `ReporteAuditoriaEPP` y script reproducible de *fine-tuning* (`data.yaml`). | Monitoreo continuo de cámaras CCTV/RTSP en tiempo real 24/7, reconocimiento facial o biométrico de trabajadores, seguimiento multi-cámara o despliegue embebido en drones/hardware industrial dedicado. |
| **Orquestación MCP e Interfaz** | Servidor local `FastMCP` sobre transporte estándar `stdio` con 5 herramientas tipadas (incluyendo base normativa argentina de seguridad por tarea) e interfaz web local en `Streamlit` de 4 pestañas. | Despliegue productivo multi-tenant con autenticación de usuarios (OAuth/RBAC), alta disponibilidad en la nube, facturación SaaS o aplicaciones móviles nativas (Android/iOS). |
| **Validación Académica** | Pruebas funcionales y evaluación cuantitativa controlada con un conjunto acotado de pliegos reales, consultas RAG y fotografías operativas de prueba. | Certificación legal ante la Superintendencia de Riesgos del Trabajo (SRT) o reemplazo legal de la responsabilidad profesional de un Licenciado en Higiene y Seguridad. |

---

## 6. Metodología de Desarrollo y Arquitectura Propuesta

### 6.1. Enfoque Metodológico
El desarrollo se ejecutará bajo una metodología **iterativa e incremental orientada a prototipado modular**, estructurada en cuatro fases técnicas alineadas con los cuatro módulos del Seminario Final de Grado de la Universidad Siglo 21. Cada fase producirá un componente ejecutable y verificable de manera independiente antes de su integración final, asegurando depuración controlada y trazabilidad técnica.

### 6.2. Arquitectura Lógica y Flujo de Datos

```text
[Pliego PDF] ──► Módulo 1: src/ingesta_pdf.py (PyMuPDF + Gemini Vision 200 DPI)
                      │  Salida: [{pagina, tipo_extraccion, contenido_markdown}]
                      ▼
                 Módulo 2: src/rag_pliegos.py
                      ├──► Chunking (1000 chars / overlap 150) ──► ChromaDB local (cosine)
                      ├──► Pipeline RAG con citas (Página X)
                      └──► Extracción Estructurada Pydantic (FichaLicitacion + exigencias_epp)
                                                                       │
[Foto Cuadrilla] ──► Módulo 3: src/vision_epp.py (Ultralytics YOLOv8) ◄┘ (Cruce EPP exigidos)
                      │  Salida: ReporteAuditoriaEPP + Imagen anotada + Nivel de riesgo
                      ▼
                 Módulo 4: Orquestación y Presentación
                      ├──► src/mcp_server.py (FastMCP: 5 herramientas tipadas + Normativa AR)
                      └──► app.py (Interfaz Web Streamlit de 4 pestañas)
```

### 6.3. Fases de Construcción y Stack Tecnológico Real

- **Fase 1 — Definición, Entorno e Ingesta Multimodal (`src/ingesta_pdf.py`):**
  - *Stack:* Python, `pymupdf>=1.24.0`, `google-genai>=1.0.0` (modelo multimodal `gemini-3.5-flash-lite`), `python-dotenv>=1.0.1`, `pillow>=10.0.0`.
  - *Diseño:* Se evaluará cada página mediante un umbral configurable de caracteres alfanuméricos (`100` caracteres por defecto) para elegir entre extracción nativa o renderizado PNG en memoria (`200 DPI`) hacia Gemini Vision con temperatura baja (`0.1`) y prompt especializado para tablas, sellos y notas manuscritas.

- **Fase 2 — Motor RAG y Extracción Estructurada (`src/rag_pliegos.py`):**
  - *Stack:* `chromadb>=0.5.0` (persistencia en `data/chroma_db`, similitud coseno y embeddings locales ONNX `all-MiniLM-L6-v2`), `pydantic>=2.8.0` y *Structured Outputs* de `google-genai`.
  - *Diseño:* Se implementará segmentación con solapamiento preservando `{pliego_id, pagina, chunk_index, tipo_extraccion}`, indexación idempotente por `pliego_id`, búsqueda semántica con citas obligatorias y extracción validada bajo los modelos `DatoConCita`, `RequisitoExcluyente`, `ExigenciaEPP` y `FichaLicitacion`.

- **Fase 3 — Auditoría Visual de EPP con Visión por Computadora (`src/vision_epp.py`):**
  - *Stack:* `ultralytics>=8.3.0` (YOLOv8), `opencv-python>=4.10.0`, `pydantic>=2.8.0`.
  - *Diseño:* Se implementará inferencia con soporte prioritario para pesos ajustados (`models/yolov8_epp.pt`, modo `custom_epp`) y mecanismo seguro de respaldo (`yolov8n.pt`, modo `base_coco_fallback`). Se incluirá un normalizador multilenguaje de clases EPP y alertas negativas (`sin_casco`, `sin_arnes`, etc.), filtrado de objetos genéricos no-EPP, lectura directa de `exigencias_epp` desde la ficha del Hito 2 y un flujo reproducible de *fine-tuning* a partir de `data.yaml`.

- **Fase 4 — Servidor MCP, Base Normativa e Interfaz Web (`src/mcp_server.py` y `app.py`):**
  - *Stack:* `fastmcp>=2.0.0`, `streamlit>=1.40.0`.
  - *Diseño:* Se expondrán 5 herramientas MCP tipadas (`ingestar_y_analizar_pliego`, `consultar_pliego_rag`, `consultar_normativa_seguridad_epp`, `auditar_epp_imagen` y `listar_pliegos_indexados`) sobre transporte `stdio`, incorporando perfiles normativos argentinos (`poda en altura`, `obra menor`, `riesgo electrico`, `trabajo en altura`). Finalmente, se construirá una interfaz web en Streamlit con 4 pestañas operativas y diagnóstico de estado en barra lateral.

### 6.4. Plan de Métricas de Evaluación
Cada componente del prototipo será validado en los módulos posteriores mediante indicadores cuantitativos claros:

| Módulo / Componente | Métricas de Evaluación Propuestas |
| :--- | :--- |
| **Ingesta Multimodal (`ingesta_pdf.py`)** | Tasa de clasificación correcta nativo vs. escaneado (%); fidelidad de transcripción en páginas escaneadas/manuscritas (tasa de error de caracteres/palabras sobre muestra de control); tiempo promedio de procesamiento por página (seg/pág). |
| **RAG y Ficha Pydantic (`rag_pliegos.py`)** | Precisión y *Recall* en la extracción de campos clave (`presupuesto_oficial`, `plazos`, `requisitos_excluyentes`, `exigencias_epp`); **Exactitud de trazabilidad de página** (% de datos cuya página citada coincide exactamente con el PDF original); tasa de cumplimiento de esquema Pydantic (100% JSON válido) y tasa de no-alucinación ante campos ausentes. |
| **Auditoría Visual (`vision_epp.py`)** | Métricas estándar de detección de objetos tras *fine-tuning* (`Precision`, `Recall`, `mAP@0.5` y `mAP@0.5:0.95` por clase de EPP); tasa de acierto en el veredicto binario `cumple_pliego` y tiempo de inferencia por imagen (ms/imagen). |
| **Orquestación MCP y UI (`mcp_server.py`, `app.py`)** | Tasa de invocación exitosa de las 5 herramientas MCP (%); latencia de respuesta extremo a extremo en flujos integrados; comparación de tiempo total de auditoría (pliego + foto) frente al proceso manual tradicional. |

---

## 7. Cronograma de Trabajo (16 Semanas)

El plan de trabajo se distribuye en 16 semanas acordes al cursado cuatrimestral del Seminario Final de Grado en la Universidad Siglo 21:

| Módulo TFG | Semanas | Actividades Principales | Entregables Clave |
| :--- | :---: | :--- | :--- |
| **Módulo 1: Anteproyecto y Planificación** | Semanas 1 – 4 | Relevamiento del problema operativo y normativa argentina de EPP (Ley 19.587, Dec. 911/96, Res. SRT 299/11). Definición de arquitectura modular, stack tecnológico, alcance y métricas. Redacción del Anteproyecto. | Documento de Anteproyecto (Módulo 1), estructura base del repositorio, `requirements.txt` y `.env.example`. |
| **Módulo 2: Marco Teórico y Núcleo Documental (Ingesta + RAG)** | Semanas 5 – 8 | Desarrollo del marco teórico (OCR multimodal, RAG, embeddings, Structured Outputs, YOLO y MCP). Implementación y pruebas unitarias de `src/ingesta_pdf.py` y `src/rag_pliegos.py` con pliegos digitales y escaneados. | Avance de Marco Teórico; módulos `ingesta_pdf.py` y `rag_pliegos.py` validados con fichas JSON trazables. |
| **Módulo 3: Visión por Computadora e Integración MCP/UI** | Semanas 9 – 12 | Curación de dataset de EPP (`data.yaml`), implementación de `src/vision_epp.py` y ajuste (*fine-tuning*) de YOLOv8. Implementación del servidor `src/mcp_server.py` (FastMCP) e interfaz web `app.py` (Streamlit). | Prototipo funcional completo integrado (4 módulos operativos + pesos `yolov8_epp.pt` ajustados). |
| **Módulo 4: Validación Experimental, Resultados y Defensa** | Semanas 13 – 16 | Ejecución de batería de pruebas con pliegos reales y fotografías de cuadrillas. Recolección y análisis de métricas (precisión, trazabilidad, mAP, tiempos). Redacción de conclusiones, limitaciones, trabajo futuro y preparación de la defensa oral. | Informe Final completo del TFG, repositorio documentado y presentación de defensa académica. |
