"""
Esquemas Pydantic para el módulo de Sourcing B2B en Argentina (`sourcing_b2b`).

Define los contratos de datos estructurados para:
- Ítems / renglones extraídos de un pliego licitatorio (`ItemPliego`).
- Agrupación comercial por rubro (`GrupoRubroB2B`) para cotización consolidada.
- Expansión de consultas comerciales web y Google Maps (`QueryB2B`).
- Candidatos consolidados antes del ranking LLM (`CandidatoCrudoB2B`).
- Proveedores B2B validados y rankeados (`ProveedorB2B`), con cobertura de lote,
  soporte para proveedores sin sitio web y enlace directo `wa.me` precargado.
- Registros de estado de la cola automática de WhatsApp (`RegistroEnvioWhatsApp`).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

TipoProveedorB2B = Literal[
    "Fabricante",
    "Importador",
    "Distribuidor Oficial",
    "Mayorista",
    "Otro",
]

OrigenBusquedaB2B = Literal[
    "Consolidada por Rubro",
    "Búsqueda Individual (Fallback)",
    "Individual",
]

EstadoEnvioWhatsApp = Literal[
    "Enviado",
    "Sin WhatsApp",
    "Error/Timeout",
    "Sin teléfono válido",
    "Pendiente",
]

NivelConfianzaPrecio = Literal["Alta", "Media", "Baja"]


class ItemPliego(BaseModel):
    """Renglón o ítem de compra/provisión extraído de un pliego licitatorio."""

    item_id: str = Field(
        description="Identificador del renglón o ítem (ej: 'Renglón 1', 'Ítem 2', 'EPP-1')."
    )
    descripcion: str = Field(
        description="Nombre o descripción principal del producto, insumo o EPP solicitado."
    )
    especificaciones_tecnicas: str = Field(
        default="",
        description="Normas IRAM/ISO, materiales, talles, certificaciones o requisitos técnicos del ítem.",
    )
    cantidad: str = Field(
        default="A definir",
        description="Cantidad solicitada en el pliego (ej: '50', '120 pares', 'A definir').",
    )
    unidad: str = Field(
        default="unidad",
        description="Unidad de medida del renglón (ej: 'pares', 'unidades', 'cajas', 'litros').",
    )
    pagina: int | None = Field(
        default=None,
        description="Número de página (1-based) donde figura el ítem en el pliego.",
    )
    cita_textual: str = Field(
        default="",
        description="Extracto breve literal del pliego que respalda el renglón.",
    )


class GrupoRubroLLM(BaseModel):
    """Respuesta intermedia del LLM para asignar ítems a rubros y generar queries consolidadas."""

    rubro_id: str = Field(description="Identificador corto del rubro (ej: 'RUBRO-1').")
    nombre_rubro: str = Field(
        description="Nombre comercial del rubro en Argentina (ej: 'Membranas e Impermeabilizantes', 'EPP / Seguridad Industrial')."
    )
    item_ids: list[str] = Field(
        min_length=1,
        description="Lista exacta de `item_id` del pliego que pertenecen a este rubro.",
    )
    queries_web_consolidadas: list[str] = Field(
        min_length=1,
        max_length=3,
        description=(
            "2 a 3 búsquedas web en Argentina orientadas a proveedores integrales del rubro "
            "que vendan toda la familia de productos juntos al por mayor."
        ),
    )
    queries_maps_consolidadas: list[str] = Field(
        min_length=1,
        max_length=2,
        description=(
            "1 a 2 consultas cortas de Google Maps/Places por categoría de rubro "
            "(ej: 'fábrica de membranas impermeabilizantes', 'distribuidora pinturería mayorista')."
        ),
    )


class ListaGruposRubroLLM(BaseModel):
    """Contenedor estructurado para la agrupación de ítems por rubro generada por el LLM."""

    grupos: list[GrupoRubroLLM] = Field(default_factory=list)


class GrupoRubroB2B(BaseModel):
    """Agrupación comercial consolidada de renglones del pliego por rubro B2B."""

    rubro_id: str = Field(description="Identificador del grupo de rubro (ej: 'RUBRO-1').")
    nombre_rubro: str = Field(
        description="Nombre comercial del rubro (ej: 'Pinturería y Revestimientos')."
    )
    items: list[ItemPliego] = Field(
        default_factory=list,
        description="Todos los renglones del pliego que pertenecen a este rubro.",
    )
    queries_web_consolidadas: list[str] = Field(
        min_length=1,
        max_length=3,
        description="Consultas web en Argentina para proveedores integrales del rubro.",
    )
    queries_maps_consolidadas: list[str] = Field(
        min_length=1,
        max_length=2,
        description="Consultas cortas de Google Maps/Places orientadas al rubro.",
    )


class QueryB2B(BaseModel):
    """Consultas comerciales optimizadas para búsqueda B2B individual en Argentina."""

    item_id: str = Field(
        description="Referencia al identificador del renglón o ítem del pliego."
    )
    queries_web: list[str] = Field(
        min_length=1,
        max_length=3,
        description=(
            "Lista de 2 a 3 consultas optimizadas para buscadores en Argentina con "
            "operadores comerciales ('fabricante', 'mayorista', 'distribuidor oficial', "
            "'venta por mayor') evitando jerga burocrática y términos minoristas."
        ),
    )
    queries_maps: list[str] = Field(
        min_length=1,
        max_length=2,
        description=(
            "Lista de 1 a 2 consultas cortas orientadas a categorías de Google Maps/Places "
            "(ej: 'fábrica calzado de seguridad', 'mayorista artículos de limpieza industrial')."
        ),
    )


class CandidatoCrudoB2B(BaseModel):
    """Candidato consolidado tras combinar Serper Web, Serper Places y scraping ligero."""

    fuente: str = Field(
        description="Origen del candidato: 'web', 'places' o 'web+places'."
    )
    nombre: str = Field(description="Título o nombre comercial detectado.")
    sitio_web: str | None = Field(
        default=None,
        description="URL principal limpia del sitio web, o None si solo opera por Maps/teléfono.",
    )
    dominio_raiz: str | None = Field(
        default=None,
        description="Dominio raíz normalizado (ej: 'empresa.com.ar') para deduplicación.",
    )
    direccion: str | None = Field(
        default=None,
        description="Dirección física reportada por Google Places (si existe).",
    )
    provincia_ciudad: str | None = Field(
        default=None,
        description="Ciudad y/o provincia detectada en Argentina.",
    )
    telefono: str | None = Field(
        default=None,
        description="Teléfono fijo o móvil detectado en Places, snippet o sitio web.",
    )
    whatsapp: str | None = Field(
        default=None,
        description="Número o enlace de WhatsApp comercial detectado.",
    )
    email: str | None = Field(
        default=None,
        description="Correo electrónico comercial/cotizaciones detectado.",
    )
    categoria: str | None = Field(
        default=None,
        description="Rubro o categoría de Google Maps/Places.",
    )
    snippet: str = Field(
        default="",
        description="Resumen textual de búsqueda web o ficha comercial.",
    )
    rating: float | None = Field(default=None, description="Calificación promedio en Google Maps.")
    reviews: int | None = Field(default=None, description="Cantidad de reseñas en Google Maps.")


class ProveedorB2B(BaseModel):
    """Proveedor B2B argentino evaluado, clasificado y listo para solicitar cotización."""

    item_relacionado: str = Field(
        description="Nombre del producto/renglón o resumen del lote del pliego."
    )
    rubro_relacionado: str = Field(
        default="General",
        description="Rubro comercial al que corresponde esta cotización.",
    )
    items_cubiertos: list[str] = Field(
        default_factory=list,
        description="Lista de IDs o nombres de los ítems del rubro que este proveedor comercializa/fabrica.",
    )
    cobertura_lote_pct: int = Field(
        default=100,
        ge=0,
        le=100,
        description="Porcentaje de ítems del rubro cubiertos por este proveedor (0 a 100).",
    )
    es_proveedor_integral: bool = Field(
        default=False,
        description="True si cubre el 100% o la mayoría (>=70%) de los ítems del rubro.",
    )
    origen_busqueda: OrigenBusquedaB2B = Field(
        default="Consolidada por Rubro",
        description="Indica si proviene de búsqueda consolidada por rubro o fallback individual.",
    )
    razon_social_o_nombre: str = Field(
        description="Razón social o nombre comercial de la empresa proveedora."
    )
    tipo_proveedor: TipoProveedorB2B = Field(
        description="Clasificación comercial B2B del proveedor."
    )
    provincia_ciudad: str | None = Field(
        default=None,
        description="Provincia y/o ciudad detectada en Argentina (si está disponible).",
    )
    sitio_web: str | None = Field(
        default=None,
        description="URL principal limpia del proveedor. Puede ser null si opera solo por Maps/teléfono.",
    )
    contacto_telefono_whatsapp: str | None = Field(
        default=None,
        description="Teléfono fijo o WhatsApp comercial detectado.",
    )
    contacto_email: str | None = Field(
        default=None,
        description="Email de ventas/cotizaciones si figura en snippet o sitio.",
    )
    link_whatsapp_directo: str | None = Field(
        default=None,
        description="Enlace wa.me precargado con el borrador de pedido de cotización cuando hay móvil/WhatsApp AR.",
    )
    nivel_coincidencia: int = Field(
        ge=1,
        le=10,
        description="Puntaje de 1 a 10 respecto a las especificaciones técnicas del pliego.",
    )
    justificacion_match: str = Field(
        description="Breve explicación técnica de por qué califica como proveedor B2B para este lote/ítem."
    )
    borrador_pedido_cotizacion: str = Field(
        description=(
            "Texto profesional listo para enviar por email/WhatsApp solicitando cotización formal. "
            "Si cubre múltiples ítems del rubro, incluye un único mensaje consolidado con viñetas."
        )
    )


class ListaProveedoresB2B(BaseModel):
    """Contenedor estructurado para la respuesta de ranking del LLM."""

    proveedores: list[ProveedorB2B] = Field(
        default_factory=list,
        description="Lista ordenada priorizando cobertura de lote integral y mayor nivel_coincidencia.",
    )


class ResultadoSourcingItem(BaseModel):
    """Resultado completo del pipeline de sourcing B2B para un único renglón del pliego."""

    item: ItemPliego
    queries: QueryB2B
    candidatos_analizados: int = 0
    proveedores: list[ProveedorB2B] = Field(default_factory=list)
    advertencias: list[str] = Field(default_factory=list)


class ResultadoSourcingRubro(BaseModel):
    """Resultado completo del pipeline de sourcing consolidado para un rubro comercial."""

    grupo: GrupoRubroB2B
    candidatos_analizados: int = 0
    proveedores: list[ProveedorB2B] = Field(default_factory=list)
    hubo_fallback_individual: bool = False
    items_en_fallback: list[str] = Field(default_factory=list)
    resultados_fallback: list[ResultadoSourcingItem] = Field(default_factory=list)
    advertencias: list[str] = Field(default_factory=list)


class ResultadoSourcingB2B(BaseModel):
    """Resultado consolidado de sourcing B2B para un pliego o lote de ítems."""

    pliego_id: str = "consulta_manual"
    modo_busqueda: Literal["consolidado_rubro", "por_item"] = "consolidado_rubro"
    resultados_por_rubro: list[ResultadoSourcingRubro] = Field(default_factory=list)
    resultados_por_item: list[ResultadoSourcingItem] = Field(default_factory=list)
    total_proveedores: int = 0
    ruta_excel: str | None = None


class RegistroEnvioWhatsApp(BaseModel):
    """Resultado individual del envío automático en cola por WhatsApp Web."""

    razon_social_o_nombre: str
    rubro_relacionado: str = ""
    telefono_original: str | None = None
    telefono_normalizado: str | None = None
    estado: EstadoEnvioWhatsApp = "Pendiente"
    detalle: str = ""
    timestamp: str = ""


class EstimacionItem(BaseModel):
    """Estimación orientativa de precio de mercado en Argentina (ARS) para un renglón."""

    item_id: str = Field(description="Identificador del renglón del pliego.")
    descripcion: str = Field(description="Descripción del producto o insumo estimado.")
    cantidad: float = Field(ge=0.0, description="Cantidad numérica solicitada en el pliego.")
    precio_unitario_minorista_ref: float | None = Field(
        default=None,
        ge=0.0,
        description="Techo unitario minorista detectado en catálogos abiertos o marketplaces AR (ARS).",
    )
    precio_unitario_mayorista_est: float = Field(
        ge=0.0,
        description="Estimación unitaria B2B mayorista aplicando descuento por escala/rubro (ARS).",
    )
    subtotal_mayorista_est: float = Field(
        ge=0.0,
        description="Subtotal estimado del renglón (`cantidad * precio_unitario_mayorista_est`) en ARS.",
    )
    rango_min_max_unitario: str = Field(
        default="Sin rango de referencia",
        description="Rango orientativo unitario en ARS (ej: '$ 42.000 - $ 51.000').",
    )
    nivel_confianza: NivelConfianzaPrecio = Field(
        default="Media",
        description="Confianza de la estimación según cantidad y claridad de referencias en AR.",
    )
    fuentes_referencia: list[str] = Field(
        default_factory=list,
        description="URLs o títulos de los resultados argentinos usados como referencia de precio.",
    )
    nota_calculo: str = Field(
        default="",
        description="Breve aclaración del criterio de descuento o estimación aplicado.",
    )


class PresupuestoEstimadoLicitacion(BaseModel):
    """Presupuesto estimativo completo de una licitación en pesos argentinos (ARS)."""

    items_estimados: list[EstimacionItem] = Field(default_factory=list)
    total_costo_mayorista_est: float = Field(default=0.0, ge=0.0)
    flete_estimado_ars: float = Field(
        default=0.0,
        ge=0.0,
        description="Estimación orientativa de logística hacia San Juan según volumen/rubro (ARS).",
    )
    margen_sugerido_pct: float = Field(
        default=25.0,
        ge=0.0,
        description="Margen comercial sugerido sobre costo + flete (%).",
    )
    precio_oferta_sugerido_total: float = Field(
        default=0.0,
        ge=0.0,
        description="Total ofertable sugerido: (total_costo_mayorista_est + flete_estimado_ars) * (1 + margen_sugerido_pct / 100).",
    )
    resumen_ejecutivo: str = Field(
        default="",
        description="Resumen breve del cálculo orientativo y supuestos principales.",
    )
