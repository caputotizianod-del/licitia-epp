"""
Tests unitarios e integración para el módulo de Sourcing B2B en Argentina (`sourcing_b2b`).

Valida sin consumir créditos reales de Serper.dev ni Gemini:
1. Normalización de teléfonos argentinos a formato internacional `549...` y links `wa.me`.
2. Extracción de dominio raíz (`.com.ar`) y filtrado de dominios minoristas/ruido.
3. Deduplicación por dominio raíz y por (razón social + teléfono) para proveedores sin sitio web.
4. Scraping ligero con User-Agent de navegador y manejo silencioso de errores 403/timeout.
5. Flujo completo end-to-end: FichaLicitacion -> QueryB2B -> Serper Web/Places mock ->
   deduplicación -> ranking LLM mock -> exportación Excel (`Proveedores_B2B`) con hipervínculos.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import unquote

import httpx
import pytest
from openpyxl import Workbook, load_workbook

from src.rag_pliegos import DatoConCita, ExigenciaEPP, FichaLicitacion
from src.schemas.sourcing import (
    CandidatoCrudoB2B,
    GrupoRubroLLM,
    ItemPliego,
    ListaGruposRubroLLM,
    ListaProveedoresB2B,
    ProveedorB2B,
    QueryB2B,
)
from src.sourcing.exportador_excel import NOMBRE_HOJA_PROVEEDORES, exportar_sourcing_excel
from src.sourcing.sourcing_b2b import (
    USER_AGENT_NAVEGADOR,
    ClienteSerperAR,
    buscar_proveedores_b2b_consolidado_sync,
    buscar_proveedores_b2b_sync,
    construir_link_whatsapp,
    deduplicar_candidatos,
    enriquecer_contacto_web,
    es_dominio_ruido,
    extraer_dominio_raiz,
    extraer_items_desde_ficha,
    normalizar_telefono_whatsapp_ar,
)
from src.sourcing.whatsapp_sender import enviar_cola_whatsapp


# ==============================================================================
# 1. TESTS DE NORMALIZACIÓN DE TELÉFONOS ARGENTINOS Y LINK wa.me
# ==============================================================================


@pytest.mark.parametrize(
    ("entrada", "esperado"),
    [
        ("+54 9 11 5555-1234", "5491155551234"),
        ("011 15-4444-5555", "5491144445555"),
        ("(0264) 15-412-3456", "5492644123456"),
        ("(0351) 156-123456", "5493516123456"),
        ("02944 15-223344", "5492944223344"),
        ("15-5555-1234", "5491155551234"),
        ("+54 264 412-3456", "5492644123456"),
        ("https://wa.me/5491144445555?text=Hola", "5491144445555"),
        ("https://api.whatsapp.com/send?phone=5492645551234&text=Cotizacion", "5492645551234"),
        ("0800-555-1234", None),
        ("0810-222-3333", None),
        ("12345", None),
        ("", None),
        (None, None),
    ],
)
def test_normalizar_telefono_whatsapp_ar(entrada: str | None, esperado: str | None) -> None:
    assert normalizar_telefono_whatsapp_ar(entrada) == esperado


def test_construir_link_whatsapp_con_mensaje_precargado() -> None:
    borrador = "Hola, solicitamos cotización por 50 pares de botines IRAM 3610. Factura A."
    link = construir_link_whatsapp("(0264) 15-412-3456", borrador)
    assert link is not None
    assert link.startswith("https://wa.me/5492644123456?text=")
    assert unquote(link.split("?text=", 1)[1]) == borrador


# ==============================================================================
# 2. TESTS DE DOMINIO RAÍZ, FILTRO DE RUIDO Y DEDUPLICACIÓN
# ==============================================================================


def test_extraer_dominio_raiz_y_filtro_ruido() -> None:
    assert extraer_dominio_raiz("https://www.ventas.calzadoseguro.com.ar/epp") == "calzadoseguro.com.ar"
    assert extraer_dominio_raiz("http://fabrica-industrial.com/contacto") == "fabrica-industrial.com"
    assert es_dominio_ruido("https://articulo.mercadolibre.com.ar/MLA-1234") is True
    assert es_dominio_ruido("https://www.fravega.com/p/algo") is True
    assert es_dominio_ruido("https://www.garbarino.com/producto") is True
    assert es_dominio_ruido("https://www.amazon.com/dp/B000") is True
    assert es_dominio_ruido("https://www.calzadoseguro.com.ar") is False


def test_deduplicar_candidatos_con_y_sin_sitio_web() -> None:
    candidatos = [
        # Misma empresa en web y en Places -> debe fusionarse por dominio raíz
        CandidatoCrudoB2B(
            fuente="web",
            nombre="Calzado Seguro S.A. - Fábrica de Botines",
            sitio_web="https://www.calzadoseguro.com.ar/productos",
            dominio_raiz="calzadoseguro.com.ar",
            email="ventas@calzadoseguro.com.ar",
            snippet="Fabricantes de calzado de seguridad IRAM 3610.",
        ),
        CandidatoCrudoB2B(
            fuente="places",
            nombre="Calzado Seguro S.A.",
            sitio_web="https://calzadoseguro.com.ar",
            dominio_raiz="calzadoseguro.com.ar",
            direccion="Av. San Martín 1200, Rosario, Santa Fe, Argentina",
            provincia_ciudad="Rosario, Santa Fe",
            telefono="+54 341 455-6677",
        ),
        # Proveedor SIN sitio web repetido en dos búsquedas de Places con distinto formato de tel
        CandidatoCrudoB2B(
            fuente="places",
            nombre="Fábrica Cuyana de EPP",
            sitio_web=None,
            dominio_raiz=None,
            direccion="Ruta 40 Km 5, San Juan, Argentina",
            provincia_ciudad="San Juan",
            telefono="(0264) 15-412-3456",
        ),
        CandidatoCrudoB2B(
            fuente="places",
            nombre="Fabrica Cuyana de EPP",
            sitio_web=None,
            dominio_raiz=None,
            direccion="Ruta 40 Km 5, San Juan, Argentina",
            provincia_ciudad="San Juan",
            telefono="+54 9 264 412-3456",
            categoria="Mayorista de ropa de trabajo",
        ),
    ]

    dedup = deduplicar_candidatos(candidatos)
    assert len(dedup) == 2

    con_web = next(c for c in dedup if c.dominio_raiz == "calzadoseguro.com.ar")
    assert con_web.fuente == "web+places"
    assert con_web.email == "ventas@calzadoseguro.com.ar"
    assert con_web.telefono == "+54 341 455-6677"

    sin_web = next(c for c in dedup if c.sitio_web is None)
    assert sin_web.nombre == "Fábrica Cuyana de EPP"
    assert sin_web.categoria == "Mayorista de ropa de trabajo"


# ==============================================================================
# 3. TEST DE SCRAPING LIGERO (USER-AGENT Y MANEJO SILENCIOSO DE 403)
# ==============================================================================


def test_enriquecer_contacto_web_usa_user_agent_y_tolera_403() -> None:
    headers_recibidos: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        headers_recibidos.append(request.headers.get("user-agent", ""))
        if "bloqueado" in request.url.host:
            return httpx.Response(403, text="Forbidden")
        if request.url.path.endswith("/contacto"):
            html = """
            <html><body>
              <a href="mailto:cotizaciones@fabricaar.com.ar">Email</a>
              <a href="https://wa.me/5491155558888">WhatsApp</a>
            </body></html>
            """
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        return httpx.Response(200, text="<html><body>Inicio sin datos</body></html>", headers={"content-type": "text/html"})

    transport = httpx.MockTransport(handler)

    async def _run() -> tuple[CandidatoCrudoB2B, CandidatoCrudoB2B]:
        async with httpx.AsyncClient(transport=transport) as client:
            c_ok = CandidatoCrudoB2B(
                fuente="web",
                nombre="Fabrica AR",
                sitio_web="https://fabricaar.com.ar",
                dominio_raiz="fabricaar.com.ar",
            )
            c_403 = CandidatoCrudoB2B(
                fuente="web",
                nombre="Sitio Bloqueado",
                sitio_web="https://bloqueado.com.ar",
                dominio_raiz="bloqueado.com.ar",
            )
            return (
                await enriquecer_contacto_web(c_ok, http_client=client),
                await enriquecer_contacto_web(c_403, http_client=client),
            )

    res_ok, res_403 = asyncio.run(_run())
    assert all(ua == USER_AGENT_NAVEGADOR for ua in headers_recibidos)
    assert res_ok.email == "cotizaciones@fabricaar.com.ar"
    assert res_ok.whatsapp == "+5491155558888"
    assert res_403.email is None  # No levantó excepción ante 403


# ==============================================================================
# 4. TEST DE INTEGRACIÓN END-TO-END (FICHA -> SERPER MOCK -> LLM MOCK -> EXCEL)
# ==============================================================================


def test_pipeline_completo_mockeado_hasta_excel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1. Ficha de pliego simulada con renglón estructurado
    ficha = FichaLicitacion(
        organismo_contratante=DatoConCita(valor="Municipalidad de San Juan", pagina=1, cita_textual="Licitación Pública"),
        objeto_contratacion=DatoConCita(valor="Adquisición de calzado de seguridad EPP", pagina=1, cita_textual="Compra de botines"),
        presupuesto_oficial=DatoConCita(valor="$ 5.000.000", pagina=2, cita_textual="Presupuesto oficial"),
        plazo_entrega_o_ejecucion=DatoConCita(valor="15 días hábiles", pagina=2, cita_textual="Entrega 15 días"),
        plazo_mantenimiento_oferta=DatoConCita(valor="30 días", pagina=2, cita_textual="30 días"),
        exigencias_epp=[
            ExigenciaEPP(
                elemento="calzado de seguridad",
                obligatorio=True,
                contexto_uso="Cuadrillas de obra",
                pagina=3,
                cita_textual="Botín IRAM 3610",
            )
        ],
        items_o_renglones=[
            ItemPliego(
                item_id="Renglón 1",
                descripcion="Botín de seguridad con puntera de acero",
                especificaciones_tecnicas="Norma IRAM 3610, suela dieléctrica bidensidad, cuero flor",
                cantidad="50",
                unidad="pares",
                pagina=3,
                cita_textual="Renglón 1: 50 pares botín IRAM 3610",
            )
        ],
    )

    items = extraer_items_desde_ficha(ficha)
    assert len(items) == 1
    assert items[0].item_id == "Renglón 1"

    # 2. Mock de Serper.dev (Web con ruido de MercadoLibre + proveedor real; Places con proveedor sin web)
    async def mock_post_serper(
        self: ClienteSerperAR,
        endpoint: str,
        payload: dict[str, Any],
        http_client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        assert payload["gl"] == "ar"
        assert payload["hl"] == "es"
        if endpoint.endswith("/search"):
            return {
                "organic": [
                    {
                        "title": "Botines Seguridad Baratos | MercadoLibre",
                        "link": "https://listado.mercadolibre.com.ar/botines-seguridad",
                        "snippet": "Comprá en cuotas sin interés.",
                    },
                    {
                        "title": "Boris Seguridad Industrial - Fabricante Calzado IRAM 3610",
                        "link": "https://www.borisseguridad.com.ar/calzado",
                        "snippet": "Fábrica nacional de calzado de seguridad. ventas@borisseguridad.com.ar Tel 011 15-5555-2222",
                    },
                ]
            }
        return {
            "places": [
                {
                    "title": "Mayorista EPP Cuyo",
                    "address": "Av. Rioja 450, San Juan, Argentina",
                    "phoneNumber": "(0264) 15-412-3456",
                    "category": "Distribuidor de equipos de seguridad",
                    "website": None,
                    "rating": 4.8,
                    "ratingCount": 42,
                }
            ]
        }

    monkeypatch.setattr(ClienteSerperAR, "_post_serper", mock_post_serper)

    # 3. Mock de Gemini (_generar_con_reintento) devolviendo QueryB2B y ListaProveedoresB2B
    def mock_generar_con_reintento(
        cliente: Any,
        modelo: str,
        contents: Any,
        config: Any,
    ) -> Any:
        schema = config.response_schema
        if schema is QueryB2B:
            q = QueryB2B(
                item_id="Renglón 1",
                queries_web=[
                    "fabricante botin seguridad IRAM 3610 Argentina mayorista",
                    "distribuidor oficial calzado seguridad dielectrico venta por mayor",
                ],
                queries_maps=["fábrica calzado de seguridad Argentina"],
            )
            return SimpleNamespace(text=q.model_dump_json())

        if schema is ListaProveedoresB2B:
            assert "mercadolibre.com.ar" not in str(contents)
            lista = ListaProveedoresB2B(
                proveedores=[
                    ProveedorB2B(
                        item_relacionado="Botín de seguridad con puntera de acero",
                        razon_social_o_nombre="Boris Seguridad Industrial",
                        tipo_proveedor="Fabricante",
                        provincia_ciudad="Buenos Aires",
                        sitio_web="https://www.borisseguridad.com.ar/calzado",
                        contacto_telefono_whatsapp="011 15-5555-2222",
                        contacto_email="ventas@borisseguridad.com.ar",
                        nivel_coincidencia=10,
                        justificacion_match="Fabricante nacional certificado IRAM 3610.",
                        borrador_pedido_cotizacion="Estimados, solicitamos cotización por 50 pares de botín IRAM 3610.",
                    ),
                    ProveedorB2B(
                        item_relacionado="Botín de seguridad con puntera de acero",
                        razon_social_o_nombre="Mayorista EPP Cuyo",
                        tipo_proveedor="Mayorista",
                        provincia_ciudad="San Juan",
                        sitio_web=None,
                        contacto_telefono_whatsapp="(0264) 15-412-3456",
                        contacto_email=None,
                        nivel_coincidencia=8,
                        justificacion_match="Distribuidor mayorista regional de EPP en San Juan.",
                        borrador_pedido_cotizacion="Hola, necesitamos cotizar 50 pares de botines de seguridad IRAM 3610.",
                    ),
                ]
            )
            return SimpleNamespace(text=lista.model_dump_json())

        raise AssertionError(f"Schema inesperado: {schema}")

    monkeypatch.setattr("src.sourcing.sourcing_b2b._generar_con_reintento", mock_generar_con_reintento)

    # 4. Ejecutamos el pipeline completo (sin scraping externo real)
    cliente_serper = ClienteSerperAR(api_key="fake_key_test", pausa_rate_limit_seg=0.0)
    resultado = buscar_proveedores_b2b_sync(
        items=items,
        pliego_id="pliego_test_sj",
        enriquecer_web=False,
        cliente_serper=cliente_serper,
        cliente_gemini=object(),  # type: ignore[arg-type]
    )

    assert resultado.total_proveedores == 2
    provs = resultado.resultados_por_item[0].proveedores
    assert provs[0].razon_social_o_nombre == "Boris Seguridad Industrial"
    assert provs[0].link_whatsapp_directo is not None
    assert provs[0].link_whatsapp_directo.startswith("https://wa.me/5491155552222?text=")

    # Verificamos proveedor sin sitio web preservado + link WhatsApp generado
    assert provs[1].razon_social_o_nombre == "Mayorista EPP Cuyo"
    assert provs[1].sitio_web is None
    assert provs[1].link_whatsapp_directo is not None
    assert provs[1].link_whatsapp_directo.startswith("https://wa.me/5492644123456?text=")

    # 5. Exportación a Excel y verificación de hojas e hipervínculos
    ruta_xlsx = tmp_path / "licitacion_test.xlsx"
    exportar_sourcing_excel(resultado=resultado, ruta_salida=ruta_xlsx, ficha=ficha)
    assert ruta_xlsx.exists()

    wb = load_workbook(ruta_xlsx)
    assert "Resumen_Pliego" in wb.sheetnames
    assert NOMBRE_HOJA_PROVEEDORES in wb.sheetnames

    ws = wb[NOMBRE_HOJA_PROVEEDORES]
    assert ws.cell(row=1, column=1).value == "Rubro"
    assert ws.cell(row=1, column=2).value == "Cobertura (%)"
    assert ws.cell(row=1, column=3).value == "Ítems Incluidos en el Pedido"
    assert ws.cell(row=2, column=5).value == "Boris Seguridad Industrial"
    assert ws.cell(row=2, column=8).hyperlink.target == "https://www.borisseguridad.com.ar/calzado"
    assert ws.cell(row=2, column=10).hyperlink.target.startswith("https://wa.me/5491155552222?text=")
    assert ws.cell(row=2, column=11).hyperlink.target == "mailto:ventas@borisseguridad.com.ar"

    assert ws.cell(row=3, column=5).value == "Mayorista EPP Cuyo"
    assert ws.cell(row=3, column=8).value == "Sin sitio web (Maps/Tel)"
    assert ws.cell(row=3, column=10).hyperlink.target.startswith("https://wa.me/5492644123456?text=")

    # 6. Verificar que agregar a un Excel existente preserva sus pestañas previas
    ruta_existente = tmp_path / "existente.xlsx"
    wb_prev = Workbook()
    wb_prev.active.title = "Cotizacion_Previa"
    wb_prev.active["A1"] = "Dato previo"
    wb_prev.save(ruta_existente)

    exportar_sourcing_excel(resultado=resultado, ruta_salida=ruta_existente, actualizar_si_existe=True)
    wb_upd = load_workbook(ruta_existente)
    assert "Cotizacion_Previa" in wb_upd.sheetnames
    assert NOMBRE_HOJA_PROVEEDORES in wb_upd.sheetnames
    assert wb_upd["Cotizacion_Previa"]["A1"].value == "Dato previo"


# ==============================================================================
# 5. TESTS DE SOURCING CONSOLIDADO POR RUBRO Y FALLBACK INDIVIDUAL (< 70%)
# ==============================================================================


def test_sourcing_consolidado_por_rubro_prioriza_integral_y_exporta_excel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    items = [
        ItemPliego(
            item_id="Renglón 1",
            descripcion="Membrana asfáltica con aluminio 4mm",
            especificaciones_tecnicas="Rollo 10m2, peso 40kg, norma IRAM",
            cantidad="30",
            unidad="rollos",
        ),
        ItemPliego(
            item_id="Renglón 2",
            descripcion="Membrana geotextil transitable",
            especificaciones_tecnicas="Rollo 10m2, alta resistencia mecánica",
            cantidad="20",
            unidad="rollos",
        ),
    ]

    async def mock_post_serper(
        self: ClienteSerperAR,
        endpoint: str,
        payload: dict[str, Any],
        http_client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        if endpoint.endswith("/search"):
            return {
                "organic": [
                    {
                        "title": "Megaflex Fábrica de Membranas - Venta Mayorista",
                        "link": "https://www.megaflex.com.ar/productos",
                        "snippet": "Fábrica de membranas asfálticas y geotextiles. Tel 011 15-6000-1111",
                    },
                    {
                        "title": "Aislaciones Parciales SRL",
                        "link": "https://www.aislacionesparciales.com.ar",
                        "snippet": "Solo membranas asfálticas aluminio.",
                    },
                ]
            }
        return {"places": []}

    monkeypatch.setattr(ClienteSerperAR, "_post_serper", mock_post_serper)

    def mock_generar(cliente: Any, modelo: str, contents: Any, config: Any) -> Any:
        schema = config.response_schema
        if schema is ListaGruposRubroLLM:
            grupos = ListaGruposRubroLLM(
                grupos=[
                    GrupoRubroLLM(
                        rubro_id="RUBRO-1",
                        nombre_rubro="Membranas e Impermeabilizantes",
                        item_ids=["Renglón 1", "Renglón 2"],
                        queries_web_consolidadas=[
                            '"fábrica" OR "distribuidor" membrana asfáltica geotextil mayorista Argentina -mercadolibre',
                        ],
                        queries_maps_consolidadas=["fábrica de membranas impermeabilizantes"],
                    )
                ]
            )
            return SimpleNamespace(text=grupos.model_dump_json())

        if schema is ListaProveedoresB2B:
            # Devolvemos primero el parcial con mayor match para comprobar que el ordenamiento
            # prioriza al proveedor integral con 100% de cobertura del lote.
            lista = ListaProveedoresB2B(
                proveedores=[
                    ProveedorB2B(
                        item_relacionado="Renglón 1",
                        rubro_relacionado="Membranas e Impermeabilizantes",
                        items_cubiertos=["Renglón 1"],
                        cobertura_lote_pct=50,
                        es_proveedor_integral=False,
                        razon_social_o_nombre="Aislaciones Parciales SRL",
                        tipo_proveedor="Mayorista",
                        provincia_ciudad="Córdoba",
                        sitio_web="https://www.aislacionesparciales.com.ar",
                        contacto_telefono_whatsapp="(0351) 156-123456",
                        nivel_coincidencia=10,
                        justificacion_match="Solo trabaja membrana asfáltica aluminio.",
                        borrador_pedido_cotizacion="Solicitamos cotización por 30 rollos membrana aluminio.",
                    ),
                    ProveedorB2B(
                        item_relacionado="Membranas e Impermeabilizantes (Lote completo)",
                        rubro_relacionado="Membranas e Impermeabilizantes",
                        items_cubiertos=["Renglón 1", "Renglón 2"],
                        cobertura_lote_pct=100,
                        es_proveedor_integral=True,
                        razon_social_o_nombre="Megaflex S.A.",
                        tipo_proveedor="Fabricante",
                        provincia_ciudad="Buenos Aires",
                        sitio_web="https://www.megaflex.com.ar/productos",
                        contacto_telefono_whatsapp="011 15-6000-1111",
                        nivel_coincidencia=9,
                        justificacion_match="Fabricante integral de toda la línea de membranas.",
                        borrador_pedido_cotizacion=(
                            "Estimados, solicitamos cotización consolidada:\n"
                            "- 30 rollos Membrana asfáltica con aluminio 4mm\n"
                            "- 20 rollos Membrana geotextil transitable"
                        ),
                    ),
                ]
            )
            return SimpleNamespace(text=lista.model_dump_json())
        raise AssertionError(f"Schema inesperado: {schema}")

    monkeypatch.setattr("src.sourcing.sourcing_b2b._generar_con_reintento", mock_generar)

    cliente_serper = ClienteSerperAR(api_key="fake_key", pausa_rate_limit_seg=0.0)
    res = buscar_proveedores_b2b_consolidado_sync(
        items=items,
        pliego_id="pliego_impermeabilizacion",
        enriquecer_web=False,
        cliente_serper=cliente_serper,
        cliente_gemini=object(),  # type: ignore[arg-type]
    )

    assert res.modo_busqueda == "consolidado_rubro"
    assert len(res.resultados_por_rubro) == 1
    r_rubro = res.resultados_por_rubro[0]
    assert r_rubro.hubo_fallback_individual is False
    # Integral (100%) debe quedar primero aunque el parcial tuviera match=10
    assert r_rubro.proveedores[0].razon_social_o_nombre == "Megaflex S.A."
    assert r_rubro.proveedores[0].cobertura_lote_pct == 100
    assert r_rubro.proveedores[0].es_proveedor_integral is True
    assert r_rubro.proveedores[0].link_whatsapp_directo.startswith("https://wa.me/5491160001111?text=")

    ruta_xlsx = tmp_path / "consolidado.xlsx"
    exportar_sourcing_excel(resultado=res, ruta_salida=ruta_xlsx)
    ws = load_workbook(ruta_xlsx)[NOMBRE_HOJA_PROVEEDORES]
    assert ws.cell(row=2, column=1).value == "Membranas e Impermeabilizantes"
    assert ws.cell(row=2, column=2).value == "100%"
    assert "Renglón 1" in ws.cell(row=2, column=3).value
    assert "Renglón 2" in ws.cell(row=2, column=3).value


def test_sourcing_consolidado_dispara_fallback_individual_si_cobertura_menor_70(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items = [
        ItemPliego(item_id="R1", descripcion="Pintura látex interior", cantidad="100", unidad="litros"),
        ItemPliego(item_id="R2", descripcion="Esmalte epoxi industrial", cantidad="40", unidad="litros"),
    ]

    async def mock_post_serper(
        self: ClienteSerperAR,
        endpoint: str,
        payload: dict[str, Any],
        http_client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        return {
            "organic": [
                {
                    "title": "Pinturas del Sur",
                    "link": "https://www.pinturasdelsur.com.ar",
                    "snippet": "Fábrica de pinturas. Tel 011 15-4444-3333",
                }
            ]
        }

    monkeypatch.setattr(ClienteSerperAR, "_post_serper", mock_post_serper)

    def mock_generar(cliente: Any, modelo: str, contents: Any, config: Any) -> Any:
        schema = config.response_schema
        if schema is ListaGruposRubroLLM:
            return SimpleNamespace(
                text=ListaGruposRubroLLM(
                    grupos=[
                        GrupoRubroLLM(
                            rubro_id="RUBRO-1",
                            nombre_rubro="Pinturería y Revestimientos",
                            item_ids=["R1", "R2"],
                            queries_web_consolidadas=["fábrica pintura látex epoxi mayorista Argentina"],
                            queries_maps_consolidadas=["distribuidora pinturería mayorista"],
                        )
                    ]
                ).model_dump_json()
            )
        if schema is QueryB2B:
            return SimpleNamespace(
                text=QueryB2B(
                    item_id="R2",
                    queries_web=["fabricante esmalte epoxi industrial Argentina mayorista"],
                    queries_maps=["fábrica pintura epoxi"],
                ).model_dump_json()
            )
        if schema is ListaProveedoresB2B:
            # En consolidado solo cubre R1 (50% < 70%) -> debe disparar fallback para R2
            if "ÍTEMS DEL RUBRO" in str(contents):
                return SimpleNamespace(
                    text=ListaProveedoresB2B(
                        proveedores=[
                            ProveedorB2B(
                                item_relacionado="R1",
                                rubro_relacionado="Pinturería y Revestimientos",
                                items_cubiertos=["R1"],
                                cobertura_lote_pct=50,
                                es_proveedor_integral=False,
                                razon_social_o_nombre="Pinturas del Sur",
                                tipo_proveedor="Fabricante",
                                sitio_web="https://www.pinturasdelsur.com.ar",
                                contacto_telefono_whatsapp="011 15-4444-3333",
                                nivel_coincidencia=8,
                                justificacion_match="Solo cubre látex.",
                                borrador_pedido_cotizacion="Cotizar 100 litros de látex.",
                            )
                        ]
                    ).model_dump_json()
                )
            return SimpleNamespace(
                text=ListaProveedoresB2B(
                    proveedores=[
                        ProveedorB2B(
                            item_relacionado="Esmalte epoxi industrial",
                            razon_social_o_nombre="Epoxi Industrial AR",
                            tipo_proveedor="Fabricante",
                            sitio_web="https://www.epoxiar.com.ar",
                            contacto_telefono_whatsapp="011 15-7777-8888",
                            nivel_coincidencia=9,
                            justificacion_match="Especialista en epoxi industrial.",
                            borrador_pedido_cotizacion="Cotizar 40 litros de esmalte epoxi.",
                        )
                    ]
                ).model_dump_json()
            )
        raise AssertionError(f"Schema inesperado: {schema}")

    monkeypatch.setattr("src.sourcing.sourcing_b2b._generar_con_reintento", mock_generar)

    res = buscar_proveedores_b2b_consolidado_sync(
        items=items,
        enriquecer_web=False,
        cliente_serper=ClienteSerperAR(api_key="fake_key", pausa_rate_limit_seg=0.0),
        cliente_gemini=object(),  # type: ignore[arg-type]
    )

    r_rubro = res.resultados_por_rubro[0]
    assert r_rubro.hubo_fallback_individual is True
    assert r_rubro.items_en_fallback == ["R2"]
    assert len(r_rubro.resultados_fallback) == 1
    prov_fb = r_rubro.resultados_fallback[0].proveedores[0]
    assert prov_fb.origen_busqueda == "Búsqueda Individual (Fallback)"
    assert prov_fb.razon_social_o_nombre == "Epoxi Industrial AR"


# ==============================================================================
# 6. TEST DE COLA AUTOMÁTICA DE WHATSAPP (PLAYWRIGHT MOCKEADO SIN NAVEGADOR)
# ==============================================================================


def test_enviar_cola_whatsapp_mockeado_sin_navegador_real(tmp_path: Path) -> None:
    urls_visitadas: list[str] = []
    clics_enviar: list[str] = []
    pausas_registradas: list[float] = []
    session_dir_usada: list[str] = []

    class FakeLocator:
        def __init__(self, visible: bool = False, text: str = "", on_click: Any = None) -> None:
            self._visible = visible
            self._text = text
            self._on_click = on_click
            self.first = self

        def is_visible(self) -> bool:
            return self._visible

        def inner_text(self) -> str:
            return self._text

        def click(self) -> None:
            if self._on_click:
                self._on_click()

    class FakePage:
        def __init__(self) -> None:
            self.current_url = ""

        def goto(self, url: str, wait_until: str = "domcontentloaded") -> None:
            self.current_url = url
            urls_visitadas.append(url)

        def locator(self, selector: str) -> FakeLocator:
            # Sesión activa siempre lista en el mock
            if selector == "#pane-side":
                return FakeLocator(visible=True)
            # El segundo número simula no tener cuenta de WhatsApp
            if "5492649999999" in self.current_url and "modal" in selector:
                return FakeLocator(
                    visible=True,
                    text="El número de teléfono compartido a través de la dirección URL no es válido.",
                )
            if "5492649999999" not in self.current_url and 'compose-btn-send' in selector:
                return FakeLocator(
                    visible=True,
                    on_click=lambda: clics_enviar.append(self.current_url),
                )
            return FakeLocator(visible=False)

    class FakeContext:
        def __init__(self) -> None:
            self.pages = [FakePage()]
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class FakeChromium:
        def launch_persistent_context(self, user_data_dir: str, **kwargs: Any) -> FakeContext:
            session_dir_usada.append(user_data_dir)
            return FakeContext()

    class FakePlaywrightCM:
        def __enter__(self) -> Any:
            return SimpleNamespace(chromium=FakeChromium())

        def __exit__(self, *args: Any) -> None:
            return None

    destinatarios = [
        ProveedorB2B(
            item_relacionado="Lote Membranas",
            rubro_relacionado="Membranas e Impermeabilizantes",
            razon_social_o_nombre="Megaflex S.A.",
            tipo_proveedor="Fabricante",
            contacto_telefono_whatsapp="011 15-6000-1111",
            nivel_coincidencia=10,
            justificacion_match="Integral",
            borrador_pedido_cotizacion="Hola, solicitamos cotización consolidada.",
        ),
        ProveedorB2B(
            item_relacionado="Lote Membranas",
            rubro_relacionado="Membranas e Impermeabilizantes",
            razon_social_o_nombre="Sin Cuenta WA SRL",
            tipo_proveedor="Mayorista",
            contacto_telefono_whatsapp="(0264) 15-999-9999",
            nivel_coincidencia=7,
            justificacion_match="Regional",
            borrador_pedido_cotizacion="Hola, solicitamos cotización.",
        ),
        ProveedorB2B(
            item_relacionado="Lote Membranas",
            rubro_relacionado="Membranas e Impermeabilizantes",
            razon_social_o_nombre="Distribuidora Cuyo",
            tipo_proveedor="Distribuidor Oficial",
            contacto_telefono_whatsapp="(0264) 15-412-3456",
            nivel_coincidencia=9,
            justificacion_match="Integral regional",
            borrador_pedido_cotizacion="Hola, solicitamos cotización por lote completo.",
        ),
    ]

    registros = enviar_cola_whatsapp(
        destinatarios=destinatarios,
        delay_min=8,
        delay_max=16,
        session_dir=tmp_path / ".whatsapp_session",
        playwright_factory=FakePlaywrightCM,
        sleep_fn=lambda seg: pausas_registradas.append(seg),
    )

    assert len(registros) == 3
    assert registros[0].estado == "Enviado"
    assert registros[0].telefono_normalizado == "5491160001111"
    assert registros[1].estado == "Sin WhatsApp"
    assert registros[1].telefono_normalizado == "5492649999999"
    assert registros[2].estado == "Enviado"
    assert registros[2].telefono_normalizado == "5492644123456"

    assert len(clics_enviar) == 2
    assert any(".whatsapp_session" in d for d in session_dir_usada)
    # Verificamos que se aplicaron pausas anti-ban en el rango [8, 16]
    pausas_antiban = [p for p in pausas_registradas if 8.0 <= p <= 16.0]
    assert len(pausas_antiban) == 2
