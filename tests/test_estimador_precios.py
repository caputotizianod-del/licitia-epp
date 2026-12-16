"""
Tests unitarios para el Estimador de Precios de Mercado y Presupuesto Total
(`src/sourcing/estimador_precios.py`) y la pestaña Excel `Presupuesto_Estimado`.

Valida sin consumir créditos reales de Serper.dev ni Gemini:
1. Parseo de cantidades en formato argentino (`50`, `120 pares`, `1.500`, `2,5`, `A definir`).
2. Cálculo determinístico de subtotales (`cantidad * precio_unitario_mayorista_est`),
   total mayorista, flete a San Juan y oferta sugerida con margen.
3. Recálculo interactivo en vivo (`recalcular_presupuesto`) al cambiar margen y flete.
4. Generación de la pestaña `"Presupuesto_Estimado"` en Excel con fórmulas dinámicas
   (`=C2*E2`, `=SUM(F2:F3)`, `=F5+F6`, `=F7*(1+F8)`).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openpyxl import load_workbook

from src.schemas.sourcing import EstimacionItem, ItemPliego
from src.sourcing.estimador_precios import (
    construir_queries_precio_ar,
    estimar_presupuesto_licitacion,
    formatear_ars,
    parsear_cantidad_numerica,
    recalcular_presupuesto,
)
from src.sourcing.exportador_excel import (
    NOMBRE_HOJA_PRESUPUESTO,
    exportar_sourcing_excel,
)
from src.sourcing.sourcing_b2b import ClienteSerperAR


@pytest.mark.parametrize(
    ("entrada", "esperado"),
    [
        ("50", 50.0),
        ("120 pares", 120.0),
        ("1.500", 1500.0),
        ("1.250,50 kg", 1250.5),
        ("2,5 litros", 2.5),
        ("A definir", 1.0),
        ("", 1.0),
        (None, 1.0),
        (30, 30.0),
    ],
)
def test_parsear_cantidad_numerica(entrada: Any, esperado: float) -> None:
    assert parsear_cantidad_numerica(entrada) == esperado


def test_construir_queries_precio_ar_incluye_mercadolibre_y_argentina() -> None:
    item = ItemPliego(
        item_id="R1",
        descripcion="Membrana asfáltica con aluminio 4mm",
        especificaciones_tecnicas="Rollo 10m2 peso 40kg norma IRAM",
        cantidad="30",
        unidad="rollos",
    )
    queries = construir_queries_precio_ar(item)
    assert len(queries) == 2
    assert "precio Argentina" in queries[0]
    assert queries[1].startswith("site:mercadolibre.com.ar")


def test_estimar_presupuesto_calcula_subtotales_margen_y_excel_con_formulas(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    items = [
        ItemPliego(
            item_id="Renglón 1",
            descripcion="Botín de seguridad puntera de acero",
            especificaciones_tecnicas="Norma IRAM 3610, dieléctrico",
            cantidad="50 pares",
            unidad="pares",
        ),
        ItemPliego(
            item_id="Renglón 2",
            descripcion="Casco de seguridad con barboquejo",
            especificaciones_tecnicas="Clase E dieléctrico IRAM 3620",
            cantidad="20",
            unidad="unidades",
        ),
    ]

    queries_recibidas: list[str] = []

    async def mock_post_serper(
        self: ClienteSerperAR,
        endpoint: str,
        payload: dict[str, Any],
        http_client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        assert payload["gl"] == "ar"
        assert payload["hl"] == "es"
        assert payload["num"] == 10
        queries_recibidas.append(payload["q"])
        if "Botín" in payload["q"]:
            return {
                "organic": [
                    {
                        "title": "Botin Seguridad Boris IRAM 3610 | MercadoLibre",
                        "link": "https://articulo.mercadolibre.com.ar/MLA-111",
                        "snippet": "$ 60.000 en 6 cuotas sin interés.",
                    }
                ]
            }
        return {
            "organic": [
                {
                    "title": "Casco Libus Milenium Clase E | MercadoLibre",
                    "link": "https://articulo.mercadolibre.com.ar/MLA-222",
                    "snippet": "Precio $ 20.000 entrega inmediata.",
                }
            ]
        }

    monkeypatch.setattr(ClienteSerperAR, "_post_serper", mock_post_serper)

    def mock_generar(cliente: Any, modelo: str, contents: Any, config: Any) -> Any:
        assert config.response_schema is EstimacionItem
        texto = str(contents)
        assert "SIN aplicar ningún descuento" in texto
        if "Renglón 1" in texto:
            est = EstimacionItem(
                item_id="Renglón 1",
                descripcion="Botín de seguridad puntera de acero",
                cantidad=50.0,
                precio_unitario_minorista_ref=60_000.0,
                # Aunque el LLM intentara devolver un precio menor, Python respeta el tope minorista (60_000)
                precio_unitario_mayorista_est=45_000.0,
                subtotal_mayorista_est=999.0,
                rango_min_max_unitario="$ 55.000 - $ 65.000",
                nivel_confianza="Alta",
                fuentes_referencia=["https://articulo.mercadolibre.com.ar/MLA-111"],
                nota_calculo="Precio tope minorista vigente en MercadoLibre AR, sin descuento.",
            )
            return SimpleNamespace(text=est.model_dump_json())

        est2 = EstimacionItem(
            item_id="Renglón 2",
            descripcion="Casco de seguridad con barboquejo",
            cantidad=20.0,
            precio_unitario_minorista_ref=20_000.0,
            precio_unitario_mayorista_est=20_000.0,
            subtotal_mayorista_est=400_000.0,
            rango_min_max_unitario="$ 18.000 - $ 22.000",
            nivel_confianza="Media",
            fuentes_referencia=["https://articulo.mercadolibre.com.ar/MLA-222"],
            nota_calculo="Precio tope minorista de mercado AR, sin descuento.",
        )
        return SimpleNamespace(text=est2.model_dump_json())

    monkeypatch.setattr("src.sourcing.estimador_precios._generar_con_reintento", mock_generar)

    cliente_serper = ClienteSerperAR(api_key="fake_key", pausa_rate_limit_seg=0.0)
    presupuesto = estimar_presupuesto_licitacion(
        items=items,
        margen_pct=25.0,
        flete_ars=150_000.0,
        cliente_serper=cliente_serper,
        cliente_gemini=object(),  # type: ignore[arg-type]
    )

    assert len(queries_recibidas) == 4
    assert len(presupuesto.items_estimados) == 2

    # Verificamos que se usa el precio tope minorista sin descuento (50*60000=3_000_000 y 20*20000=400_000)
    assert presupuesto.items_estimados[0].precio_unitario_mayorista_est == 60_000.0
    assert presupuesto.items_estimados[0].subtotal_mayorista_est == 3_000_000.0
    assert presupuesto.items_estimados[1].subtotal_mayorista_est == 400_000.0

    # Total tope minorista = 3_400_000; + flete 150_000 = 3_550_000; * 1.25 = 4_437_500
    assert presupuesto.total_costo_mayorista_est == 3_400_000.0
    assert presupuesto.flete_estimado_ars == 150_000.0
    assert presupuesto.margen_sugerido_pct == 25.0
    assert presupuesto.precio_oferta_sugerido_total == 4_437_500.0
    assert formatear_ars(presupuesto.precio_oferta_sugerido_total) == "$ 4.437.500"

    # Recálculo interactivo sin volver a llamar a Serper ni Gemini
    recalculado = recalcular_presupuesto(presupuesto, margen_pct=30.0, flete_ars=200_000.0)
    # (3_400_000 + 200_000) * 1.30 = 4_680_000
    assert recalculado.precio_oferta_sugerido_total == 4_680_000.0

    # Exportación a Excel y verificación de fórmulas dinámicas en Presupuesto_Estimado
    ruta_xlsx = tmp_path / "presupuesto_test.xlsx"
    exportar_sourcing_excel(
        resultado=None,
        ruta_salida=ruta_xlsx,
        presupuesto=recalculado,
    )
    assert ruta_xlsx.exists()

    wb = load_workbook(ruta_xlsx, data_only=False)
    assert NOMBRE_HOJA_PRESUPUESTO in wb.sheetnames
    ws = wb[NOMBRE_HOJA_PRESUPUESTO]

    # Filas de ítems (filas 2 y 3) con fórmulas de subtotal =C{r}*E{r}
    assert ws["C2"].value == 50.0
    assert ws["E2"].value == 60_000.0
    assert ws["F2"].value == "=C2*E2"
    assert ws["F3"].value == "=C3*E3"

    # Bloque de resumen debajo (fila 5 = Total, 6 = Flete, 7 = Costo+Flete, 8 = Margen, 9 = Oferta)
    assert ws["F5"].value == "=SUM(F2:F3)"
    assert ws["F6"].value == 200_000.0
    assert ws["F7"].value == "=F5+F6"
    assert ws["F8"].value == pytest.approx(0.30)
    assert ws["F9"].value == "=F7*(1+F8)"
