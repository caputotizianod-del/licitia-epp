"""
Módulo de Auditoría Visual de EPP con Ultralytics YOLOv8 (Hito 3 - LicitIA-EPP).

Funcionalidades principales:
1. Inferencia sobre imágenes de cuadrillas operativas (poda en altura, obra menor,
   mantenimiento) para detectar trabajadores y Elementos de Protección Personal.
2. Cruce automático entre los EPP exigidos por el pliego (Hito 2) y los EPP
   detectados en la imagen, emitiendo un reporte estructurado (`ReporteAuditoriaEPP`)
   con imagen anotada, faltantes y nivel de riesgo.
3. Pipeline reproducible de fine-tuning (`entrenar_modelo_epp`) para ajustar
   YOLOv8 con un dataset etiquetado de EPP (formato YOLO / Roboflow).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import unicodedata
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from ultralytics import YOLO

load_dotenv()

YOLO_MODEL_PATH_DEFAULT = os.getenv("YOLO_MODEL_PATH", "models/yolov8_epp.pt")
YOLO_FALLBACK_MODEL = "yolov8n.pt"


# ==============================================================================
# 1. NORMALIZACIÓN DE CLASES DE EPP (compatibilidad con datasets Roboflow/YOLO)
# ==============================================================================

# Mapea sinónimos frecuentes (en español e inglés) a nombres canónicos de EPP
MAPA_ALIASES_EPP: dict[str, str] = {
    # Casco
    "casco": "casco",
    "casco de seguridad": "casco",
    "helmet": "casco",
    "hardhat": "casco",
    "hard hat": "casco",
    "safety helmet": "casco",
    "safety_helmet": "casco",
    # Arnés
    "arnes": "arnes",
    "arnes de seguridad": "arnes",
    "harness": "arnes",
    "safety harness": "arnes",
    "safety_harness": "arnes",
    "fall arrest": "arnes",
    # Guantes
    "guante": "guantes",
    "guantes": "guantes",
    "guantes de seguridad": "guantes",
    "guantes dielectricos": "guantes",
    "glove": "guantes",
    "gloves": "guantes",
    "safety gloves": "guantes",
    # Gafas / antiparras
    "gafas": "gafas de seguridad",
    "gafas de seguridad": "gafas de seguridad",
    "lentes": "gafas de seguridad",
    "lentes de seguridad": "gafas de seguridad",
    "antiparras": "gafas de seguridad",
    "goggles": "gafas de seguridad",
    "glasses": "gafas de seguridad",
    "safety glasses": "gafas de seguridad",
    "safety_glasses": "gafas de seguridad",
    "eye protection": "gafas de seguridad",
    # Chaleco reflectivo
    "chaleco": "chaleco reflectivo",
    "chaleco reflectivo": "chaleco reflectivo",
    "chaleco alta visibilidad": "chaleco reflectivo",
    "vest": "chaleco reflectivo",
    "safety vest": "chaleco reflectivo",
    "safety_vest": "chaleco reflectivo",
    "hi-vis": "chaleco reflectivo",
    # Calzado de seguridad
    "calzado": "calzado de seguridad",
    "calzado de seguridad": "calzado de seguridad",
    "botas": "calzado de seguridad",
    "botines": "calzado de seguridad",
    "boots": "calzado de seguridad",
    "safety boots": "calzado de seguridad",
    "shoes": "calzado de seguridad",
    # Protección auditiva
    "protector auditivo": "proteccion auditiva",
    "proteccion auditiva": "proteccion auditiva",
    "earmuffs": "proteccion auditiva",
    "earplugs": "proteccion auditiva",
    # Persona / trabajador
    "person": "persona",
    "persona": "persona",
    "worker": "persona",
    "trabajador": "persona",
}

# Clases canónicas que efectivamente corresponden a EPP (excluyendo "persona")
CLASES_EPP_CONOCIDAS: set[str] = {
    v for v in MAPA_ALIASES_EPP.values() if v != "persona"
}

# Clases negativas explícitas que algunos datasets PPE entrenan (ej. "NO-Hardhat")
MAPA_ALERTAS_NEGATIVAS: dict[str, str] = {
    "no-hardhat": "sin_casco",
    "no hardhat": "sin_casco",
    "no-helmet": "sin_casco",
    "no helmet": "sin_casco",
    "sin casco": "sin_casco",
    "sin_casco": "sin_casco",
    "no-safety vest": "sin_chaleco",
    "no-vest": "sin_chaleco",
    "sin chaleco": "sin_chaleco",
    "sin_chaleco": "sin_chaleco",
    "no-gloves": "sin_guantes",
    "sin guantes": "sin_guantes",
    "no-goggles": "sin_gafas",
    "no-glasses": "sin_gafas",
    "sin gafas": "sin_gafas",
    "no-harness": "sin_arnes",
    "sin arnes": "sin_arnes",
}


def _limpiar_texto_etiqueta(texto: str) -> str:
    """Quita tildes, pasa a minúsculas y normaliza guiones/espacios."""
    sin_tildes = "".join(
        c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn"
    )
    limpio = sin_tildes.lower().replace("_", " ").strip()
    return " ".join(limpio.split())


def normalizar_etiqueta_epp(etiqueta: str) -> str:
    """Convierte una etiqueta cruda de YOLO o del pliego a su nombre canónico."""
    clave = _limpiar_texto_etiqueta(etiqueta)
    if clave in MAPA_ALERTAS_NEGATIVAS:
        return MAPA_ALERTAS_NEGATIVAS[clave]
    if clave in MAPA_ALIASES_EPP:
        return MAPA_ALIASES_EPP[clave]

    # Búsqueda por subcadena para frases del pliego (ej. "casco dieléctrico tipo II")
    for alias, canonico in MAPA_ALIASES_EPP.items():
        if alias in clave:
            return canonico

    return clave


# ==============================================================================
# 2. ESQUEMAS PYDANTIC DEL REPORTE DE AUDITORÍA VISUAL
# ==============================================================================


class DeteccionYOLO(BaseModel):
    """Representa una caja delimitadora individual predicha por YOLOv8."""

    clase_original: str
    clase_normalizada: str
    confianza: float = Field(ge=0.0, le=1.0)
    bbox_xyxy: list[float] = Field(description="[x1, y1, x2, y2] en píxeles.")


class ReporteAuditoriaEPP(BaseModel):
    """Resultado estructurado de la auditoría visual de una cuadrilla."""

    imagen_entrada: str
    imagen_anotada: str | None = None
    modelo_usado: str
    modo_modelo: str = Field(
        description="'custom_epp' si usa pesos entrenados para EPP, o 'base_coco_fallback' si usa yolov8n.pt."
    )
    personas_detectadas: int
    epp_exigidos: list[str]
    epp_detectados: list[str]
    epp_faltantes: list[str]
    alertas_negativas: list[str] = Field(
        default_factory=list,
        description="Infracciones explícitas detectadas por el modelo (ej. 'sin_casco').",
    )
    cumple_pliego: bool
    nivel_riesgo: str = Field(description="'BAJO', 'MEDIO' o 'ALTO'.")
    detecciones: list[DeteccionYOLO] = Field(default_factory=list)
    resumen: str


# ==============================================================================
# 3. CARGA DEL MODELO E INFERENCIA DE AUDITORÍA
# ==============================================================================


def resolver_modelo_yolo(ruta_modelo: str | Path | None = None) -> tuple[str, str]:
    """
    Determina qué archivo de pesos YOLOv8 cargar.
    Prioriza el modelo fine-tuneado de EPP (`models/yolov8_epp.pt`). Si todavía
    no existe, recurre al modelo base `yolov8n.pt` (COCO) informando el fallback.
    """
    candidato = Path(ruta_modelo or YOLO_MODEL_PATH_DEFAULT)
    if candidato.exists():
        return str(candidato), "custom_epp"
    return YOLO_FALLBACK_MODEL, "base_coco_fallback"


def extraer_epp_desde_ficha_json(ruta_ficha_json: str | Path) -> list[str]:
    """
    Lee el JSON de `FichaLicitacion` generado en el Hito 2 y devuelve la lista
    de elementos EPP exigidos y normalizados.
    """
    datos = json.loads(Path(ruta_ficha_json).read_text(encoding="utf-8"))
    exigencias = datos.get("exigencias_epp", [])
    epp_lista: list[str] = []
    for item in exigencias:
        if item.get("obligatorio", True) and item.get("elemento"):
            canonico = normalizar_etiqueta_epp(str(item["elemento"]))
            if canonico not in epp_lista:
                epp_lista.append(canonico)
    return epp_lista


def auditar_imagen_epp(
    ruta_imagen: str | Path,
    epp_exigidos: list[str] | None = None,
    ruta_modelo: str | Path | None = None,
    confianza: float = 0.25,
    guardar_imagen_en: str | Path | None = None,
) -> ReporteAuditoriaEPP:
    """
    Ejecuta inferencia YOLOv8 sobre una imagen y verifica el cumplimiento de los
    EPP exigidos por el pliego licitatorio.

    Args:
        ruta_imagen: Ruta a la fotografía de la cuadrilla (JPG/PNG/WebP).
        epp_exigidos: Lista de EPP exigidos por el pliego (ej. ["casco", "arnes"]).
        ruta_modelo: Ruta opcional a los pesos .pt de YOLOv8.
        confianza: Umbral mínimo de confianza para aceptar detecciones (0.0 - 1.0).
        guardar_imagen_en: Ruta opcional para guardar la imagen con cajas dibujadas.
    """
    img_path = Path(ruta_imagen)
    if not img_path.exists():
        raise FileNotFoundError(f"No se encontró la imagen a auditar: {img_path}")

    modelo_str, modo_modelo = resolver_modelo_yolo(ruta_modelo)
    modelo = YOLO(modelo_str)

    # Ejecutamos inferencia
    resultados = modelo.predict(source=str(img_path), conf=confianza, verbose=False)
    resultado = resultados[0]
    nombres_clases: dict[int, str] = resultado.names

    detecciones: list[DeteccionYOLO] = []
    personas_detectadas = 0
    epp_detectados_set: set[str] = set()
    alertas_negativas_set: set[str] = set()

    if resultado.boxes is not None:
        for box in resultado.boxes:
            cls_id = int(box.cls[0].item())
            conf = round(float(box.conf[0].item()), 4)
            xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]

            clase_orig = str(nombres_clases.get(cls_id, f"clase_{cls_id}"))
            clase_norm = normalizar_etiqueta_epp(clase_orig)

            detecciones.append(
                DeteccionYOLO(
                    clase_original=clase_orig,
                    clase_normalizada=clase_norm,
                    confianza=conf,
                    bbox_xyxy=xyxy,
                )
            )

            if clase_norm == "persona":
                personas_detectadas += 1
            elif clase_norm.startswith("sin_"):
                alertas_negativas_set.add(clase_norm)
            elif clase_norm in CLASES_EPP_CONOCIDAS:
                epp_detectados_set.add(clase_norm)

    # Normalizamos los EPP exigidos por el pliego
    exigidos_norm: list[str] = []
    for item in epp_exigidos or []:
        canon = normalizar_etiqueta_epp(item)
        if canon not in exigidos_norm:
            exigidos_norm.append(canon)

    epp_detectados = sorted(epp_detectados_set)
    alertas_negativas = sorted(alertas_negativas_set)
    epp_faltantes = [epp for epp in exigidos_norm if epp not in epp_detectados_set]

    # Guardamos imagen anotada si se solicitó
    ruta_anotada_str: str | None = None
    if guardar_imagen_en is not None:
        destino = Path(guardar_imagen_en)
        destino.parent.mkdir(parents=True, exist_ok=True)
        resultado.save(filename=str(destino))
        ruta_anotada_str = str(destino)

    # Evaluación de cumplimiento y nivel de riesgo
    if not exigidos_norm and not alertas_negativas:
        cumple = True
        nivel_riesgo = "BAJO"
    elif not epp_faltantes and not alertas_negativas:
        cumple = True
        nivel_riesgo = "BAJO"
    else:
        cumple = False
        # Riesgo ALTO si falta casco o arnés (riesgo de vida/altura) o hay >1 faltante
        criticos = {"casco", "arnes"}
        hay_critico = bool(criticos.intersection(epp_faltantes)) or bool(
            {"sin_casco", "sin_arnes"}.intersection(alertas_negativas)
        )
        nivel_riesgo = "ALTO" if (hay_critico or len(epp_faltantes) >= 2) else "MEDIO"

    # Resumen legible para humanos y para el agente MCP / Streamlit
    nota_fallback = ""
    if modo_modelo == "base_coco_fallback":
        nota_fallback = (
            " [AVISO: se usó el modelo base COCO 'yolov8n.pt' porque aún no existe "
            f"'{YOLO_MODEL_PATH_DEFAULT}'; este modelo detecta personas pero requiere "
            "fine-tuning con dataset de EPP para detectar cascos/arneses/guantes/gafas.]"
        )

    if not exigidos_norm:
        resumen = (
            f"Se detectaron {personas_detectadas} persona(s) y {len(epp_detectados)} tipo(s) "
            f"de EPP. No se especificaron EPP exigidos para contrastar.{nota_fallback}"
        )
    elif cumple:
        resumen = (
            f"CUMPLE: se detectaron {personas_detectadas} persona(s) y todos los EPP "
            f"exigidos ({', '.join(exigidos_norm)}).{nota_fallback}"
        )
    else:
        resumen = (
            f"NO CUMPLE (Riesgo {nivel_riesgo}): se detectaron {personas_detectadas} persona(s). "
            f"EPP faltantes: {', '.join(epp_faltantes) or 'ninguno'}."
            + (f" Alertas explícitas: {', '.join(alertas_negativas)}." if alertas_negativas else "")
            + nota_fallback
        )

    return ReporteAuditoriaEPP(
        imagen_entrada=str(img_path),
        imagen_anotada=ruta_anotada_str,
        modelo_usado=modelo_str,
        modo_modelo=modo_modelo,
        personas_detectadas=personas_detectadas,
        epp_exigidos=exigidos_norm,
        epp_detectados=epp_detectados,
        epp_faltantes=epp_faltantes,
        alertas_negativas=alertas_negativas,
        cumple_pliego=cumple,
        nivel_riesgo=nivel_riesgo,
        detecciones=detecciones,
        resumen=resumen,
    )


# ==============================================================================
# 4. ENTRENAMIENTO / FINE-TUNING DE YOLOv8 PARA EPP
# ==============================================================================


def crear_plantilla_dataset_yaml(ruta_salida: str | Path = "data/dataset_epp_ejemplo.yaml") -> Path:
    """
    Crea un archivo `data.yaml` de referencia (formato Ultralytics/Roboflow)
    para entrenar el detector propio de EPP.
    """
    contenido = """# Plantilla de dataset en formato Ultralytics YOLO para LicitIA-EPP
# Podés descargar un dataset etiquetado desde Roboflow Universe (exportación "YOLOv8")
# y apuntar `path` a la carpeta descargada.

path: data/dataset_epp
train: train/images
val: valid/images
test: test/images

names:
  0: casco
  1: arnes
  2: guantes
  3: gafas_seguridad
  4: chaleco_reflectivo
  5: persona
"""
    destino = Path(ruta_salida)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(contenido, encoding="utf-8")
    return destino


def entrenar_modelo_epp(
    data_yaml: str | Path,
    modelo_base: str = "yolov8n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    destino_pesos: str | Path = YOLO_MODEL_PATH_DEFAULT,
    nombre_experimento: str = "licitia_epp",
) -> Path:
    """
    Realiza transfer learning / fine-tuning de YOLOv8 sobre un dataset de EPP
    y copia automáticamente el mejor modelo (`best.pt`) a `models/yolov8_epp.pt`.
    """
    yaml_path = Path(data_yaml)
    if not yaml_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo data.yaml: {yaml_path}")

    modelo = YOLO(modelo_base)
    resultados = modelo.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project="runs/detect",
        name=nombre_experimento,
        exist_ok=True,
    )

    mejor_peso = Path(resultados.save_dir) / "weights" / "best.pt"
    destino = Path(destino_pesos)
    destino.parent.mkdir(parents=True, exist_ok=True)

    if mejor_peso.exists():
        shutil.copy2(mejor_peso, destino)
    else:
        raise FileNotFoundError(
            f"El entrenamiento finalizó pero no se encontró '{mejor_peso}'."
        )

    return destino


# ==============================================================================
# 5. CLI DE PRUEBA PARA EL HITO 3
# ==============================================================================


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LicitIA-EPP (Hito 3) - Auditoría visual y entrenamiento YOLOv8 para EPP."
    )
    subparsers = parser.add_subparsers(dest="comando", required=True)

    # Subcomando: auditar
    p_auditar = subparsers.add_parser("auditar", help="Audita una imagen contra EPP exigidos.")
    p_auditar.add_argument("imagen", type=str, help="Ruta a la imagen de la cuadrilla.")
    p_auditar.add_argument(
        "--epp",
        nargs="*",
        default=[],
        help="Lista de EPP exigidos (ej: --epp casco arnes guantes).",
    )
    p_auditar.add_argument(
        "--ficha-json",
        type=str,
        default=None,
        help="Ruta opcional a una ficha JSON del Hito 2 para leer los EPP exigidos automáticamente.",
    )
    p_auditar.add_argument(
        "--modelo",
        type=str,
        default=None,
        help="Ruta opcional a pesos .pt personalizados.",
    )
    p_auditar.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Umbral de confianza (default: 0.25).",
    )
    p_auditar.add_argument(
        "--salida-img",
        type=str,
        default="data/salidas/auditoria_anotada.jpg",
        help="Ruta donde guardar la imagen con bounding boxes.",
    )

    # Subcomando: entrenar
    p_entrenar = subparsers.add_parser("entrenar", help="Fine-tuning de YOLOv8 con dataset EPP.")
    p_entrenar.add_argument("data_yaml", type=str, help="Ruta al archivo data.yaml del dataset.")
    p_entrenar.add_argument("--modelo-base", type=str, default="yolov8n.pt")
    p_entrenar.add_argument("--epochs", type=int, default=50)
    p_entrenar.add_argument("--imgsz", type=int, default=640)
    p_entrenar.add_argument("--batch", type=int, default=16)

    # Subcomando: plantilla-yaml
    subparsers.add_parser(
        "plantilla-yaml",
        help="Genera data/dataset_epp_ejemplo.yaml como guía para armar tu dataset.",
    )

    return parser


if __name__ == "__main__":
    args = _construir_parser().parse_args()

    if args.comando == "plantilla-yaml":
        ruta = crear_plantilla_dataset_yaml()
        print(f"Plantilla generada en: {ruta}")

    elif args.comando == "entrenar":
        peso_final = entrenar_modelo_epp(
            data_yaml=args.data_yaml,
            modelo_base=args.modelo_base,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
        )
        print(f"Entrenamiento finalizado. Modelo guardado en: {peso_final}")

    elif args.comando == "auditar":
        epp_objetivo = list(args.epp)
        if args.ficha_json:
            epp_ficha = extraer_epp_desde_ficha_json(args.ficha_json)
            for item in epp_ficha:
                if item not in epp_objetivo:
                    epp_objetivo.append(item)

        reporte = auditar_imagen_epp(
            ruta_imagen=args.imagen,
            epp_exigidos=epp_objetivo,
            ruta_modelo=args.modelo,
            confianza=args.conf,
            guardar_imagen_en=args.salida_img,
        )
        print(reporte.model_dump_json(indent=2))
