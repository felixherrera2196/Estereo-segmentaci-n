"""Segmentación con YOLO-seg (Ultralytics).

Convierte la salida de YOLO (una máscara por planta/objeto) en un
"mapa de etiquetas": una imagen del mismo tamaño que la original donde cada
píxel vale 0 (suelo), 1 (maleza), 2 (hojarasca) o 3 (tronco_rama).
"""
import cv2
import numpy as np
from ultralytics import YOLO

from . import HOJARASCA, MALEZA, NOMBRES_CLASE, SUELO, TRONCO_RAMA, COLORES_BGR

# Nombre de clase en Roboflow -> código interno
_NOMBRE_A_CODIGO = {
    "maleza": MALEZA,
    "hojarasca": HOJARASCA,
    "tronco_rama": TRONCO_RAMA,
    "tronco": TRONCO_RAMA,
    "rama": TRONCO_RAMA,
    "rama_naranjo": TRONCO_RAMA,
}

# Si dos máscaras se enciman, gana la de mayor prioridad
# (lo que está más cerca de la cámara suele ser la rama o la maleza).
_PRIORIDAD = {HOJARASCA: 0, MALEZA: 1, TRONCO_RAMA: 2}


def _normalizar(nombre):
    return nombre.strip().lower().replace(" ", "_").replace("/", "_").replace("-", "_")


def leer_objetivo(texto):
    """Convierte "chair,potted plant" en ["chair", "potted_plant"] (o None si está vacío)."""
    if not texto:
        return None
    return [_normalizar(t) for t in texto.split(",") if t.strip()]


class Segmentador:
    """Segmenta una imagen y devuelve el mapa de etiquetas.

    objetivo: lista de nombres de clase del modelo que se tratarán como la
              clase de interés (código 1). Sirve para practicar con el modelo
              preentrenado de COCO, por ejemplo objetivo=["chair"].
              Si es None, se usan las clases de maleza del proyecto.
    """

    def __init__(self, pesos, conf=0.25, imgsz=1024, device=None, objetivo=None):
        self.modelo = YOLO(pesos)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device

        if objetivo:
            tabla = {_normalizar(n): MALEZA for n in objetivo}
        else:
            tabla = _NOMBRE_A_CODIGO

        self.indice_a_codigo = {}
        for idx, nombre in self.modelo.names.items():
            codigo = tabla.get(_normalizar(nombre))
            if codigo is not None:
                self.indice_a_codigo[int(idx)] = codigo
        if MALEZA not in self.indice_a_codigo.values():
            buscadas = objetivo or ["maleza"]
            raise ValueError(
                f"El modelo no tiene ninguna de estas clases: {buscadas}. "
                f"Clases del modelo: {list(self.modelo.names.values())}")

    def segmentar(self, bgr):
        """Devuelve el mapa de etiquetas (alto, ancho) uint8."""
        alto, ancho = bgr.shape[:2]
        etiquetas = np.full((alto, ancho), SUELO, np.uint8)

        r = self.modelo.predict(bgr, imgsz=self.imgsz, conf=self.conf,
                                retina_masks=True, verbose=False,
                                device=self.device)[0]
        if r.masks is None:
            return etiquetas

        mascaras = r.masks.data.cpu().numpy() > 0.5
        clases = r.boxes.cls.cpu().numpy().astype(int)

        codigos = [self.indice_a_codigo.get(c) for c in clases]
        orden = sorted(
            (i for i, c in enumerate(codigos) if c is not None),
            key=lambda i: _PRIORIDAD[codigos[i]])

        for i in orden:
            m = mascaras[i]
            if m.shape != (alto, ancho):
                m = cv2.resize(m.astype(np.uint8), (ancho, alto),
                               interpolation=cv2.INTER_NEAREST).astype(bool)
            etiquetas[m] = codigos[i]
        return etiquetas


def cobertura_en_imagen(etiquetas):
    """Porcentaje de píxeles de cada clase (ignora tronco/rama en el total)."""
    suelo_visible = etiquetas != TRONCO_RAMA
    total = max(int(suelo_visible.sum()), 1)
    return {
        NOMBRES_CLASE[c]: 100.0 * float((etiquetas == c).sum()) / total
        for c in (SUELO, MALEZA, HOJARASCA)
    }


def dibujar(bgr, etiquetas, alfa=0.45):
    """Pinta las clases sobre la imagen para revisarlas a ojo."""
    salida = bgr.copy()
    capa = bgr.copy()
    for codigo, color in COLORES_BGR.items():
        capa[etiquetas == codigo] = color
    cv2.addWeighted(capa, alfa, salida, 1 - alfa, 0, salida)
    return salida
