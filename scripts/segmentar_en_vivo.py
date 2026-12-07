"""Modo laboratorio. Segmentación + distancia 3D en vivo, sin entrenar nada.

Usa el modelo YOLO11-seg preentrenado en COCO, que ya reconoce 80 tipos de
objetos (personas, sillas, laptops, botellas, plantas en maceta, ...).
Para cada objeto muestra su clase, su distancia a la cámara y su posición
X, Y, Z en metros.

Uso (con la ZED 2i conectada):
    python scripts/segmentar_en_vivo.py

Con un SVO grabado:
    python scripts/segmentar_en_vivo.py --svo datos/svo/lab1.svo2

Con seguimiento de posición (muestra dónde está la cámara):
    python scripts/segmentar_en_vivo.py --tracking

Teclas:  q = salir,  g = guardar captura en salidas/capturas/
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from estereo_seg.zed_io import LectorZED, abrir_zed  # noqa: E402

NOMBRES_ES = {
    "person": "persona", "chair": "silla", "laptop": "laptop", "bottle": "botella",
    "cup": "taza", "potted plant": "planta", "backpack": "mochila",
    "keyboard": "teclado", "tv": "monitor", "mouse": "mouse",
    "cell phone": "celular", "book": "libro", "dining table": "mesa",
    "couch": "sillon", "handbag": "bolsa", "scissors": "tijeras",
}


def color_de(clase):
    rng = np.random.default_rng(clase * 7 + 3)
    return tuple(int(v) for v in rng.integers(60, 255, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesos", default="yolo11n-seg.pt",
                    help="Modelo COCO; se descarga solo la primera vez")
    ap.add_argument("--svo", default="", help="Opcional: usar un SVO en vez de la cámara")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--tracking", action="store_true",
                    help="Activar seguimiento de posición y mostrar la posición de la cámara")
    args = ap.parse_args()

    modelo = YOLO(args.pesos)
    zed = abrir_zed(svo=args.svo or None, tracking=args.tracking)
    lector = LectorZED(zed, mundo=False)  # coordenadas respecto a la cámara
    os.makedirs("salidas/capturas", exist_ok=True)
    print("Presiona q para salir, g para guardar captura.")

    t_prev = time.time()
    while True:
        dato = lector.siguiente()
        if dato is None:
            break
        if not dato["ok"]:
            continue
        bgr, xyz, prof = dato["bgr"], dato["xyz"], dato["profundidad"]

        r = modelo.predict(bgr, conf=args.conf, retina_masks=True, verbose=False)[0]
        vista = bgr.copy()

        if r.masks is not None:
            mascaras = r.masks.data.cpu().numpy() > 0.5
            clases = r.boxes.cls.cpu().numpy().astype(int)
            cajas = r.boxes.xyxy.cpu().numpy().astype(int)

            capa = vista.copy()
            for m, c in zip(mascaras, clases):
                capa[m] = color_de(c)
            cv2.addWeighted(capa, 0.45, vista, 0.55, 0, vista)

            for m, c, (x1, y1, x2, y2) in zip(mascaras, clases, cajas):
                d = prof[m]
                p = xyz[m]
                validos = np.isfinite(d)
                nombre = NOMBRES_ES.get(modelo.names[c], modelo.names[c])
                if validos.sum() < 20:
                    texto = f"{nombre}: sin profundidad"
                else:
                    dist = float(np.median(d[validos]))
                    px, py, pz = np.median(p[np.isfinite(p).all(axis=1)], axis=0)
                    texto = f"{nombre} {dist:.2f} m  (x={px:.2f} y={py:.2f} z={pz:.2f})"
                cv2.rectangle(vista, (x1, y1), (x2, y2), color_de(c), 2)
                cv2.putText(vista, texto, (x1, max(y1 - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
                cv2.putText(vista, texto, (x1, max(y1 - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        t = time.time()
        fps = 1.0 / max(t - t_prev, 1e-6)
        t_prev = t
        cv2.putText(vista, f"{fps:.1f} fps", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if args.tracking:
            cx, cy, cz = dato["posicion_camara"]
            estado = "OK" if dato["tracking_ok"] else "buscando..."
            cv2.putText(vista, f"camara x={cx:.2f} y={cy:.2f} z={cz:.2f} m  [{estado}]",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("ZED 2i + YOLO11-seg", vista)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q"):
            break
        if tecla == ord("g"):
            ruta = f"salidas/capturas/captura_{int(t)}.jpg"
            cv2.imwrite(ruta, vista)
            print("Guardada", ruta)

    zed.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
