"""Parte 2. Extrae imágenes de un SVO para etiquetarlas en Roboflow.

Uso:
    python scripts/02_extraer_imagenes.py --svo datos/svo/recorrido1.svo2 \
        --salida datos/imagenes/recorrido1 --cada 15

--cada 15 -> guarda 1 de cada 15 cuadros (a 15 fps = 1 imagen por segundo),
             para no tener cientos de imágenes casi idénticas.
"""
import argparse
import os

import cv2
import pyzed.sl as sl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--svo", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--cada", type=int, default=15)
    args = ap.parse_args()

    os.makedirs(args.salida, exist_ok=True)

    init = sl.InitParameters()
    init.set_from_svo_file(args.svo)
    init.svo_real_time_mode = False
    init.depth_mode = sl.DEPTH_MODE.NONE

    zed = sl.Camera()
    err = zed.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        raise SystemExit(f"No se pudo abrir el SVO: {err}")

    print(f"Cuadros en el SVO: {zed.get_svo_number_of_frames()}")
    imagen = sl.Mat()
    base = os.path.splitext(os.path.basename(args.svo))[0]
    guardadas = 0

    while True:
        err = zed.grab()
        if err == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
            break
        if err != sl.ERROR_CODE.SUCCESS:
            continue
        idx = zed.get_svo_position()
        if idx % args.cada != 0:
            continue
        zed.retrieve_image(imagen, sl.VIEW.LEFT)
        bgr = cv2.cvtColor(imagen.get_data(), cv2.COLOR_BGRA2BGR)
        cv2.imwrite(os.path.join(args.salida, f"{base}_{idx:06d}.jpg"), bgr)
        guardadas += 1

    zed.close()
    print(f"Listo: {guardadas} imágenes en {args.salida}")


if __name__ == "__main__":
    main()
