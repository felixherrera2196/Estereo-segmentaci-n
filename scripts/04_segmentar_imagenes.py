"""Parte 5. Prueba el modelo sobre una carpeta de imágenes.

Uso:
    python scripts/04_segmentar_imagenes.py --pesos runs/segment/maleza/weights/best.pt \
        --imagenes datos/imagenes/prueba --salida salidas/segmentacion

Genera:
  - una imagen con las clases pintadas por cada imagen de entrada,
  - cobertura.csv con el % de suelo, maleza y hojarasca de cada imagen.
"""
import argparse
import glob
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from estereo_seg.segmentacion import (  # noqa: E402
    Segmentador, cobertura_en_imagen, dibujar, leer_objetivo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesos", required=True)
    ap.add_argument("--imagenes", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--objetivo", default="",
                    help='Clases a pintar con un modelo COCO, p. ej. "chair" (vacío = maleza)')
    args = ap.parse_args()

    os.makedirs(args.salida, exist_ok=True)
    seg = Segmentador(args.pesos, conf=args.conf, objetivo=leer_objetivo(args.objetivo))

    rutas = sorted(glob.glob(os.path.join(args.imagenes, "*.jpg"))
                   + glob.glob(os.path.join(args.imagenes, "*.png")))
    if not rutas:
        raise SystemExit("No encontré imágenes .jpg o .png")

    with open(os.path.join(args.salida, "cobertura.csv"), "w", encoding="utf-8") as f:
        f.write("imagen,suelo_pct,maleza_pct,hojarasca_pct\n")
        for ruta in rutas:
            bgr = cv2.imread(ruta)
            etiquetas = seg.segmentar(bgr)
            cob = cobertura_en_imagen(etiquetas)
            nombre = os.path.basename(ruta)
            cv2.imwrite(os.path.join(args.salida, nombre), dibujar(bgr, etiquetas))
            f.write(f"{nombre},{cob['suelo']:.2f},{cob['maleza']:.2f},{cob['hojarasca']:.2f}\n")
            print(f"{nombre}: maleza {cob['maleza']:.1f}%")

    print(f"Listo. Revisa {args.salida}")


if __name__ == "__main__":
    main()
