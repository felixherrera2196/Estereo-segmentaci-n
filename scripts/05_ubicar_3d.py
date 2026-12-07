"""Parte 6. Segmenta un SVO completo y ubica cada píxel en el mundo (3D).

Uso:
    python scripts/05_ubicar_3d.py --svo datos/svo/recorrido1.svo2 \
        --pesos runs/segment/maleza/weights/best.pt \
        --altura-camara 0.60 --salida salidas/recorrido1_puntos.npz

Guarda un .npz con:
  puntos   (N, 3)  coordenadas x, y, z en metros (sistema del mundo)
  clases   (N,)    0 suelo, 1 maleza, 2 hojarasca, 3 tronco_rama
  cuadro   (N,)    número de cuadro de cada punto
  trayectoria (M, 3) posición de la cámara en cada cuadro procesado

Separar este paso del mapa (parte 7) permite probar distintos tamaños de
celda sin volver a correr la segmentación.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from estereo_seg.proyeccion import filtrar_por_altura, puntos_etiquetados  # noqa: E402
from estereo_seg.segmentacion import Segmentador, dibujar, leer_objetivo  # noqa: E402
from estereo_seg.zed_io import LectorZED, abrir_zed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--svo", required=True)
    ap.add_argument("--pesos", required=True)
    ap.add_argument("--salida", required=True, help="Archivo .npz de salida")
    ap.add_argument("--altura-camara", type=float, required=True,
                    help="Altura de la cámara sobre el suelo al iniciar (m)")
    ap.add_argument("--cada", type=int, default=3, help="Procesar 1 de cada N cuadros")
    ap.add_argument("--paso", type=int, default=8, help="Tomar 1 de cada N píxeles")
    ap.add_argument("--dist-max", type=float, default=3.0, help="Distancia máxima útil (m)")
    ap.add_argument("--alto-max", type=float, default=1.0,
                    help="Altura máxima de maleza sobre el suelo (m)")
    ap.add_argument("--vistas", type=int, default=50,
                    help="Guardar 1 imagen de revisión cada N cuadros procesados (0 = no)")
    ap.add_argument("--objetivo", default="",
                    help='Clases a mapear con un modelo COCO, p. ej. "chair" (vacío = maleza)')
    args = ap.parse_args()

    salida_dir = os.path.dirname(os.path.abspath(args.salida))
    os.makedirs(salida_dir, exist_ok=True)
    dir_vistas = os.path.join(salida_dir, "vistas")
    if args.vistas:
        os.makedirs(dir_vistas, exist_ok=True)

    seg = Segmentador(args.pesos, objetivo=leer_objetivo(args.objetivo))
    zed = abrir_zed(svo=args.svo, tracking=True)
    lector = LectorZED(zed, mundo=True)
    z_suelo = -args.altura_camara

    todos_p, todas_c, todos_cuadro, trayectoria = [], [], [], []
    procesados = descartados = 0

    while True:
        dato = lector.siguiente()
        if dato is None:
            break
        if not dato["ok"] or dato["idx"] % args.cada != 0:
            continue
        if not dato["tracking_ok"]:
            descartados += 1  # sin posición confiable no sabemos dónde ubicar los puntos
            continue

        etiquetas = seg.segmentar(dato["bgr"])
        p, c = puntos_etiquetados(dato["xyz"], dato["profundidad"], etiquetas,
                                  paso=args.paso, dist_max=args.dist_max)
        p, c = filtrar_por_altura(p, c, z_suelo, alto_max=args.alto_max)

        todos_p.append(p)
        todas_c.append(c)
        todos_cuadro.append(np.full(len(c), dato["idx"], np.int32))
        trayectoria.append(dato["posicion_camara"])
        procesados += 1

        if args.vistas and procesados % args.vistas == 0:
            cv2.imwrite(os.path.join(dir_vistas, f"cuadro_{dato['idx']:06d}.jpg"),
                        dibujar(dato["bgr"], etiquetas))
        if procesados % 20 == 0:
            print(f"  {procesados} cuadros procesados, cuadro actual {dato['idx']}")

    zed.close()
    if not todos_p:
        raise SystemExit("No se procesó ningún cuadro (¿falló el seguimiento de posición?)")

    np.savez_compressed(
        args.salida,
        puntos=np.concatenate(todos_p),
        clases=np.concatenate(todas_c),
        cuadro=np.concatenate(todos_cuadro),
        trayectoria=np.array(trayectoria, np.float32),
    )
    print(f"Listo: {procesados} cuadros, {descartados} descartados sin tracking.")
    print(f"Puntos guardados en {args.salida}")


if __name__ == "__main__":
    main()
