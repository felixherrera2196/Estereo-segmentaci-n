"""Parte 4. Revisa el archivo .npz que genera ubicar_3d.py.

Uso:
    python scripts/revisar_puntos.py salidas/lab1_puntos.npz
"""
import sys

import numpy as np

NOMBRES = {0: "suelo / piso", 1: "objetivo (maleza o el objeto elegido)",
           2: "hojarasca", 3: "tronco_rama"}


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Uso: python scripts/revisar_puntos.py archivo.npz")
    d = np.load(sys.argv[1])
    p, c, tray = d["puntos"], d["clases"], d["trayectoria"]

    print(f"Puntos totales:     {len(p):,}")
    print(f"Cuadros procesados: {len(np.unique(d['cuadro']))}")
    for codigo, n in zip(*np.unique(c, return_counts=True)):
        print(f"  {NOMBRES.get(int(codigo), codigo)}: {n:,} puntos ({100 * n / len(c):.1f}%)")

    print("Rango de coordenadas (m):")
    for eje, i in (("x", 0), ("y", 1), ("z", 2)):
        print(f"  {eje}: {p[:, i].min():.2f} a {p[:, i].max():.2f}")

    if len(tray) > 1:
        recorrido = np.linalg.norm(np.diff(tray, axis=0), axis=1).sum()
        print(f"Distancia recorrida por la cámara: {recorrido:.2f} m")
        print(f"Posición final de la cámara: x={tray[-1, 0]:.2f} y={tray[-1, 1]:.2f} z={tray[-1, 2]:.2f}")

    if 1 not in c:
        print("\nAVISO: no hay puntos del objetivo. Revisa las imágenes en salidas/vistas/.")


if __name__ == "__main__":
    main()
