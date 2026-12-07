"""Parte 5. Crea el mapa de cobertura de maleza a partir de los puntos 3D.

Uso:
    python scripts/crear_mapa.py --puntos salidas/recorrido1_puntos.npz \
        --celda 0.25 --salida salidas/mapa_recorrido1

Genera:
  <salida>.png   mapa de calor (% de maleza por celda) con la trayectoria
  <salida>.csv   una fila por celda: centro x, centro y, observaciones, % maleza
  <salida>.npy   matriz de cobertura (0..1, NaN = sin datos)
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from estereo_seg.mapa import MapaCobertura  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--puntos", required=True, help=".npz generado en la parte 4 (ubicar_3d.py)")
    ap.add_argument("--celda", type=float, default=0.25, help="Tamaño de celda (m)")
    ap.add_argument("--min-obs", type=int, default=20,
                    help="Observaciones mínimas para confiar en una celda")
    ap.add_argument("--salida", required=True, help="Ruta base, sin extensión")
    args = ap.parse_args()

    datos = np.load(args.puntos)
    mapa = MapaCobertura(tam_celda=args.celda)

    # Agregamos cuadro por cuadro (igual que se haría en vivo en el robot)
    cuadros = datos["cuadro"]
    for idx in np.unique(cuadros):
        m = cuadros == idx
        mapa.agregar(datos["puntos"][m], datos["clases"][m])

    cobertura, obs, extent = mapa.como_arreglos(min_obs=args.min_obs)

    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)
    np.save(args.salida + ".npy", cobertura)
    mapa.guardar_csv(args.salida + ".csv", min_obs=args.min_obs)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cobertura * 100, origin="lower", extent=extent,
                   cmap="YlGn", vmin=0, vmax=100, interpolation="nearest")
    tray = datos["trayectoria"]
    if len(tray):
        ax.plot(tray[:, 0], tray[:, 1], "r-", lw=1, label="Trayectoria de la cámara")
        ax.legend(loc="upper right")
    fig.colorbar(im, ax=ax, label="Cobertura de maleza (%)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"Mapa de maleza (celda {args.celda * 100:.0f} cm)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(args.salida + ".png", dpi=150, metadata={"Software": None})

    validas = np.isfinite(cobertura)
    print(f"Celdas con datos: {validas.sum()} de {cobertura.size}")
    if validas.any():
        print(f"Cobertura promedio de maleza: {100 * np.nanmean(cobertura):.1f}%")
    print(f"Mapa guardado en {args.salida}.png / .csv / .npy")


if __name__ == "__main__":
    main()
