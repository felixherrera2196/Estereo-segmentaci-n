"""De píxeles etiquetados a puntos 3D en el mundo.

La ZED da, para cada píxel, su posición XYZ. Aquí:
  1. tomamos 1 de cada `paso` píxeles (para no procesar ~1 millón por cuadro),
  2. quitamos píxeles sin profundidad válida o demasiado lejos/cerca,
  3. nos quedamos solo con lo que está a la altura del suelo
     (quita copa del árbol, cielo, etc.).
"""
import numpy as np


def puntos_etiquetados(xyz, profundidad, etiquetas, paso=8,
                       dist_min=0.3, dist_max=3.0):
    """Devuelve (puntos Nx3 float32, clases N uint8)."""
    p = xyz[::paso, ::paso].reshape(-1, 3)
    d = profundidad[::paso, ::paso].reshape(-1)
    e = etiquetas[::paso, ::paso].reshape(-1)

    valido = (np.isfinite(p).all(axis=1) & np.isfinite(d)
              & (d >= dist_min) & (d <= dist_max))
    return p[valido].astype(np.float32), e[valido].astype(np.uint8)


def filtrar_por_altura(puntos, clases, z_suelo, alto_max=1.0, margen=0.15):
    """Conserva puntos entre (z_suelo - margen) y (z_suelo + alto_max).

    z_suelo: altura del suelo en el sistema del mundo. Si la cámara arrancó a
    h metros del suelo, el suelo está aproximadamente en z = -h.
    """
    z = puntos[:, 2]
    m = (z >= z_suelo - margen) & (z <= z_suelo + alto_max)
    return puntos[m], clases[m]
