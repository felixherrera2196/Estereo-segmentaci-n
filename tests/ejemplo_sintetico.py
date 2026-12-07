"""Genera puntos 3D falsos para probar la parte 7 (mapa) sin cámara ni modelo.

Uso:
    python tests/ejemplo_sintetico.py
    python scripts/06_crear_mapa.py --puntos salidas/sintetico_puntos.npz --salida salidas/mapa_sintetico

Simula una cámara que avanza 4 m en línea recta viendo una franja de suelo
con una mancha de maleza densa al inicio y poca maleza al final.
"""
import os

import numpy as np

rng = np.random.default_rng(1)
puntos, clases, cuadros, trayectoria = [], [], [], []

for f in range(40):
    x_cam = f * 0.1
    n = 3000
    x = rng.uniform(x_cam, x_cam + 2.0, n)  # la cámara ve 2 m hacia adelante
    y = rng.uniform(-1.0, 1.0, n)
    z = np.full(n, -0.6)                     # suelo a 60 cm bajo la cámara
    prob = 0.5 + 0.4 * np.sin(x) * np.cos(2 * y)
    c = (rng.random(n) < prob).astype(np.uint8)  # 1 = maleza, 0 = suelo

    puntos.append(np.stack([x, y, z], axis=1))
    clases.append(c)
    cuadros.append(np.full(n, f, np.int32))
    trayectoria.append([x_cam, 0.0, 0.0])

os.makedirs("salidas", exist_ok=True)
np.savez_compressed(
    "salidas/sintetico_puntos.npz",
    puntos=np.concatenate(puntos).astype(np.float32),
    clases=np.concatenate(clases),
    cuadro=np.concatenate(cuadros),
    trayectoria=np.array(trayectoria, np.float32),
)
print("Listo: salidas/sintetico_puntos.npz")
