"""Prueba del mapa con datos sintéticos (no necesita cámara ni modelo).

Uso:
    python tests/test_mapa.py

Crea un "campo" de 4 x 2 m donde la mitad izquierda tiene 80% de maleza y la
derecha 10%, y revisa que el mapa lo recupere.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from estereo_seg import MALEZA, SUELO, TRONCO_RAMA  # noqa: E402
from estereo_seg.mapa import MapaCobertura  # noqa: E402


def campo_sintetico(n, rng):
    x = rng.uniform(0, 4, n)
    y = rng.uniform(0, 2, n)
    z = np.full(n, -0.6)
    prob = np.where(x < 2, 0.8, 0.1)
    clases = np.where(rng.random(n) < prob, MALEZA, SUELO).astype(np.uint8)
    return np.stack([x, y, z], axis=1).astype(np.float32), clases


def test_recupera_cobertura():
    rng = np.random.default_rng(0)
    mapa = MapaCobertura(tam_celda=0.5)
    for _ in range(30):  # 30 "cuadros"
        p, c = campo_sintetico(5000, rng)
        mapa.agregar(p, c)

    cobertura, obs, extent = mapa.como_arreglos(min_obs=10)
    assert extent == (0.0, 4.0, 0.0, 2.0), extent
    izquierda = np.nanmean(cobertura[:, :4])
    derecha = np.nanmean(cobertura[:, 4:])
    assert abs(izquierda - 0.8) < 0.03, izquierda
    assert abs(derecha - 0.1) < 0.03, derecha


def test_tronco_no_cuenta():
    mapa = MapaCobertura(tam_celda=1.0)
    p = np.array([[0.5, 0.5, 0.0]] * 10, np.float32)
    c = np.array([MALEZA] * 5 + [TRONCO_RAMA] * 5, np.uint8)
    mapa.agregar(p, c)
    cobertura, obs, _ = mapa.como_arreglos(min_obs=1)
    assert obs[0, 0] == 5
    assert cobertura[0, 0] == 1.0


if __name__ == "__main__":
    test_recupera_cobertura()
    test_tronco_no_cuenta()
    print("Todas las pruebas pasaron.")
