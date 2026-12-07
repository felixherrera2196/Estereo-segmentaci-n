"""Mapa en rejilla de la cobertura de maleza.

Idea: dividimos el suelo en celdas cuadradas (por ejemplo de 25 cm).
Para cada celda contamos:
  - observados: cuántos puntos de suelo visible cayeron ahí
                (suelo + maleza + hojarasca; el tronco no cuenta),
  - maleza:     cuántos de esos puntos eran maleza.

Cobertura de la celda = maleza / observados  (entre 0 y 1).

Como cada zona se ve en muchos cuadros, la celda acumula observaciones de
todos ellos; así un error de un solo cuadro pesa poco.
"""
from collections import defaultdict

import numpy as np

from . import MALEZA, TRONCO_RAMA


class MapaCobertura:
    def __init__(self, tam_celda=0.25):
        self.tam_celda = float(tam_celda)
        self.observados = defaultdict(int)
        self.maleza = defaultdict(int)

    def _sumar(self, destino, celdas):
        if len(celdas) == 0:
            return
        claves, cuentas = np.unique(celdas, axis=0, return_counts=True)
        for (i, j), n in zip(claves.tolist(), cuentas.tolist()):
            destino[(i, j)] += n

    def agregar(self, puntos, clases):
        """Agrega los puntos de un cuadro (en coordenadas del mundo)."""
        util = clases != TRONCO_RAMA
        puntos, clases = puntos[util], clases[util]
        celdas = np.floor(puntos[:, :2] / self.tam_celda).astype(np.int64)
        self._sumar(self.observados, celdas)
        self._sumar(self.maleza, celdas[clases == MALEZA])

    def como_arreglos(self, min_obs=20):
        """Devuelve (cobertura, observados, extent).

        cobertura: matriz [fila=y, columna=x] con valores 0..1 o NaN si la celda
                   tiene menos de `min_obs` observaciones.
        extent:    (x_min, x_max, y_min, y_max) en metros, para matplotlib.
        """
        if not self.observados:
            raise ValueError("El mapa está vacío: no se agregaron puntos.")
        claves = np.array(list(self.observados.keys()))
        i0, j0 = claves.min(axis=0)
        i1, j1 = claves.max(axis=0)
        nx, ny = i1 - i0 + 1, j1 - j0 + 1

        obs = np.zeros((ny, nx), np.int64)
        mal = np.zeros((ny, nx), np.int64)
        for (i, j), n in self.observados.items():
            obs[j - j0, i - i0] = n
        for (i, j), n in self.maleza.items():
            mal[j - j0, i - i0] = n

        with np.errstate(invalid="ignore", divide="ignore"):
            cobertura = mal / obs
        cobertura = cobertura.astype(np.float32)
        cobertura[obs < min_obs] = np.nan

        t = self.tam_celda
        extent = (i0 * t, (i1 + 1) * t, j0 * t, (j1 + 1) * t)
        return cobertura, obs, extent

    def guardar_csv(self, ruta, min_obs=20):
        """Una fila por celda: centro x, centro y, observaciones, % de maleza."""
        t = self.tam_celda
        with open(ruta, "w", encoding="utf-8") as f:
            f.write("x_centro_m,y_centro_m,observaciones,cobertura_maleza_pct\n")
            for (i, j), n in sorted(self.observados.items()):
                if n < min_obs:
                    continue
                pct = 100.0 * self.maleza.get((i, j), 0) / n
                f.write(f"{(i + 0.5) * t:.3f},{(j + 0.5) * t:.3f},{n},{pct:.2f}\n")
