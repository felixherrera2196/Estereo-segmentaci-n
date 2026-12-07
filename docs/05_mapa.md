# Parte 5. Crear el mapa

Dividimos el piso en celdas cuadradas (por ejemplo de 20 × 20 cm) y en cada una contamos:

- **observados:** puntos del piso visibles en esa celda (piso + objetivo + hojarasca; el tronco no cuenta),
- **objetivo:** cuántos de esos puntos eran del objetivo (sillas ahora, maleza después).

```
cobertura de la celda = objetivo / observados
```

Cada zona aparece en muchos cuadros mientras caminas, así que cada celda junta
observaciones de todos ellos: si el modelo se equivoca en un cuadro, pesa poco.

## 5.1 Archivos de esta parte

| Archivo | Para qué sirve |
|---|---|
| `estereo_seg/mapa.py` | La rejilla y el cálculo de cobertura |
| `tests/test_mapa.py` | Prueba automática del mapa con datos inventados |
| `tests/ejemplo_sintetico.py` | Genera puntos falsos para probar sin cámara |
| `scripts/crear_mapa.py` | Crea el mapa (PNG, CSV y NPY) a partir del `.npz` |

### Archivo `estereo_seg/mapa.py`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls estereo_seg/mapa.py`.
- **Opción B (desde cero):** crea el archivo (`code estereo_seg/mapa.py` o `nano estereo_seg/mapa.py`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>estereo_seg/mapa.py</code></summary>

```python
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
```

</details>

### Archivo `tests/test_mapa.py`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls tests/test_mapa.py`.
- **Opción B (desde cero):** crea el archivo (`code tests/test_mapa.py` o `nano tests/test_mapa.py`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>tests/test_mapa.py</code></summary>

```python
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
```

</details>

### Archivo `tests/ejemplo_sintetico.py`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls tests/ejemplo_sintetico.py`.
- **Opción B (desde cero):** crea el archivo (`code tests/ejemplo_sintetico.py` o `nano tests/ejemplo_sintetico.py`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>tests/ejemplo_sintetico.py</code></summary>

```python
"""Genera puntos 3D falsos para probar la parte 5 (mapa) sin cámara ni modelo.

Uso:
    python tests/ejemplo_sintetico.py
    python scripts/crear_mapa.py --puntos salidas/sintetico_puntos.npz --salida salidas/mapa_sintetico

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
```

</details>

### Archivo `scripts/crear_mapa.py`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls scripts/crear_mapa.py`.
- **Opción B (desde cero):** crea el archivo (`code scripts/crear_mapa.py` o `nano scripts/crear_mapa.py`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>scripts/crear_mapa.py</code></summary>

```python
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
```

</details>

## 5.2 Verificar el código del mapa (sin cámara)

```bash
python tests/test_mapa.py
```

✅ **Debe imprimir:** `Todas las pruebas pasaron.`

```bash
python tests/ejemplo_sintetico.py
python scripts/crear_mapa.py --puntos salidas/sintetico_puntos.npz --salida salidas/mapa_sintetico
```

✅ **Abre** `salidas/mapa_sintetico.png`. Debe verse así:

![Mapa sintético](img/mapa_sintetico.png)

## 5.3 Mapa del laboratorio

```bash
python scripts/crear_mapa.py \
    --puntos salidas/lab1_puntos.npz \
    --celda 0.2 \
    --salida salidas/mapa_lab1
```

Genera `mapa_lab1.png` (mapa de calor con tu trayectoria en rojo), `mapa_lab1.csv`
(una fila por celda) y `mapa_lab1.npy`. Los archivos dicen "maleza" porque es la
clase de interés del proyecto; aquí significa "silla".

✅ **Abre** `salidas/mapa_lab1.png`: debe haber manchas donde están las sillas.

## 5.4 Validar contra lo que mediste con cinta

Lista las celdas con más cobertura:

```bash
python -c "import csv; f = sorted(csv.DictReader(open('salidas/mapa_lab1.csv')), key=lambda r: -float(r['cobertura_maleza_pct'])); [print(r['x_centro_m'], r['y_centro_m'], r['cobertura_maleza_pct'] + '%') for r in f[:15]]"
```

Compara esas posiciones con la tabla que llenaste en la Parte 3:

| Silla | x medida | y medida | x mapa | y mapa | Error (cm) |
|---|---|---|---|---|---|
| 1 | | | | | |
| 2 | | | | | |

Esa diferencia es el **error de ubicación** de tu sistema. Es la misma
validación que harás en campo con cuadrantes de maleza medidos a mano.

## 5.5 Experimentos (sin volver a grabar ni segmentar)

Como los puntos ya están guardados, puedes rehacer el mapa cambiando parámetros:

```bash
python scripts/crear_mapa.py --puntos salidas/lab1_puntos.npz --celda 0.1 --salida salidas/mapa_lab1_10cm
python scripts/crear_mapa.py --puntos salidas/lab1_puntos.npz --celda 0.5 --salida salidas/mapa_lab1_50cm
```

Y repetir la Parte 4 con otro `--dist-max` (2, 4, 6) para ver cómo afecta la
distancia al error. Estos son los análisis de sensibilidad de tu tesis.

Siguiente: [Parte 6. ROS 2](06_ros2.md)
