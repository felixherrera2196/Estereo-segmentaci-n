# Parte 4. Ubicar los objetos segmentados en 3D

Aquí se junta todo: por cada cuadro del SVO segmentamos, tomamos la posición 3D
de cada píxel y la guardamos **en coordenadas del mundo**. Así, aunque la cámara
se mueva, una silla (o una maleza) queda siempre en el mismo lugar.

## 4.1 La idea en 3 pasos

1. **Píxel → punto 3D.** La ZED da la posición X, Y, Z de cada píxel (`MEASURE.XYZ`).
2. **Cámara → mundo.** Con el seguimiento activo y `measure3D_reference_frame = WORLD`,
   el SDK entrega esos puntos ya en coordenadas del mundo. El origen es el punto
   donde arrancó la cámara; Z apunta hacia arriba (alineado con la gravedad).
3. **Solo lo que está a nivel del piso.** Si la cámara arrancó a 1.0 m de
   altura, el piso está en **z ≈ −1.0**. Nos quedamos con los puntos entre el piso
   y una altura máxima (`--alto-max`), y a menos de cierta distancia (`--dist-max`).

## 4.2 Archivos de esta parte

| Archivo | Para qué sirve |
|---|---|
| `estereo_seg/proyeccion.py` | Toma los píxeles etiquetados y devuelve puntos 3D filtrados |
| `scripts/ubicar_3d.py` | Procesa un SVO completo y guarda los puntos en un `.npz` |
| `scripts/revisar_puntos.py` | Resume el `.npz` para verificar que salió bien |

### Archivo `estereo_seg/proyeccion.py`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls estereo_seg/proyeccion.py`.
- **Opción B (desde cero):** crea el archivo (`code estereo_seg/proyeccion.py` o `nano estereo_seg/proyeccion.py`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>estereo_seg/proyeccion.py</code></summary>

```python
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
```

</details>

### Archivo `scripts/ubicar_3d.py`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls scripts/ubicar_3d.py`.
- **Opción B (desde cero):** crea el archivo (`code scripts/ubicar_3d.py` o `nano scripts/ubicar_3d.py`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>scripts/ubicar_3d.py</code></summary>

```python
"""Parte 4. Segmenta un SVO completo y ubica cada píxel en el mundo (3D).

Uso:
    python scripts/ubicar_3d.py --svo datos/svo/recorrido1.svo2 \
        --pesos runs/segment/maleza/weights/best.pt \
        --altura-camara 0.60 --salida salidas/recorrido1_puntos.npz

Guarda un .npz con:
  puntos   (N, 3)  coordenadas x, y, z en metros (sistema del mundo)
  clases   (N,)    0 suelo, 1 maleza, 2 hojarasca, 3 tronco_rama
  cuadro   (N,)    número de cuadro de cada punto
  trayectoria (M, 3) posición de la cámara en cada cuadro procesado

Separar este paso del mapa (parte 5) permite probar distintos tamaños de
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
```

</details>

### Archivo `scripts/revisar_puntos.py`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls scripts/revisar_puntos.py`.
- **Opción B (desde cero):** crea el archivo (`code scripts/revisar_puntos.py` o `nano scripts/revisar_puntos.py`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>scripts/revisar_puntos.py</code></summary>

```python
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
```

</details>

## 4.3 Correr con la grabación del laboratorio

Usa la altura de cámara que mediste en la Parte 3:

```bash
python scripts/ubicar_3d.py \
    --svo datos/svo/lab1.svo2 \
    --pesos yolo11n-seg.pt \
    --objetivo chair \
    --altura-camara 1.0 \
    --alto-max 1.2 \
    --dist-max 4 \
    --salida salidas/lab1_puntos.npz
```

| Opción | Qué hace |
|---|---|
| `--objetivo chair` | La clase de interés. Nombres en inglés de COCO: `chair`, `backpack`, `potted plant`... Varias: `"chair,backpack"` |
| `--altura-camara` | Altura de la cámara sobre el piso al iniciar (m) |
| `--alto-max 1.2` | Una silla mide ~1 m, dejamos pasar puntos hasta 1.2 m sobre el piso |
| `--dist-max 4` | Ignora lo que esté a más de 4 m (ahí la profundidad ya es poco precisa) |
| `--cada 3` | Segmenta 1 de cada 3 cuadros (el seguimiento sí usa todos) |
| `--paso 8` | Toma 1 de cada 8 píxeles en cada dirección, para ir rápido |

✅ **Debe imprimir** el avance y al final:

```
Listo: 85 cuadros, 0 descartados sin tracking.
Puntos guardados en salidas/lab1_puntos.npz
```

## 4.4 Verificar

```bash
python scripts/revisar_puntos.py salidas/lab1_puntos.npz
```

✅ **Revisa que:**

| Dato | Qué esperar |
|---|---|
| Objetivo | Un porcentaje mayor que 0 (son los puntos de las sillas) |
| Rango de z | Desde cerca de `-altura_camara` hasta `-altura_camara + alto_max` |
| Distancia recorrida | Parecida a lo que caminaste |
| Posición final | Parecida a dónde terminaste respecto al punto de inicio |

✅ **Mira las imágenes** en `salidas/vistas/`: las sillas deben estar pintadas de verde.

## 4.5 Si algo falla

| Problema | Solución |
|---|---|
| Muchos "descartados sin tracking" | Arranca quieto, camina despacio, evita paredes lisas |
| `AVISO: no hay puntos del objetivo` | Revisa `salidas/vistas/`; prueba `--objetivo` con otro nombre o baja la confianza |
| El rango de z no empieza cerca del piso | Revisa `--altura-camara` |
| Tarda mucho | Sube `--cada` (5) o `--paso` (12) |

Siguiente: [Parte 5. Crear el mapa](05_mapa.md)
