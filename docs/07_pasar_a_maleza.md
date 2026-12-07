# Parte 7. Pasar de sillas a maleza

Todo el sistema ya funciona. Lo único que cambia es el **modelo**: en lugar del
modelo COCO, entrenas uno propio que reconozca maleza, hojarasca y tronco/rama.

## 7.1 Archivos de esta parte

| Archivo | Para qué sirve |
|---|---|
| `scripts/extraer_imagenes.py` | Saca imágenes de los SVO de campo para etiquetarlas |
| `configs/data_ejemplo.yaml` | Ejemplo del archivo que describe el dataset |
| `scripts/entrenar.py` | Entrena YOLO11-seg |
| `scripts/segmentar_imagenes.py` | Prueba el modelo sobre una carpeta de imágenes |

### Archivo `scripts/extraer_imagenes.py`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls scripts/extraer_imagenes.py`.
- **Opción B (desde cero):** crea el archivo (`code scripts/extraer_imagenes.py` o `nano scripts/extraer_imagenes.py`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>scripts/extraer_imagenes.py</code></summary>

```python
"""Parte 7. Extrae imágenes de un SVO para etiquetarlas en Roboflow.

Uso:
    python scripts/extraer_imagenes.py --svo datos/svo/recorrido1.svo2 \
        --salida datos/imagenes/recorrido1 --cada 15

--cada 15 -> guarda 1 de cada 15 cuadros (a 15 fps = 1 imagen por segundo),
             para no tener cientos de imágenes casi idénticas.
"""
import argparse
import os

import cv2
import pyzed.sl as sl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--svo", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--cada", type=int, default=15)
    args = ap.parse_args()

    os.makedirs(args.salida, exist_ok=True)

    init = sl.InitParameters()
    init.set_from_svo_file(args.svo)
    init.svo_real_time_mode = False
    init.depth_mode = sl.DEPTH_MODE.NONE

    zed = sl.Camera()
    err = zed.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        raise SystemExit(f"No se pudo abrir el SVO: {err}")

    print(f"Cuadros en el SVO: {zed.get_svo_number_of_frames()}")
    imagen = sl.Mat()
    base = os.path.splitext(os.path.basename(args.svo))[0]
    guardadas = 0

    while True:
        err = zed.grab()
        if err == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
            break
        if err != sl.ERROR_CODE.SUCCESS:
            continue
        idx = zed.get_svo_position()
        if idx % args.cada != 0:
            continue
        zed.retrieve_image(imagen, sl.VIEW.LEFT)
        bgr = cv2.cvtColor(imagen.get_data(), cv2.COLOR_BGRA2BGR)
        cv2.imwrite(os.path.join(args.salida, f"{base}_{idx:06d}.jpg"), bgr)
        guardadas += 1

    zed.close()
    print(f"Listo: {guardadas} imágenes en {args.salida}")


if __name__ == "__main__":
    main()
```

</details>

### Archivo `configs/data_ejemplo.yaml`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls configs/data_ejemplo.yaml`.
- **Opción B (desde cero):** crea el archivo (`code configs/data_ejemplo.yaml` o `nano configs/data_ejemplo.yaml`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>configs/data_ejemplo.yaml</code></summary>

```yaml
# Ejemplo de data.yaml (el que exporta Roboflow se parece a esto).
# Ajusta las rutas a donde descomprimiste tu dataset.
path: datos/dataset
train: train/images
val: valid/images
test: test/images

names:
  0: hojarasca
  1: maleza
  2: tronco_rama
```

</details>

### Archivo `scripts/entrenar.py`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls scripts/entrenar.py`.
- **Opción B (desde cero):** crea el archivo (`code scripts/entrenar.py` o `nano scripts/entrenar.py`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>scripts/entrenar.py</code></summary>

```python
"""Parte 7. Entrena YOLO11-seg con el dataset exportado de Roboflow.

Uso:
    python scripts/entrenar.py --data datos/dataset/data.yaml

Los resultados quedan en runs/segment/<nombre>/ ; el mejor modelo es
runs/segment/<nombre>/weights/best.pt
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="data.yaml de Roboflow")
    ap.add_argument("--modelo", default="yolo11s-seg.pt",
                    help="yolo11n-seg.pt (rápido) ... yolo11m-seg.pt (más preciso)")
    ap.add_argument("--epocas", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--nombre", default="maleza")
    args = ap.parse_args()

    modelo = YOLO(args.modelo)
    modelo.train(data=args.data, epochs=args.epocas, imgsz=args.imgsz,
                 batch=args.batch, name=args.nombre, patience=30)

    metricas = modelo.val()
    print("mAP50 de máscara:", metricas.seg.map50)
    print("mAP50-95 de máscara:", metricas.seg.map)


if __name__ == "__main__":
    main()
```

</details>

### Archivo `scripts/segmentar_imagenes.py`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls scripts/segmentar_imagenes.py`.
- **Opción B (desde cero):** crea el archivo (`code scripts/segmentar_imagenes.py` o `nano scripts/segmentar_imagenes.py`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>scripts/segmentar_imagenes.py</code></summary>

```python
"""Parte 7. Prueba el modelo sobre una carpeta de imágenes.

Uso:
    python scripts/segmentar_imagenes.py --pesos runs/segment/maleza/weights/best.pt \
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
```

</details>

## 7.2 Grabar en campo

Igual que en la Parte 3, pero en la huerta:

```bash
python scripts/grabar_svo.py --salida datos/svo/huerta_hilera1.svo2
```

- Cámara a la altura que tendrá en el robot (mídela).
- Graba varias hileras, en distintas horas (sol y sombra) y días.
- Nombra cada archivo por hilera y fecha.

## 7.3 Extraer imágenes

```bash
python scripts/extraer_imagenes.py --svo datos/svo/huerta_hilera1.svo2 \
    --salida datos/imagenes/huerta_hilera1 --cada 15
```

✅ **Verifica:**

```bash
ls datos/imagenes/huerta_hilera1 | wc -l
```

Debe ser aproximadamente *segundos grabados* (1 imagen por segundo a 15 fps).

Para una prueba de viabilidad bastan 200–300 imágenes en total.

## 7.4 Etiquetar en Roboflow

1. **New Project** → tipo **Instance Segmentation**.
2. Crea exactamente estas clases: `maleza`, `hojarasca`, `tronco_rama`. **No** crees `suelo`: lo que no etiquetes se toma como suelo.
3. Sube cada recorrido como un **batch** separado.
4. Etiqueta con **polígonos** usando **Smart Polygon** (un clic y corriges el contorno).
5. Divide en Train / Valid / Test **por recorrido**, no al azar: las imágenes de un mismo recorrido se parecen mucho y mezclarlas infla los resultados.
6. **Export** → formato **YOLOv11** → descomprime en `datos/dataset/`.

✅ **Verifica** la estructura:

```bash
ls datos/dataset datos/dataset/train
cat datos/dataset/data.yaml
```

Debe haber `train`, `valid`, `test` (cada una con `images` y `labels`) y en
`data.yaml` deben aparecer tus 3 clases. Compáralo con `configs/data_ejemplo.yaml`.

✅ **Verifica** que hay tantas etiquetas como imágenes:

```bash
ls datos/dataset/train/images | wc -l; ls datos/dataset/train/labels | wc -l
```

## 7.5 Entrenar

```bash
python scripts/entrenar.py --data datos/dataset/data.yaml
```

Si te quedas sin memoria de GPU, agrega `--batch 4`.

✅ **Al final imprime** el `mAP50` de máscara. El mejor modelo queda en
`runs/segment/maleza/weights/best.pt`.

✅ **Revisa** en `runs/segment/maleza/`:
- `results.png`: las pérdidas deben bajar y el mAP subir.
- `val_batch0_pred.jpg`: predicciones sobre imágenes de validación.

Evalúa en el conjunto de prueba (el número que reportas en la tesis):

```bash
yolo segment val model=runs/segment/maleza/weights/best.pt data=datos/dataset/data.yaml split=test
```

## 7.6 Probar sobre imágenes

```bash
python scripts/segmentar_imagenes.py \
    --pesos runs/segment/maleza/weights/best.pt \
    --imagenes datos/imagenes/huerta_hilera6 \
    --salida salidas/segmentacion_hilera6
```

✅ Revisa las imágenes pintadas (verde = maleza, naranja = hojarasca, magenta =
tronco/rama) y el archivo `cobertura.csv`.

## 7.7 Mapa de maleza

Las mismas Partes 4 y 5, ahora **sin** `--objetivo` y con tu modelo:

```bash
python scripts/ubicar_3d.py \
    --svo datos/svo/huerta_hilera1.svo2 \
    --pesos runs/segment/maleza/weights/best.pt \
    --altura-camara 0.60 \
    --alto-max 1.0 \
    --salida salidas/hilera1_puntos.npz

python scripts/revisar_puntos.py salidas/hilera1_puntos.npz

python scripts/crear_mapa.py --puntos salidas/hilera1_puntos.npz \
    --celda 0.25 --salida salidas/mapa_hilera1
```

Para validar en campo: marca cuadrantes de 50 × 50 cm en el suelo, mide su
posición y su % de maleza (a mano o con una foto cenital), y compáralos con las
celdas del mapa, igual que hiciste con las sillas.
