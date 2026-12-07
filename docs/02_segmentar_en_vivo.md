# Parte 2. Segmentar objetos en vivo y medir su distancia

Practicamos con objetos del laboratorio (personas, sillas, mochilas, plantas en
maceta) usando **YOLO11-seg preentrenado en COCO**. No hay que etiquetar ni
entrenar nada: el modelo ya reconoce 80 tipos de objetos y se descarga solo la
primera vez.

Más adelante, para maleza, solo cambiarás el modelo; el resto del código es el mismo.

## 2.1 Archivos de esta parte

| Archivo | Para qué sirve |
|---|---|
| `estereo_seg/segmentacion.py` | Convierte la salida de YOLO en un "mapa de etiquetas" por píxel |
| `scripts/segmentar_en_vivo.py` | Muestra la cámara con los objetos pintados, su distancia y su posición |

### Archivo `estereo_seg/segmentacion.py`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls estereo_seg/segmentacion.py`.
- **Opción B (desde cero):** crea el archivo (`code estereo_seg/segmentacion.py` o `nano estereo_seg/segmentacion.py`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>estereo_seg/segmentacion.py</code></summary>

```python
"""Segmentación con YOLO-seg (Ultralytics).

Convierte la salida de YOLO (una máscara por planta/objeto) en un
"mapa de etiquetas": una imagen del mismo tamaño que la original donde cada
píxel vale 0 (suelo), 1 (maleza), 2 (hojarasca) o 3 (tronco_rama).
"""
import cv2
import numpy as np
from ultralytics import YOLO

from . import HOJARASCA, MALEZA, NOMBRES_CLASE, SUELO, TRONCO_RAMA, COLORES_BGR

# Nombre de clase en Roboflow -> código interno
_NOMBRE_A_CODIGO = {
    "maleza": MALEZA,
    "hojarasca": HOJARASCA,
    "tronco_rama": TRONCO_RAMA,
    "tronco": TRONCO_RAMA,
    "rama": TRONCO_RAMA,
    "rama_naranjo": TRONCO_RAMA,
}

# Si dos máscaras se enciman, gana la de mayor prioridad
# (lo que está más cerca de la cámara suele ser la rama o la maleza).
_PRIORIDAD = {HOJARASCA: 0, MALEZA: 1, TRONCO_RAMA: 2}


def _normalizar(nombre):
    return nombre.strip().lower().replace(" ", "_").replace("/", "_").replace("-", "_")


def leer_objetivo(texto):
    """Convierte "chair,potted plant" en ["chair", "potted_plant"] (o None si está vacío)."""
    if not texto:
        return None
    return [_normalizar(t) for t in texto.split(",") if t.strip()]


class Segmentador:
    """Segmenta una imagen y devuelve el mapa de etiquetas.

    objetivo: lista de nombres de clase del modelo que se tratarán como la
              clase de interés (código 1). Sirve para practicar con el modelo
              preentrenado de COCO, por ejemplo objetivo=["chair"].
              Si es None, se usan las clases de maleza del proyecto.
    """

    def __init__(self, pesos, conf=0.25, imgsz=1024, device=None, objetivo=None):
        self.modelo = YOLO(pesos)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device

        if objetivo:
            tabla = {_normalizar(n): MALEZA for n in objetivo}
        else:
            tabla = _NOMBRE_A_CODIGO

        self.indice_a_codigo = {}
        for idx, nombre in self.modelo.names.items():
            codigo = tabla.get(_normalizar(nombre))
            if codigo is not None:
                self.indice_a_codigo[int(idx)] = codigo
        if MALEZA not in self.indice_a_codigo.values():
            buscadas = objetivo or ["maleza"]
            raise ValueError(
                f"El modelo no tiene ninguna de estas clases: {buscadas}. "
                f"Clases del modelo: {list(self.modelo.names.values())}")

    def segmentar(self, bgr):
        """Devuelve el mapa de etiquetas (alto, ancho) uint8."""
        alto, ancho = bgr.shape[:2]
        etiquetas = np.full((alto, ancho), SUELO, np.uint8)

        r = self.modelo.predict(bgr, imgsz=self.imgsz, conf=self.conf,
                                retina_masks=True, verbose=False,
                                device=self.device)[0]
        if r.masks is None:
            return etiquetas

        mascaras = r.masks.data.cpu().numpy() > 0.5
        clases = r.boxes.cls.cpu().numpy().astype(int)

        codigos = [self.indice_a_codigo.get(c) for c in clases]
        orden = sorted(
            (i for i, c in enumerate(codigos) if c is not None),
            key=lambda i: _PRIORIDAD[codigos[i]])

        for i in orden:
            m = mascaras[i]
            if m.shape != (alto, ancho):
                m = cv2.resize(m.astype(np.uint8), (ancho, alto),
                               interpolation=cv2.INTER_NEAREST).astype(bool)
            etiquetas[m] = codigos[i]
        return etiquetas


def cobertura_en_imagen(etiquetas):
    """Porcentaje de píxeles de cada clase (ignora tronco/rama en el total)."""
    suelo_visible = etiquetas != TRONCO_RAMA
    total = max(int(suelo_visible.sum()), 1)
    return {
        NOMBRES_CLASE[c]: 100.0 * float((etiquetas == c).sum()) / total
        for c in (SUELO, MALEZA, HOJARASCA)
    }


def dibujar(bgr, etiquetas, alfa=0.45):
    """Pinta las clases sobre la imagen para revisarlas a ojo."""
    salida = bgr.copy()
    capa = bgr.copy()
    for codigo, color in COLORES_BGR.items():
        capa[etiquetas == codigo] = color
    cv2.addWeighted(capa, alfa, salida, 1 - alfa, 0, salida)
    return salida
```

</details>

**Lo importante de `segmentacion.py`:**

- YOLO-seg entrega una máscara por objeto. `segmentar()` las junta en una sola
  imagen donde cada píxel vale 0 (suelo/fondo), 1 (objetivo), 2 (hojarasca) o 3 (tronco/rama).
- `objetivo=["chair"]` le dice qué clase del modelo es la de interés. Sin
  `objetivo`, busca las clases de maleza de tu propio modelo.
- `retina_masks=True` hace que las máscaras tengan el mismo tamaño que la imagen
  de la ZED, así cada píxel de la máscara corresponde a un píxel de profundidad.

### Archivo `scripts/segmentar_en_vivo.py`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls scripts/segmentar_en_vivo.py`.
- **Opción B (desde cero):** crea el archivo (`code scripts/segmentar_en_vivo.py` o `nano scripts/segmentar_en_vivo.py`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>scripts/segmentar_en_vivo.py</code></summary>

```python
"""Modo laboratorio. Segmentación + distancia 3D en vivo, sin entrenar nada.

Usa el modelo YOLO11-seg preentrenado en COCO, que ya reconoce 80 tipos de
objetos (personas, sillas, laptops, botellas, plantas en maceta, ...).
Para cada objeto muestra su clase, su distancia a la cámara y su posición
X, Y, Z en metros.

Uso (con la ZED 2i conectada):
    python scripts/segmentar_en_vivo.py

Con un SVO grabado:
    python scripts/segmentar_en_vivo.py --svo datos/svo/lab1.svo2

Con seguimiento de posición (muestra dónde está la cámara):
    python scripts/segmentar_en_vivo.py --tracking

Teclas:  q = salir,  g = guardar captura en salidas/capturas/
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from estereo_seg.zed_io import LectorZED, abrir_zed  # noqa: E402

NOMBRES_ES = {
    "person": "persona", "chair": "silla", "laptop": "laptop", "bottle": "botella",
    "cup": "taza", "potted plant": "planta", "backpack": "mochila",
    "keyboard": "teclado", "tv": "monitor", "mouse": "mouse",
    "cell phone": "celular", "book": "libro", "dining table": "mesa",
    "couch": "sillon", "handbag": "bolsa", "scissors": "tijeras",
}


def color_de(clase):
    rng = np.random.default_rng(clase * 7 + 3)
    return tuple(int(v) for v in rng.integers(60, 255, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesos", default="yolo11n-seg.pt",
                    help="Modelo COCO; se descarga solo la primera vez")
    ap.add_argument("--svo", default="", help="Opcional: usar un SVO en vez de la cámara")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--tracking", action="store_true",
                    help="Activar seguimiento de posición y mostrar la posición de la cámara")
    args = ap.parse_args()

    modelo = YOLO(args.pesos)
    zed = abrir_zed(svo=args.svo or None, tracking=args.tracking)
    lector = LectorZED(zed, mundo=False)  # coordenadas respecto a la cámara
    os.makedirs("salidas/capturas", exist_ok=True)
    print("Presiona q para salir, g para guardar captura.")

    t_prev = time.time()
    while True:
        dato = lector.siguiente()
        if dato is None:
            break
        if not dato["ok"]:
            continue
        bgr, xyz, prof = dato["bgr"], dato["xyz"], dato["profundidad"]

        r = modelo.predict(bgr, conf=args.conf, retina_masks=True, verbose=False)[0]
        vista = bgr.copy()

        if r.masks is not None:
            mascaras = r.masks.data.cpu().numpy() > 0.5
            clases = r.boxes.cls.cpu().numpy().astype(int)
            cajas = r.boxes.xyxy.cpu().numpy().astype(int)

            capa = vista.copy()
            for m, c in zip(mascaras, clases):
                capa[m] = color_de(c)
            cv2.addWeighted(capa, 0.45, vista, 0.55, 0, vista)

            for m, c, (x1, y1, x2, y2) in zip(mascaras, clases, cajas):
                d = prof[m]
                p = xyz[m]
                validos = np.isfinite(d)
                nombre = NOMBRES_ES.get(modelo.names[c], modelo.names[c])
                if validos.sum() < 20:
                    texto = f"{nombre}: sin profundidad"
                else:
                    dist = float(np.median(d[validos]))
                    px, py, pz = np.median(p[np.isfinite(p).all(axis=1)], axis=0)
                    texto = f"{nombre} {dist:.2f} m  (x={px:.2f} y={py:.2f} z={pz:.2f})"
                cv2.rectangle(vista, (x1, y1), (x2, y2), color_de(c), 2)
                cv2.putText(vista, texto, (x1, max(y1 - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
                cv2.putText(vista, texto, (x1, max(y1 - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        t = time.time()
        fps = 1.0 / max(t - t_prev, 1e-6)
        t_prev = t
        cv2.putText(vista, f"{fps:.1f} fps", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if args.tracking:
            cx, cy, cz = dato["posicion_camara"]
            estado = "OK" if dato["tracking_ok"] else "buscando..."
            cv2.putText(vista, f"camara x={cx:.2f} y={cy:.2f} z={cz:.2f} m  [{estado}]",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("ZED 2i + YOLO11-seg", vista)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q"):
            break
        if tecla == ord("g"):
            ruta = f"salidas/capturas/captura_{int(t)}.jpg"
            cv2.imwrite(ruta, vista)
            print("Guardada", ruta)

    zed.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
```

</details>

## 2.2 Verificar que el modelo se descarga

```bash
python -c "from ultralytics import YOLO; m = YOLO('yolo11n-seg.pt'); print(len(m.names), 'clases; la 56 es', m.names[56])"
```

✅ **Debe imprimir:** `80 clases; la 56 es chair` (la primera vez descarga el archivo `yolo11n-seg.pt`).

Para ver todas las clases que reconoce:

```bash
python -c "from ultralytics import YOLO; print(YOLO('yolo11n-seg.pt').names)"
```

## 2.3 Correr en vivo

```bash
python scripts/segmentar_en_vivo.py
```

✅ **Debe abrirse** una ventana con cada objeto pintado de un color y un texto como:

```
silla 2.13 m  (x=2.08 y=0.35 z=-0.42)
```

- **2.13 m**: distancia del objeto a la cámara.
- **x**: hacia adelante; **y**: hacia la izquierda; **z**: hacia arriba (negativo = más abajo que la cámara).

Teclas: `q` salir, `g` guardar captura en `salidas/capturas/`.

✅ **Revisa:**
1. Ponte frente a la cámara: debe pintarte y decir `persona`.
2. Aléjate un paso: la distancia debe aumentar.
3. Muévete a tu izquierda: `y` debe aumentar.
4. Arriba a la izquierda deben verse los fps. Con `yolo11n-seg` en una RTX 4060 deberían ser fluidos.

## 2.4 Mini experimento: ¿qué tan precisa es la distancia?

Coloca una silla a distancias medidas con cinta y anota lo que dice la ZED:

| Distancia real (m) | Distancia ZED (m) | Error (cm) |
|---|---|---|
| 1.0 | | |
| 2.0 | | |
| 3.0 | | |
| 4.0 | | |
| 5.0 | | |

Verás que el error crece con la distancia: por eso, al hacer el mapa, solo
usaremos lo que esté a menos de 3–4 m. Esta tabla es un resultado que puedes
reportar en tu tesis para tu propia cámara.

## 2.5 Verificar el seguimiento de posición

```bash
python scripts/segmentar_en_vivo.py --tracking
```

1. Deja la cámara **quieta** 2 segundos: debe decir `[OK]` y `x=0.00 y=0.00 z=0.00`.
2. Camina **1 m hacia adelante** (mídelo en el piso): `x` debe llegar a ~1.00.
3. Da un paso a la izquierda: `y` debe subir.
4. Sube y baja la cámara: cambia `z`.

✅ Si los números siguen tu movimiento, el seguimiento funciona. Es lo que
permite ubicar los objetos en un mapa fijo aunque la cámara se mueva.

## 2.6 Si algo falla

| Problema | Solución |
|---|---|
| No se abre la ventana / error de `cv2.imshow` | `pip uninstall -y opencv-python-headless && pip install --force-reinstall opencv-python` |
| Muy pocos fps | Asegúrate de que `torch.cuda.is_available()` sea `True` (Parte 0) |
| No detecta un objeto | Baja la confianza: `--conf 0.25`, o usa `--pesos yolo11s-seg.pt` |
| El tracking dice `buscando...` | No muevas la cámara al inicio y apunta a algo con textura |

Siguiente: [Parte 3. Grabar recorridos](03_grabar_svo.md)
