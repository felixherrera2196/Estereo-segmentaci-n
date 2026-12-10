# Estéreo-segmentación con la ZED 2i — prueba rápida

> 📄 **Plan de la tesis:** [PLAN_DE_TESIS.md](PLAN_DE_TESIS.md)
>
> 📚 **Guía de lectura (naranjos y maleza):** [GUIA_DE_LECTURA.md](GUIA_DE_LECTURA.md)

La prueba más sencilla posible de la idea de la tesis, usando **solo la laptop y la ZED 2i en el laboratorio**:

1. **Segmentar** objetos con YOLO26-seg (modelo ya entrenado, no hay que etiquetar nada).
2. **Ubicar** cada objeto en 3D con la profundidad de la ZED.
3. **Hacer un mapa visto desde arriba** de dónde están, mientras caminas con la cámara.

En el laboratorio usamos **sillas** en lugar de maleza. El funcionamiento es el mismo: después solo se cambia el modelo.

```
cámara ZED 2i ──► YOLO26-seg (máscaras) ──► puntos 3D de cada máscara ──► celdas del piso ──► mapa
                                                    ▲
                                  seguimiento de posición (dónde está la cámara)
```

---

## Antes de empezar

Este tutorial continúa **[Tutorial-ZED2i](https://github.com/felixherrera2196/Tutorial-ZED2i)**: usa el mismo entorno `~/zed_venv` y la misma configuración (Ubuntu 24.04, ZED SDK 5.5.1, CUDA 13). **No hay que instalar nada nuevo.**

✅ **Verifica** que tu entorno sigue bien:

```bash
source ~/zed_venv/bin/activate
python -c "import pyzed.sl as sl; print('ZED SDK', sl.Camera.get_sdk_version())"
python -c "import torch; print('GPU:', torch.cuda.is_available())"
python -c "import ultralytics; print('Ultralytics', ultralytics.__version__)"
```

Debe imprimir `ZED SDK 5.5.1`, `GPU: True` y una versión de Ultralytics `8.4` o más nueva.

✅ **Verifica** que el detector del capítulo 7 de Tutorial-ZED2i funciona:

```bash
cd ~/Tutorial-ZED2i/python
python 05_yolo_ubicacion_3d.py
```

Si ese funciona, este también va a funcionar. Ciérralo con `q`.

---

## Paso 0. Obtener el código

Son solo 3 archivos dentro de la carpeta `python/`. Elige **una** opción:

**Opción A — clonar el repositorio:**

```bash
cd ~
git clone https://github.com/felixherrera2196/Estereo-segmentaci-n.git
cd Estereo-segmentaci-n/python
ls
```

✅ Debe listar: `01_segmentar_en_vivo.py  02_mapa_en_vivo.py  comun.py`

**Opción B — crear los archivos desde cero:**

```bash
mkdir -p ~/Estereo-segmentacion/python
cd ~/Estereo-segmentacion/python
```

Y crea cada archivo copiando el código que aparece en cada paso (con `nano archivo.py` o `code archivo.py`). El primero es `comun.py`:

<details>
<summary><b>Opción B:</b> código completo de <code>comun.py</code> (créalo con <code>nano comun.py</code>)</summary>

```python
"""
Funciones compartidas: argumentos, abrir la ZED 2i y segmentar con YOLO.

Sigue la misma configuración que el tutorial Tutorial-ZED2i
(ZED SDK 5.5.1, entorno ~/zed_venv, YOLO26).
"""

import argparse
import sys

import numpy as np

try:
    import pyzed.sl as sl
except ImportError:
    print("[ERROR] No se pudo importar pyzed.\n"
          "  1) ¿Activaste el entorno?   source ~/zed_venv/bin/activate\n"
          "  2) ¿Instalaste pyzed en él? python /usr/local/zed/get_python_api.py")
    sys.exit(1)


RESOLUCIONES = {
    "HD2K": sl.RESOLUTION.HD2K,
    "HD1080": sl.RESOLUTION.HD1080,
    "HD720": sl.RESOLUTION.HD720,
    "VGA": sl.RESOLUTION.VGA,
}


def argumentos_base(descripcion):
    p = argparse.ArgumentParser(description=descripcion,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--svo", default=None, help="Archivo .svo/.svo2 a reproducir en vez de la cámara")
    p.add_argument("--resolucion", default="HD720", choices=list(RESOLUCIONES))
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--confianza", type=int, default=95, help="Umbral de confianza de profundidad 1-100")
    p.add_argument("--modelo", default="yolo26n-seg.pt",
                   help="Modelo de SEGMENTACIÓN de Ultralytics (termina en -seg)")
    p.add_argument("--conf", type=float, default=0.4, help="Confianza mínima de YOLO")
    p.add_argument("--imgsz", type=int, default=640, help="Tamaño de entrada de YOLO")
    p.add_argument("--clases", type=int, nargs="*", default=None,
                   help="IDs de clases COCO (0=persona, 24=mochila, 39=botella, 56=silla, 58=planta en maceta)")
    p.add_argument("--half", action="store_true", help="Inferencia FP16 en GPU (más rápido)")
    return p


def abrir_camara(args, sistema_ros=False, tracking=False):
    """Abre la cámara (o el SVO).

    sistema_ros=False -> X derecha, Y abajo, Z adelante (igual que en Tutorial-ZED2i)
    sistema_ros=True  -> X adelante, Y izquierda, Z arriba (el que usamos para el mapa)
    tracking=True     -> activa el seguimiento de posición (la ZED sabe por dónde se mueve)
    """
    init = sl.InitParameters()
    if args.svo:
        init.set_from_svo_file(args.svo)
        init.svo_real_time_mode = False
    else:
        init.camera_resolution = RESOLUCIONES[args.resolucion]
        init.camera_fps = args.fps
    init.depth_mode = sl.DEPTH_MODE.NEURAL
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = (sl.COORDINATE_SYSTEM.RIGHT_HANDED_Z_UP_X_FWD if sistema_ros
                              else sl.COORDINATE_SYSTEM.IMAGE)
    init.depth_minimum_distance = 0.3

    zed = sl.Camera()
    print("[INFO] Abriendo", f"SVO {args.svo}" if args.svo else "cámara ZED", "...")
    err = zed.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"[ERROR] No se pudo abrir: {err}")
        print("  - ¿Está en un puerto USB 3? ¿Otra aplicación la está usando? (cierra ZED Explorer)")
        sys.exit(1)

    if tracking:
        params = sl.PositionalTrackingParameters()
        params.set_gravity_as_origin = True  # Z alineado con la gravedad gracias a la IMU
        err = zed.enable_positional_tracking(params)
        if err != sl.ERROR_CODE.SUCCESS:
            print(f"[ERROR] Seguimiento de posición: {err}")
            zed.close()
            sys.exit(1)

    info = zed.get_camera_information()
    res = info.camera_configuration.resolution
    print(f"[OK] {info.camera_model}  S/N {info.serial_number}  {res.width}x{res.height}")
    return zed


def crear_runtime(args, mundo=False):
    runtime = sl.RuntimeParameters()
    runtime.confidence_threshold = args.confianza
    if mundo:
        # Los puntos XYZ salen en coordenadas fijas del mundo, no respecto a la cámara
        runtime.measure3D_reference_frame = sl.REFERENCE_FRAME.WORLD
    return runtime


def opciones_precision(usar_fp16):
    """FP16: Ultralytics >= 8.4.80 usa 'quantize=16'; versiones anteriores 'half=True'."""
    if not usar_fp16:
        return {}
    try:
        import ultralytics
        partes = tuple(int(x) for x in ultralytics.__version__.split(".")[:3])
    except Exception:
        partes = (0, 0, 0)
    return {"quantize": 16} if partes >= (8, 4, 80) else {"half": True}


def segmentar(modelo, frame, args, dispositivo):
    """Corre YOLO-seg y devuelve una lista de objetos:
    (clase_id, nombre, confianza, mascara (alto x ancho, bool), caja (x1, y1, x2, y2))
    """
    res = modelo.predict(frame, conf=args.conf, imgsz=args.imgsz, classes=args.clases,
                         retina_masks=True,  # máscaras del mismo tamaño que la imagen de la ZED
                         device=dispositivo, verbose=False, **opciones_precision(args.half))[0]
    objetos = []
    if res.masks is None:
        return objetos
    mascaras = res.masks.data.cpu().numpy() > 0.5
    for mascara, caja in zip(mascaras, res.boxes):
        clase_id = int(caja.cls[0])
        objetos.append((clase_id, modelo.names[clase_id], float(caja.conf[0]),
                        mascara, tuple(int(v) for v in caja.xyxy[0].tolist())))
    return objetos


def puntos_de_mascara(nube_xyz, mascara):
    """Puntos 3D válidos (N x 3) de los píxeles de la máscara."""
    puntos = nube_xyz[mascara]
    return puntos[np.isfinite(puntos).all(axis=1)]


def color_por_clase(clase_id):
    rng = np.random.default_rng(clase_id * 7 + 3)
    return tuple(int(c) for c in rng.integers(60, 255, size=3))


def dispositivo_yolo():
    try:
        import torch
        return 0 if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
```

</details>

Este archivo tiene lo que comparten los dos scripts: los argumentos (los mismos nombres que en Tutorial-ZED2i), abrir la cámara y correr YOLO-seg.

> **Todos los comandos siguientes se corren dentro de la carpeta `python/` y con `~/zed_venv` activo.**

---

## Paso 1. Verificar el modelo de segmentación

Los modelos que terminan en **`-seg`** no solo dibujan la caja: también marcan **qué píxeles** son el objeto (la máscara).

```bash
python -c "from ultralytics import YOLO; m = YOLO('yolo26n-seg.pt'); print(m.task, len(m.names), m.names[56])"
```

✅ **Debe imprimir:** `segment 80 chair` (la primera vez descarga el modelo, unos pocos MB).

Clases de COCO útiles en el laboratorio: `0` persona, `24` mochila, `39` botella, `56` silla, `58` planta en maceta.

---

## Paso 2. Segmentación + posición 3D en vivo

<details>
<summary><b>Opción B:</b> código completo de <code>01_segmentar_en_vivo.py</code> (créalo con <code>nano 01_segmentar_en_vivo.py</code>)</summary>

```python
"""
Paso 1: segmentación (YOLO26-seg) + posición 3D de cada objeto con la ZED 2i.

Igual que 05_yolo_ubicacion_3d.py de Tutorial-ZED2i, pero con MÁSCARAS en vez de cajas:
la posición 3D se calcula con la mediana de TODOS los píxeles del objeto, no solo del
centro de la caja, así que el fondo ya no se mezcla.

Coordenadas (metros, origen en el lente izquierdo): X derecha, Y abajo, Z adelante.

Uso:
    python 01_segmentar_en_vivo.py
    python 01_segmentar_en_vivo.py --clases 56          # solo sillas
    python 01_segmentar_en_vivo.py --svo prueba.svo2

Teclas: q / Esc = salir   |   p = pausa   |   g = guardar captura
"""

import os
import time

import cv2
import numpy as np
import pyzed.sl as sl
from ultralytics import YOLO

from comun import (abrir_camara, argumentos_base, color_por_clase, crear_runtime,
                   dispositivo_yolo, puntos_de_mascara, segmentar)


def main():
    args = argumentos_base("YOLO26-seg + ZED 2i: segmentación y posición 3D").parse_args()

    zed = abrir_camara(args)
    runtime = crear_runtime(args)
    img_zed, nube_zed = sl.Mat(), sl.Mat()

    print(f"[INFO] Cargando modelo {args.modelo} ...")
    modelo = YOLO(args.modelo)
    if modelo.task != "segment":
        print(f"[AVISO] {args.modelo} no es un modelo de segmentación; usa uno terminado en -seg.pt")
    dispositivo = dispositivo_yolo()
    print(f"[INFO] YOLO en {'GPU' if dispositivo == 0 else 'CPU (lento)'}")

    os.makedirs("salidas", exist_ok=True)
    pausado, fps, t_prev, vista = False, 0.0, time.time(), None

    try:
        while True:
            if not pausado:
                err = zed.grab(runtime)
                if err == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
                    print("[INFO] Fin del SVO")
                    break
                if err != sl.ERROR_CODE.SUCCESS:
                    continue

                zed.retrieve_image(img_zed, sl.VIEW.LEFT)
                zed.retrieve_measure(nube_zed, sl.MEASURE.XYZ)
                frame = cv2.cvtColor(img_zed.get_data(), cv2.COLOR_BGRA2BGR)
                nube = nube_zed.get_data()[:, :, :3]

                objetos = segmentar(modelo, frame, args, dispositivo)

                # Pintar las máscaras
                vista = frame.copy()
                capa = frame.copy()
                for clase_id, _, _, mascara, _ in objetos:
                    capa[mascara] = color_por_clase(clase_id)
                cv2.addWeighted(capa, 0.45, vista, 0.55, 0, vista)

                # Posición 3D de cada objeto = mediana de los puntos de su máscara
                for clase_id, nombre, conf, mascara, (x1, y1, x2, y2) in objetos:
                    puntos = puntos_de_mascara(nube, mascara)
                    if len(puntos) >= 20:
                        X, Y, Z = np.median(puntos, axis=0)
                        dist = float(np.linalg.norm([X, Y, Z]))
                        texto = f"{nombre} {dist:.2f} m  X={X:+.2f} Y={Y:+.2f} Z={Z:+.2f}"
                    else:
                        texto = f"{nombre} (sin profundidad)"
                    cv2.rectangle(vista, (x1, y1), (x2, y2), color_por_clase(clase_id), 2)
                    cv2.putText(vista, texto, (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(vista, texto, (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (255, 255, 255), 1, cv2.LINE_AA)

                ahora = time.time()
                fps = 0.9 * fps + 0.1 / max(1e-6, ahora - t_prev)
                t_prev = ahora
                cv2.putText(vista, f"{fps:.1f} FPS  |  {len(objetos)} objeto(s)", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

            if vista is not None:
                cv2.imshow("Segmentacion + 3D (q para salir)", vista)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27):
                break
            if tecla == ord("p"):
                pausado = not pausado
            if tecla == ord("g") and vista is not None:
                ruta = f"salidas/captura_{int(time.time())}.jpg"
                cv2.imwrite(ruta, vista)
                print("[OK] Guardada", ruta)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        zed.close()


if __name__ == "__main__":
    main()
```

</details>

**¿Qué cambia respecto a `05_yolo_ubicacion_3d.py`?** Allá la posición 3D sale del centro de la caja, que a veces incluye fondo. Aquí sale de **todos los píxeles de la máscara**, así que solo se usan puntos del objeto.

```bash
python 01_segmentar_en_vivo.py
```

Se abre una ventana con cada objeto pintado y un texto como:

```
chair 2.13 m  X=+0.35 Y=+0.42 Z=+2.08
```

Mismas coordenadas que en Tutorial-ZED2i: **X derecha, Y abajo, Z adelante**, en metros, desde el lente izquierdo.

✅ **Revisa:**

1. Ponte frente a la cámara: te pinta y dice `person`.
2. Da un paso hacia atrás: la distancia aumenta.
3. Muévete a tu derecha: `X` aumenta.
4. Pon una silla a 2 m medidos con cinta: la distancia debe dar ~2.0 m.

Solo sillas: `python 01_segmentar_en_vivo.py --clases 56`
Teclas: `q` salir, `p` pausa, `g` guardar captura en `salidas/`.

---

## Paso 3. Mapa en vivo

<details>
<summary><b>Opción B:</b> código completo de <code>02_mapa_en_vivo.py</code> (créalo con <code>nano 02_mapa_en_vivo.py</code>)</summary>

```python
"""
Paso 2: mapa en vivo de dónde están los objetos segmentados.

Mientras caminas con la cámara:
  1. YOLO26-seg segmenta los objetos de interés (por defecto sillas, clase 56 de COCO).
  2. La ZED da la posición 3D de cada píxel de la máscara EN COORDENADAS DEL MUNDO
     (el seguimiento de posición sabe por dónde se movió la cámara).
  3. Cada punto cae en una celda del piso; contamos cuántos puntos cae en cada celda.
  4. Se dibuja el mapa visto desde arriba y, al salir, se guarda y se listan los objetos
     encontrados con su posición (x, y) para compararla con lo medido con cinta.

Coordenadas del mapa (metros): origen = donde arrancó la cámara,
X hacia adelante (arriba en el mapa), Y hacia la izquierda (izquierda en el mapa).

Uso:
    python 02_mapa_en_vivo.py                   # sillas
    python 02_mapa_en_vivo.py --clases 24       # mochilas
    python 02_mapa_en_vivo.py --svo lab1.svo2   # con una grabación

IMPORTANTE: deja la cámara quieta ~2 s al iniciar. Teclas: q / Esc = salir y guardar.
"""

import csv
import math
import os

import cv2
import numpy as np
import pyzed.sl as sl
from ultralytics import YOLO

from comun import (abrir_camara, argumentos_base, color_por_clase, crear_runtime,
                   dispositivo_yolo, puntos_de_mascara, segmentar)

TAM_VENTANA = 600  # píxeles del mapa


class Mapa:
    """Rejilla del piso: cuántos puntos del objeto cayeron en cada celda."""

    def __init__(self, celda):
        self.celda = celda
        self.cuentas = {}       # (i, j) -> número de puntos
        self.trayectoria = []   # posiciones (x, y) de la cámara

    def agregar_puntos(self, puntos):
        if len(puntos) == 0:
            return
        celdas = np.floor(puntos[:, :2] / self.celda).astype(np.int64)
        claves, n = np.unique(celdas, axis=0, return_counts=True)
        for (i, j), c in zip(claves.tolist(), n.tolist()):
            self.cuentas[(i, j)] = self.cuentas.get((i, j), 0) + c

    def limites(self, margen=5):
        """Rango de celdas (i0, i1, j0, j1) que cubre objetos, trayectoria y origen."""
        todas = list(self.cuentas.keys()) + [(0, 0)]
        todas += [(math.floor(x / self.celda), math.floor(y / self.celda)) for x, y in self.trayectoria]
        a = np.array(todas)
        i0, j0 = a.min(axis=0) - margen
        i1, j1 = a.max(axis=0) + margen
        return int(i0), int(i1), int(j0), int(j1)

    def arreglo(self):
        """Matriz de cuentas [i - i0, j - j0] (filas = x, columnas = y)."""
        i0, i1, j0, j1 = self.limites()
        m = np.zeros((i1 - i0 + 1, j1 - j0 + 1), np.float32)
        for (i, j), c in self.cuentas.items():
            m[i - i0, j - j0] = c
        return m, (i0, i1, j0, j1)

    def objetos(self, min_puntos=30, min_celdas=3):
        """Agrupa celdas vecinas con suficientes puntos y devuelve el centro de cada grupo."""
        if not self.cuentas:
            return []
        m, (i0, _, j0, _) = self.arreglo()
        umbral = max(min_puntos, 0.05 * m.max())
        n, etiquetas = cv2.connectedComponents((m >= umbral).astype(np.uint8))
        encontrados = []
        for k in range(1, n):
            filas, cols = np.nonzero(etiquetas == k)
            if len(filas) < min_celdas:
                continue
            pesos = m[filas, cols]
            x = float(np.average((i0 + filas + 0.5) * self.celda, weights=pesos))
            y = float(np.average((j0 + cols + 0.5) * self.celda, weights=pesos))
            encontrados.append((x, y, len(filas) * self.celda ** 2))
        return sorted(encontrados)

    def dibujar(self, yaw=None):
        """Imagen del mapa visto desde arriba: X hacia arriba, Y hacia la izquierda."""
        m, (i0, i1, j0, j1) = self.arreglo()
        filas, cols = m.shape
        s = max(1, int(TAM_VENTANA / max(filas, cols)))  # píxeles por celda

        # Colores: gris = sin objeto; amarillo→rojo = más puntos (escala logarítmica)
        norm = np.log1p(m) / max(np.log1p(m.max()), 1e-6)
        color = cv2.applyColorMap((255 * norm).astype(np.uint8), cv2.COLORMAP_HOT)
        color[m == 0] = (60, 60, 60)
        color = color[::-1, ::-1]  # x hacia arriba, y hacia la izquierda
        img = cv2.resize(color, (cols * s, filas * s), interpolation=cv2.INTER_NEAREST)

        def a_pixel(x, y):
            return (int(((j1 + 1) * self.celda - y) / self.celda * s),
                    int(((i1 + 1) * self.celda - x) / self.celda * s))

        # Rejilla cada 1 m
        for xm in range(math.ceil(i0 * self.celda), math.floor((i1 + 1) * self.celda) + 1):
            _, py = a_pixel(xm, 0)
            cv2.line(img, (0, py), (img.shape[1], py), (90, 90, 90), 1)
        for ym in range(math.ceil(j0 * self.celda), math.floor((j1 + 1) * self.celda) + 1):
            px, _ = a_pixel(0, ym)
            cv2.line(img, (px, 0), (px, img.shape[0]), (90, 90, 90), 1)

        # Origen, trayectoria y cámara
        cv2.drawMarker(img, a_pixel(0, 0), (255, 255, 255), cv2.MARKER_CROSS, 14, 2)
        if len(self.trayectoria) > 1:
            pts = np.array([a_pixel(x, y) for x, y in self.trayectoria], np.int32)
            cv2.polylines(img, [pts], False, (255, 120, 0), 2)
        if self.trayectoria:
            x, y = self.trayectoria[-1]
            cv2.circle(img, a_pixel(x, y), 6, (255, 200, 0), -1)
            if yaw is not None:
                punta = a_pixel(x + 0.5 * math.cos(yaw), y + 0.5 * math.sin(yaw))
                cv2.arrowedLine(img, a_pixel(x, y), punta, (255, 200, 0), 2, tipLength=0.3)

        # Objetos encontrados
        for n, (x, y, _) in enumerate(self.objetos(), start=1):
            px, py = a_pixel(x, y)
            cv2.circle(img, (px, py), 10, (0, 255, 0), 2)
            cv2.putText(img, str(n), (px + 12, py + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0), 2, cv2.LINE_AA)

        cv2.putText(img, "X (adelante) ^   Y (izquierda) <   rejilla = 1 m", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def guardar(self, carpeta):
        os.makedirs(carpeta, exist_ok=True)
        cv2.imwrite(os.path.join(carpeta, "mapa.png"), self.dibujar())
        with open(os.path.join(carpeta, "mapa_celdas.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["x_centro_m", "y_centro_m", "puntos"])
            for (i, j), c in sorted(self.cuentas.items()):
                w.writerow([f"{(i + 0.5) * self.celda:.3f}", f"{(j + 0.5) * self.celda:.3f}", c])
        with open(os.path.join(carpeta, "objetos.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["objeto", "x_m", "y_m", "area_m2"])
            for n, (x, y, a) in enumerate(self.objetos(), start=1):
                w.writerow([n, f"{x:.3f}", f"{y:.3f}", f"{a:.3f}"])


def yaw_de_pose(pose):
    """Ángulo de giro de la cámara alrededor del eje Z (vertical), en radianes."""
    ox, oy, oz, ow = pose.get_orientation(sl.Orientation()).get()
    return math.atan2(2 * (ow * oz + ox * oy), 1 - 2 * (oy * oy + oz * oz))


def main():
    p = argumentos_base("Mapa en vivo de objetos segmentados con la ZED 2i")
    p.add_argument("--celda", type=float, default=0.1, help="Tamaño de celda del mapa (m)")
    p.add_argument("--dist-max", type=float, default=4.0,
                   help="Ignorar puntos a más de esta distancia de la cámara (m)")
    p.add_argument("--salida", default="salidas", help="Carpeta donde se guarda el mapa")
    args = p.parse_args()
    if args.clases is None:
        args.clases = [56]  # sillas

    zed = abrir_camara(args, sistema_ros=True, tracking=True)
    runtime = crear_runtime(args, mundo=True)
    img_zed, nube_zed, pose = sl.Mat(), sl.Mat(), sl.Pose()

    print(f"[INFO] Cargando modelo {args.modelo} ...")
    modelo = YOLO(args.modelo)
    dispositivo = dispositivo_yolo()
    nombres = ", ".join(modelo.names[c] for c in args.clases)
    print(f"[INFO] Mapeando: {nombres}. Deja la cámara quieta 2 s y luego camina despacio.")

    mapa = Mapa(args.celda)
    yaw = None
    try:
        while True:
            err = zed.grab(runtime)
            if err == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
                print("[INFO] Fin del SVO")
                break
            if err != sl.ERROR_CODE.SUCCESS:
                continue

            estado = zed.get_position(pose, sl.REFERENCE_FRAME.WORLD)
            tracking_ok = estado == sl.POSITIONAL_TRACKING_STATE.OK
            cam = np.array(pose.get_translation(sl.Translation()).get(), np.float32)

            zed.retrieve_image(img_zed, sl.VIEW.LEFT)
            frame = cv2.cvtColor(img_zed.get_data(), cv2.COLOR_BGRA2BGR)
            vista = frame.copy()

            if tracking_ok:
                mapa.trayectoria.append((float(cam[0]), float(cam[1])))
                yaw = yaw_de_pose(pose)
                zed.retrieve_measure(nube_zed, sl.MEASURE.XYZ)
                nube = nube_zed.get_data()[:, :, :3]  # coordenadas del MUNDO

                for clase_id, _, _, mascara, _ in segmentar(modelo, frame, args, dispositivo):
                    puntos = puntos_de_mascara(nube, mascara)
                    puntos = puntos[np.linalg.norm(puntos - cam, axis=1) <= args.dist_max]
                    if len(puntos) > 3000:  # no hace falta usar todos los píxeles
                        puntos = puntos[np.random.choice(len(puntos), 3000, replace=False)]
                    mapa.agregar_puntos(puntos)
                    vista[mascara] = (0.5 * vista[mascara] + 0.5 * np.array(color_por_clase(clase_id))).astype(np.uint8)

            texto = (f"camara x={cam[0]:+.2f} y={cam[1]:+.2f} z={cam[2]:+.2f} m  [OK]" if tracking_ok
                     else f"seguimiento: {estado} (no se mapea este cuadro)")
            cv2.putText(vista, texto, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255) if tracking_ok else (0, 0, 255), 2, cv2.LINE_AA)

            cv2.imshow("Camara (q para salir)", vista)
            cv2.imshow("Mapa visto desde arriba", mapa.dibujar(yaw))
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        zed.close()

    if not mapa.cuentas:
        print("[AVISO] No se mapeó ningún objeto. ¿Se veían en la cámara? ¿El seguimiento decía OK?")
        return
    mapa.guardar(args.salida)
    print(f"\n[OK] Mapa guardado en {args.salida}/mapa.png, mapa_celdas.csv y objetos.csv")
    print("Objetos encontrados (compáralos con tus medidas con cinta):")
    for n, (x, y, area) in enumerate(mapa.objetos(), start=1):
        print(f"  {n}: x = {x:+.2f} m (adelante)   y = {y:+.2f} m (izquierda)   área = {area:.2f} m²")


if __name__ == "__main__":
    main()
```

</details>

**Cómo funciona:**

- Activa el **seguimiento de posición**: la ZED calcula por dónde se mueve usando la imagen y la IMU.
- Usa coordenadas **X adelante, Y izquierda, Z arriba** (como en ROS), con origen donde arrancó la cámara. Así el piso es el plano X–Y.
- Pide los puntos 3D **en coordenadas del mundo**: aunque camines, una silla siempre cae en el mismo lugar.
- Cada punto de la máscara cae en una celda de 10 × 10 cm del piso, y se cuenta cuántos puntos hay por celda.
- Las celdas vecinas con muchos puntos se juntan y forman un "objeto", con su posición (x, y).

### 3.1 Preparar la escena

1. Acomoda **3 o 4 sillas** separadas al menos 1 m entre sí, en un área de unos 3 × 4 m.
2. Marca con cinta adhesiva en el piso el **punto de inicio** de la cámara y hacia dónde mira (eso será el eje X).
3. Con una cinta métrica, mide la posición del **centro** de cada silla desde ese punto: **x** hacia adelante, **y** hacia la izquierda (negativo si está a la derecha).

| Silla | x medida (m) | y medida (m) |
|---|---|---|
| 1 | | |
| 2 | | |
| 3 | | |

### 3.2 Correr

```bash
python 02_mapa_en_vivo.py
```

1. Párate en el punto de inicio con la cámara a la altura del pecho, mirando hacia adelante y un poco hacia el piso.
2. **Quédate quieto 2 segundos** hasta que diga `[OK]` arriba a la izquierda.
3. Camina **despacio** hacia adelante 2–3 m, viendo las sillas.
4. Presiona `q` para terminar y guardar.

Se abren dos ventanas: la cámara con las sillas pintadas y el **mapa visto desde arriba** (cruz blanca = inicio, línea azul = tu recorrido, flecha = hacia dónde mira la cámara, manchas = sillas, círculos verdes numerados = objetos encontrados).

✅ **Revisa mientras caminas:**

1. Arriba a la izquierda dice `[OK]`. Si dice otra cosa, ese cuadro no se usa en el mapa.
2. Camina 1 m hacia adelante (mídelo en el piso): `x` debe llegar a ~`+1.00`.
3. Un paso a la izquierda: `y` aumenta.
4. Aunque camines, cada silla se queda en el mismo lugar del mapa (no deja "rastro").

✅ **Al terminar**, la terminal imprime algo así:

```
[OK] Mapa guardado en salidas/mapa.png, mapa_celdas.csv y objetos.csv
Objetos encontrados (compáralos con tus medidas con cinta):
  1: x = +1.52 m (adelante)   y = -0.38 m (izquierda)   área = 0.31 m²
  2: x = +2.03 m (adelante)   y = +0.47 m (izquierda)   área = 0.28 m²
```

### 3.3 Comparar con la cinta

Completa la tabla con lo que imprimió el programa:

| Silla | x medida | y medida | x mapa | y mapa | Error (cm) |
|---|---|---|---|---|---|
| 1 | | | | | |
| 2 | | | | | |

`Error = √((x_mapa − x_medida)² + (y_mapa − y_medida)²)`

Ese es el **error de ubicación** de tu sistema. Es exactamente la validación que después harás con maleza en campo.

Archivos guardados en `salidas/`:

| Archivo | Contenido |
|---|---|
| `mapa.png` | El mapa visto desde arriba |
| `objetos.csv` | Cada objeto encontrado con su x, y y área |
| `mapa_celdas.csv` | Cada celda con la cantidad de puntos |

### 3.4 Con una grabación (sin la cámara en vivo)

Graba con el script de Tutorial-ZED2i y procesa después las veces que quieras:

```bash
cd ~/Tutorial-ZED2i/python
python 04_grabar_svo.py --salida ~/lab1.svo2 --segundos 30

cd ~/Estereo-segmentaci-n/python
python 02_mapa_en_vivo.py --svo ~/lab1.svo2
```

Así puedes probar distintos tamaños de celda con la misma grabación, por ejemplo `--celda 0.05` o `--celda 0.2`.

---

## Si algo falla

| Problema | Solución |
|---|---|
| `No se pudo importar pyzed` | `source ~/zed_venv/bin/activate` |
| `ModuleNotFoundError: comun` | Corre los scripts desde la carpeta `python/` |
| `No se pudo abrir: CAMERA NOT DETECTED` | Cierra ZED Explorer u otro programa que use la cámara; usa un puerto USB 3 |
| El seguimiento no dice `[OK]` | Quédate quieto al inicio y apunta a algo con textura, no a una pared lisa |
| Las sillas dejan "rastro" en el mapa | Camina más despacio y sin giros bruscos |
| No detecta las sillas | Baja la confianza: `--conf 0.25`, o usa `--modelo yolo26s-seg.pt` |
| Una silla sale como dos objetos | Sube el tamaño de celda: `--celda 0.15` |
| Va lento | Agrega `--half`, o usa `--imgsz 480` |

---

## Qué sigue

Cuando esto funcione, para la tesis solo cambia **qué se segmenta**:

1. Entrenar un modelo YOLO26-seg propio con imágenes de maleza (etiquetadas con polígonos en Roboflow).
2. Correr los mismos scripts con tu modelo: `--modelo best.pt --clases 0`.
3. La versión en ROS 2 irá en el repositorio [UBUNTU-ROS2-ZED2i](https://github.com/felixherrera2196/UBUNTU-ROS2-ZED2i).
