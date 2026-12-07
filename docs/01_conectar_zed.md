# Parte 1. Conectar la ZED 2i desde Python

Al terminar esta parte tendrás el código que abre la cámara (o una grabación) y
entrega, en cada cuadro, la imagen, la profundidad, los puntos 3D y la posición
de la cámara. Y un script que verifica que todo eso funciona.

## 1.1 Archivos de esta parte

| Archivo | Para qué sirve |
|---|---|
| `estereo_seg/__init__.py` | Define las clases (suelo, maleza, hojarasca, tronco) y sus colores |
| `estereo_seg/zed_io.py` | Abre la ZED o un SVO y lee cada cuadro |
| `scripts/verificar_zed.py` | Prueba la cámara: imagen, profundidad e IMU |

Si clonaste el repositorio (Opción A), ya existen: solo revisa que estén con
`ls estereo_seg scripts`. Si vas desde cero (Opción B), créalos con el código
de abajo. Para crear un archivo puedes usar VS Code (`code ruta/archivo.py`) o
nano (`nano ruta/archivo.py`), pegar el código y guardar.

### Archivo `estereo_seg/__init__.py`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls estereo_seg/__init__.py`.
- **Opción B (desde cero):** crea el archivo (`code estereo_seg/__init__.py` o `nano estereo_seg/__init__.py`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>estereo_seg/__init__.py</code></summary>

```python
"""Segmentación de maleza con cámara estéreo ZED 2i y mapeo de cobertura."""

# Códigos de clase usados en todo el proyecto.
# 0 = suelo (todo lo que no se etiqueta se considera suelo / fondo)
SUELO = 0
MALEZA = 1
HOJARASCA = 2
TRONCO_RAMA = 3

NOMBRES_CLASE = {
    SUELO: "suelo",
    MALEZA: "maleza",
    HOJARASCA: "hojarasca",
    TRONCO_RAMA: "tronco_rama",
}

# Colores BGR para dibujar cada clase sobre la imagen
COLORES_BGR = {
    MALEZA: (0, 255, 0),         # verde
    HOJARASCA: (0, 165, 255),    # naranja
    TRONCO_RAMA: (255, 0, 255),  # magenta
}
```

</details>

### Archivo `estereo_seg/zed_io.py`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls estereo_seg/zed_io.py`.
- **Opción B (desde cero):** crea el archivo (`code estereo_seg/zed_io.py` o `nano estereo_seg/zed_io.py`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>estereo_seg/zed_io.py</code></summary>

```python
"""Lectura de la ZED 2i (cámara en vivo o archivo SVO/SVO2).

Entrega, por cada cuadro:
  - la imagen izquierda (BGR),
  - la nube de puntos XYZ (en metros),
  - la profundidad (en metros),
  - el estado del seguimiento de posición y la posición de la cámara.

Sistema de coordenadas: RIGHT_HANDED_Z_UP_X_FWD
  X = hacia adelante, Y = hacia la izquierda, Z = hacia arriba.
Con el seguimiento activado, el "mundo" tiene su origen donde arrancó la
cámara y el eje Z alineado con la gravedad (gracias a la IMU de la ZED 2i).
"""
import cv2
import numpy as np
import pyzed.sl as sl


def abrir_zed(svo=None, tracking=True, depth_mode="NEURAL",
              resolucion="HD720", fps=15):
    """Abre la cámara (o un SVO) y, si se pide, activa el seguimiento de posición."""
    init = sl.InitParameters()
    if svo:
        init.set_from_svo_file(str(svo))
        init.svo_real_time_mode = False  # procesar todos los cuadros, sin saltar
    else:
        init.camera_resolution = getattr(sl.RESOLUTION, resolucion)
        init.camera_fps = fps
    init.depth_mode = getattr(sl.DEPTH_MODE, depth_mode)
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Z_UP_X_FWD

    zed = sl.Camera()
    err = zed.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"No se pudo abrir la ZED: {err}")

    if tracking:
        params = sl.PositionalTrackingParameters()
        params.set_gravity_as_origin = True
        err = zed.enable_positional_tracking(params)
        if err != sl.ERROR_CODE.SUCCESS:
            zed.close()
            raise RuntimeError(f"No se pudo activar el seguimiento de posición: {err}")
    return zed


class LectorZED:
    """Lee cuadros uno por uno.

    Si `mundo=True`, los puntos XYZ salen en coordenadas del mundo
    (requiere el seguimiento de posición activado en `abrir_zed`).
    """

    def __init__(self, zed, mundo=True):
        self.zed = zed
        self.mundo = mundo
        self.tracking = zed.is_positional_tracking_enabled()
        if mundo and not self.tracking:
            raise RuntimeError("mundo=True necesita abrir la ZED con tracking=True")
        self.rt = sl.RuntimeParameters()
        if mundo:
            self.rt.measure3D_reference_frame = sl.REFERENCE_FRAME.WORLD
        self._img = sl.Mat()
        self._xyz = sl.Mat()
        self._prof = sl.Mat()
        self._pose = sl.Pose()
        self._contador = 0

    def siguiente(self):
        """Devuelve un diccionario con el cuadro, o None si terminó el SVO.

        Si el cuadro no se pudo leer, devuelve {"ok": False}.
        """
        err = self.zed.grab(self.rt)
        if err == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
            return None
        if err != sl.ERROR_CODE.SUCCESS:
            return {"ok": False}

        tracking_ok = True
        posicion = np.zeros(3, np.float32)
        if self.tracking:
            estado = self.zed.get_position(self._pose, sl.REFERENCE_FRAME.WORLD)
            tracking_ok = estado == sl.POSITIONAL_TRACKING_STATE.OK
            posicion = np.array(
                self._pose.get_translation(sl.Translation()).get(), np.float32)

        self.zed.retrieve_image(self._img, sl.VIEW.LEFT)
        bgr = cv2.cvtColor(self._img.get_data(), cv2.COLOR_BGRA2BGR)

        self.zed.retrieve_measure(self._xyz, sl.MEASURE.XYZ)
        xyz = self._xyz.get_data()[:, :, :3].copy()

        self.zed.retrieve_measure(self._prof, sl.MEASURE.DEPTH)
        profundidad = self._prof.get_data().copy()

        idx = self._contador
        try:
            idx = self.zed.get_svo_position()
        except Exception:
            pass
        self._contador += 1

        return {
            "ok": True,
            "idx": idx,
            "bgr": bgr,
            "xyz": xyz,
            "profundidad": profundidad,
            "tracking_ok": tracking_ok,
            "posicion_camara": posicion,
        }
```

</details>

**Lo importante de `zed_io.py`:**

- `abrir_zed()` configura la cámara en metros y con el sistema de coordenadas
  **X hacia adelante, Y a la izquierda, Z hacia arriba**.
- Si `tracking=True`, activa el seguimiento de posición: la ZED calcula por
  dónde se mueve usando la imagen y su IMU.
- `LectorZED.siguiente()` devuelve un diccionario con `bgr` (imagen),
  `xyz` (posición 3D de cada píxel), `profundidad`, `tracking_ok` y
  `posicion_camara`.
- Con `mundo=True`, los puntos `xyz` salen en coordenadas del mundo (fijas),
  no respecto a la cámara.

### Archivo `scripts/verificar_zed.py`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls scripts/verificar_zed.py`.
- **Opción B (desde cero):** crea el archivo (`code scripts/verificar_zed.py` o `nano scripts/verificar_zed.py`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>scripts/verificar_zed.py</code></summary>

```python
"""Parte 1. Verifica que la ZED 2i funciona desde Python.

Uso:
    python scripts/verificar_zed.py

Revisa, en orden:
  1. que se abre la cámara y qué modelo / número de serie / resolución tiene,
  2. que llegan imágenes,
  3. que hay profundidad (distancia al centro de la imagen),
  4. que la IMU funciona (la gravedad debe medir ~9.8 m/s²).

Guarda en salidas/verificacion/ la imagen izquierda y un mapa de profundidad.
"""
import os
import sys

import cv2
import numpy as np
import pyzed.sl as sl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from estereo_seg.zed_io import LectorZED, abrir_zed  # noqa: E402


def ok(msg):
    print(f"  [OK]    {msg}")


def falla(msg):
    print(f"  [FALLA] {msg}")


def main():
    print("1) Abriendo la cámara...")
    try:
        zed = abrir_zed(tracking=False)
    except RuntimeError as e:
        falla(str(e))
        print("     Revisa el cable USB 3 y que ZED Explorer vea la cámara.")
        sys.exit(1)

    info = zed.get_camera_information()
    conf = info.camera_configuration
    ok(f"Modelo {info.camera_model}, serie {info.serial_number}, "
       f"{conf.resolution.width}x{conf.resolution.height} a {conf.fps:.0f} fps")
    ok(f"ZED SDK {sl.Camera.get_sdk_version()}")

    print("2) Leyendo imágenes...")
    lector = LectorZED(zed, mundo=False)
    dato = None
    for _ in range(30):  # los primeros cuadros pueden salir oscuros
        d = lector.siguiente()
        if d and d["ok"]:
            dato = d
    if dato is None:
        falla("No llegaron imágenes")
        zed.close()
        sys.exit(1)
    ok(f"Imagen de {dato['bgr'].shape[1]}x{dato['bgr'].shape[0]} píxeles")

    print("3) Revisando profundidad...")
    prof = dato["profundidad"]
    alto, ancho = prof.shape
    centro = prof[alto // 2 - 5:alto // 2 + 5, ancho // 2 - 5:ancho // 2 + 5]
    centro = centro[np.isfinite(centro)]
    validos = 100.0 * np.isfinite(prof).mean()
    if centro.size:
        ok(f"Distancia al centro de la imagen: {np.median(centro):.2f} m")
    else:
        falla("El centro de la imagen no tiene profundidad (¿muy cerca? ¿pared lisa?)")
    ok(f"{validos:.0f}% de los píxeles tienen profundidad válida")

    print("4) Revisando la IMU...")
    sensores = sl.SensorsData()
    if zed.get_sensors_data(sensores, sl.TIME_REFERENCE.CURRENT) == sl.ERROR_CODE.SUCCESS:
        acc = np.array(sensores.get_imu_data().get_linear_acceleration())
        g = float(np.linalg.norm(acc))
        if 9.0 < g < 10.6:
            ok(f"Gravedad medida: {g:.2f} m/s²")
        else:
            falla(f"Gravedad medida: {g:.2f} m/s² (se esperaba ~9.8 con la cámara quieta)")
    else:
        falla("No se pudieron leer los sensores")

    os.makedirs("salidas/verificacion", exist_ok=True)
    cv2.imwrite("salidas/verificacion/izquierda.jpg", dato["bgr"])
    p = np.nan_to_num(prof, nan=0.0, posinf=0.0, neginf=0.0)
    p = np.clip(p / 5.0, 0, 1)  # 0 a 5 m
    color = cv2.applyColorMap((255 * (1 - p)).astype(np.uint8), cv2.COLORMAP_JET)
    color[p == 0] = 0
    cv2.imwrite("salidas/verificacion/profundidad.jpg", color)
    print("Imágenes guardadas en salidas/verificacion/ (rojo = cerca, azul = lejos)")

    zed.close()
    print("\nTodo listo: la ZED 2i funciona desde Python.")


if __name__ == "__main__":
    main()
```

</details>

## 1.2 Verificar

Apunta la cámara a algo con textura (un escritorio, una silla) a más de 50 cm, sin moverla:

```bash
python scripts/verificar_zed.py
```

✅ **Debe imprimir algo así:**

```
1) Abriendo la cámara...
  [OK]    Modelo ZED2i, serie 12345678, 1280x720 a 15 fps
  [OK]    ZED SDK 5.x.x
2) Leyendo imágenes...
  [OK]    Imagen de 1280x720 píxeles
3) Revisando profundidad...
  [OK]    Distancia al centro de la imagen: 1.42 m
  [OK]    87% de los píxeles tienen profundidad válida
4) Revisando la IMU...
  [OK]    Gravedad medida: 9.79 m/s²
Imágenes guardadas en salidas/verificacion/ (rojo = cerca, azul = lejos)

Todo listo: la ZED 2i funciona desde Python.
```

✅ **Comprueba la distancia con una cinta:** mide la distancia real al objeto
del centro de la imagen. Debe coincidir con pocos centímetros de diferencia.

✅ **Abre las imágenes** `salidas/verificacion/izquierda.jpg` y
`salidas/verificacion/profundidad.jpg`. En la de profundidad, lo cercano se ve
rojo y lo lejano azul; lo negro no tiene profundidad.

## 1.3 Si algo falla

| Error | Causa probable | Solución |
|---|---|---|
| `ModuleNotFoundError: No module named 'pyzed'` | Entorno virtual no activo | `source venv/bin/activate` |
| `ModuleNotFoundError: No module named 'estereo_seg'` | No estás en la raíz del proyecto | `cd ~/Estereo-segmentacion` |
| `No se pudo abrir la ZED: CAMERA NOT DETECTED` | Cable, puerto o la cámara está abierta en otro programa | Cierra ZED Explorer; usa un puerto USB 3 |
| Profundidad "sin valor" en el centro | Objeto a menos de ~30 cm o superficie lisa | Aléjate y apunta a algo con textura |
| Gravedad muy distinta de 9.8 | La cámara se movió durante la prueba | Repite con la cámara quieta |

Siguiente: [Parte 2. Segmentar en vivo](02_segmentar_en_vivo.md)
