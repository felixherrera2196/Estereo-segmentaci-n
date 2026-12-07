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
