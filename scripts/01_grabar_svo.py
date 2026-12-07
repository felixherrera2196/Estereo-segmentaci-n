"""Parte 1. Graba un recorrido con la ZED 2i en formato SVO2.

Uso:
    python scripts/01_grabar_svo.py --salida datos/svo/recorrido1.svo2

Presiona Ctrl+C para terminar la grabación.
El SVO2 guarda imagen estéreo + IMU, así que después puedes calcular
profundidad y posición sin tener la cámara conectada.
"""
import argparse
import os
import signal

import pyzed.sl as sl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", required=True, help="Archivo .svo2 de salida")
    ap.add_argument("--resolucion", default="HD720", help="HD720, HD1080, HD2K")
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)

    init = sl.InitParameters()
    init.camera_resolution = getattr(sl.RESOLUTION, args.resolucion)
    init.camera_fps = args.fps
    init.depth_mode = sl.DEPTH_MODE.NONE  # no hace falta calcular profundidad al grabar

    zed = sl.Camera()
    err = zed.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        raise SystemExit(f"No se pudo abrir la ZED: {err}")

    rec = sl.RecordingParameters(args.salida, sl.SVO_COMPRESSION_MODE.H264)
    err = zed.enable_recording(rec)
    if err != sl.ERROR_CODE.SUCCESS:
        zed.close()
        raise SystemExit(f"No se pudo iniciar la grabación: {err}")

    detener = {"si": False}
    signal.signal(signal.SIGINT, lambda *_: detener.update(si=True))

    print(f"Grabando en {args.salida} ... (Ctrl+C para terminar)")
    cuadros = 0
    while not detener["si"]:
        if zed.grab() == sl.ERROR_CODE.SUCCESS:
            cuadros += 1
            if cuadros % (args.fps * 5) == 0:
                print(f"  {cuadros} cuadros (~{cuadros / args.fps:.0f} s)")

    zed.disable_recording()
    zed.close()
    print(f"Listo: {cuadros} cuadros guardados.")


if __name__ == "__main__":
    main()
