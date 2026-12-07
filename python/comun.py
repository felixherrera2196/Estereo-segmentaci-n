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
