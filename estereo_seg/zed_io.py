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
