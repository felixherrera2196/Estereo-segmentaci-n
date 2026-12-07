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
