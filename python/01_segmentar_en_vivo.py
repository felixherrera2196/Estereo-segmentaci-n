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
