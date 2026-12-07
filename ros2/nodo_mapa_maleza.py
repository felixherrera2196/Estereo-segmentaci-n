"""Parte 8. Nodo de ROS 2 que hace todo el proceso en línea.

Lee la ZED (en vivo o un SVO), segmenta, ubica en 3D y publica:
  /mapa_maleza      nav_msgs/OccupancyGrid  (0..100 = % de maleza, -1 = sin datos)
  /maleza/vista     sensor_msgs/Image       (imagen con las clases pintadas)

Uso (desde la raíz del repositorio, con ROS 2 cargado):
    python3 ros2/nodo_mapa_maleza.py --ros-args \
        -p pesos:=runs/segment/maleza/weights/best.pt \
        -p svo:=datos/svo/recorrido1.svo2 \
        -p altura_camara:=0.60

Si `svo` se deja vacío, usa la cámara conectada.
En RViz2: Fixed Frame = zed_mundo, agrega un display "Map" con el tópico /mapa_maleza.

Nota: este nodo abre la cámara directamente con el SDK, así que no lo
corras al mismo tiempo que el wrapper oficial zed_ros2_wrapper.
"""
import os
import sys

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from sensor_msgs.msg import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from estereo_seg.mapa import MapaCobertura  # noqa: E402
from estereo_seg.proyeccion import filtrar_por_altura, puntos_etiquetados  # noqa: E402
from estereo_seg.segmentacion import Segmentador, dibujar, leer_objetivo  # noqa: E402
from estereo_seg.zed_io import LectorZED, abrir_zed  # noqa: E402


class NodoMapaMaleza(Node):
    def __init__(self):
        super().__init__("mapa_maleza")
        self.declare_parameter("pesos", "")
        self.declare_parameter("svo", "")
        self.declare_parameter("altura_camara", 0.6)
        self.declare_parameter("celda", 0.25)
        self.declare_parameter("cada", 3)
        self.declare_parameter("paso", 8)
        self.declare_parameter("dist_max", 3.0)
        self.declare_parameter("min_obs", 20)
        self.declare_parameter("frame_id", "zed_mundo")
        self.declare_parameter("alto_max", 1.0)
        self.declare_parameter("objetivo", "")  # p. ej. "chair" con un modelo COCO

        p = lambda n: self.get_parameter(n).value  # noqa: E731
        if not p("pesos"):
            raise RuntimeError("Falta el parámetro 'pesos'")

        self.seg = Segmentador(p("pesos"), objetivo=leer_objetivo(p("objetivo")))
        self.zed = abrir_zed(svo=p("svo") or None, tracking=True)
        self.lector = LectorZED(self.zed, mundo=True)
        self.mapa = MapaCobertura(tam_celda=p("celda"))
        self.z_suelo = -float(p("altura_camara"))
        self.cada, self.paso = int(p("cada")), int(p("paso"))
        self.dist_max, self.min_obs = float(p("dist_max")), int(p("min_obs"))
        self.frame_id = p("frame_id")
        self.alto_max = float(p("alto_max"))

        self.pub_mapa = self.create_publisher(OccupancyGrid, "mapa_maleza", 1)
        self.pub_vista = self.create_publisher(Image, "maleza/vista", 1)
        self.procesados = 0
        self.timer = self.create_timer(0.0, self.paso_proceso)
        self.get_logger().info("Nodo de mapa de maleza iniciado")

    def paso_proceso(self):
        dato = self.lector.siguiente()
        if dato is None:
            self.get_logger().info("Fin del SVO. El último mapa queda publicado.")
            self.timer.cancel()
            return
        if not dato["ok"] or not dato["tracking_ok"] or dato["idx"] % self.cada != 0:
            return

        etiquetas = self.seg.segmentar(dato["bgr"])
        pts, cls = puntos_etiquetados(dato["xyz"], dato["profundidad"], etiquetas,
                                      paso=self.paso, dist_max=self.dist_max)
        pts, cls = filtrar_por_altura(pts, cls, self.z_suelo, alto_max=self.alto_max)
        self.mapa.agregar(pts, cls)
        self.procesados += 1

        self.publicar_vista(dibujar(dato["bgr"], etiquetas))
        if self.procesados % 5 == 0:
            self.publicar_mapa()

    def publicar_vista(self, bgr):
        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "zed_camara"
        msg.height, msg.width = bgr.shape[:2]
        msg.encoding = "bgr8"
        msg.step = msg.width * 3
        msg.data = np.ascontiguousarray(bgr).tobytes()
        self.pub_vista.publish(msg)

    def publicar_mapa(self):
        try:
            cobertura, _, extent = self.mapa.como_arreglos(min_obs=self.min_obs)
        except ValueError:
            return
        valores = np.where(np.isfinite(cobertura),
                           np.clip(np.round(cobertura * 100), 0, 100), -1).astype(np.int8)

        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        msg.info.resolution = float(self.mapa.tam_celda)
        msg.info.height, msg.info.width = valores.shape
        msg.info.origin.position.x = float(extent[0])
        msg.info.origin.position.y = float(extent[2])
        msg.info.origin.orientation.w = 1.0
        msg.data = valores.flatten().tolist()  # fila por fila, empezando en y mínima
        self.pub_mapa.publish(msg)

    def destroy_node(self):
        self.zed.close()
        super().destroy_node()


def main():
    rclpy.init()
    nodo = NodoMapaMaleza()
    try:
        rclpy.spin(nodo)
    except KeyboardInterrupt:
        pass
    finally:
        nodo.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
