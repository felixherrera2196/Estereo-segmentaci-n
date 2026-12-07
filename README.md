# Estéreo-segmentación: mapa de maleza con ZED 2i

Tutorial paso a paso para:

1. **Segmentar** objetos (primero sillas en el laboratorio, después maleza) con YOLO11-seg.
2. **Ubicar** cada píxel segmentado en 3D con la cámara estéreo ZED 2i.
3. **Crear un mapa** en rejilla con el porcentaje del objetivo por celda.

Se empieza **en el laboratorio, solo con la laptop y la ZED 2i**, usando un
modelo ya entrenado (sin etiquetar nada). Cuando todo funciona, se cambia el
modelo por uno de maleza y se lleva a campo y a ROS 2.

Cada parte tiene:
- ✅ **comandos de verificación** con el resultado esperado,
- 🛠️ **dos opciones** para cada archivo: usarlo del repositorio (Opción A) o crearlo desde cero con el código completo (Opción B),
- una tabla de **qué hacer si algo falla**.

## Tutorial

| Parte | Qué logras | Archivos |
|---|---|---|
| [0. Preparar el entorno](docs/00_preparar_entorno.md) | GPU, ZED SDK, pyzed, PyTorch y YOLO verificados | `requirements.txt`, `.gitignore` |
| [1. Conectar la ZED desde Python](docs/01_conectar_zed.md) | Imagen, profundidad e IMU funcionando | `estereo_seg/__init__.py`, `estereo_seg/zed_io.py`, `scripts/verificar_zed.py` |
| [2. Segmentar en vivo](docs/02_segmentar_en_vivo.md) | Objetos pintados con su distancia y posición; seguimiento verificado | `estereo_seg/segmentacion.py`, `scripts/segmentar_en_vivo.py` |
| [3. Grabar recorridos](docs/03_grabar_svo.md) | Grabaciones SVO2 para procesar sin cámara | `scripts/grabar_svo.py` |
| [4. Ubicar en 3D](docs/04_ubicar_3d.md) | Puntos de cada objeto en coordenadas del mundo | `estereo_seg/proyeccion.py`, `scripts/ubicar_3d.py`, `scripts/revisar_puntos.py` |
| [5. Crear el mapa](docs/05_mapa.md) | Mapa de calor validado contra medidas con cinta | `estereo_seg/mapa.py`, `scripts/crear_mapa.py`, `tests/` |
| [6. ROS 2](docs/06_ros2.md) | Nodo que publica el mapa en vivo, visto en RViz2 | `ros2/nodo_mapa_maleza.py` |
| [7. Pasar a maleza](docs/07_pasar_a_maleza.md) | Modelo propio de maleza y mapa de la huerta | `scripts/extraer_imagenes.py`, `scripts/entrenar.py`, `scripts/segmentar_imagenes.py` |

## Inicio rápido (Opción A)

```bash
git clone https://github.com/felixherrera2196/Estereo-segmentaci-n.git Estereo-segmentacion
cd Estereo-segmentacion
python3 -m venv --system-site-packages venv && source venv/bin/activate
python /usr/local/zed/get_python_api.py
pip install -r requirements.txt

python scripts/verificar_zed.py          # ¿funciona la cámara?
python scripts/segmentar_en_vivo.py      # segmentación + distancia en vivo
```

## Clases

| Código | Clase | Qué es |
|---|---|---|
| 0 | `suelo` | Piso o tierra. No se etiqueta: es todo lo que no tenga otra clase |
| 1 | `maleza` | La clase de interés: maleza en campo (o la silla, en el laboratorio) |
| 2 | `hojarasca` | Hojas secas y ramitas caídas |
| 3 | `tronco_rama` | Tronco y ramas bajas del árbol |

## Estructura

```
estereo_seg/              código compartido
  __init__.py             clases y colores
  zed_io.py               abrir la ZED o un SVO; leer imagen, XYZ, profundidad y posición
  segmentacion.py         YOLO-seg -> mapa de etiquetas por píxel
  proyeccion.py           píxeles etiquetados -> puntos 3D filtrados
  mapa.py                 rejilla de cobertura
scripts/
  verificar_zed.py        prueba de la cámara (Parte 1)
  segmentar_en_vivo.py    segmentación + distancia en vivo (Parte 2)
  grabar_svo.py           grabar recorridos (Parte 3)
  ubicar_3d.py            SVO -> puntos 3D en el mundo (Parte 4)
  revisar_puntos.py       resumen de los puntos (Parte 4)
  crear_mapa.py           puntos -> mapa (Parte 5)
  extraer_imagenes.py     SVO -> imágenes para etiquetar (Parte 7)
  entrenar.py             entrenar YOLO11-seg (Parte 7)
  segmentar_imagenes.py   probar el modelo en imágenes (Parte 7)
ros2/nodo_mapa_maleza.py  nodo de ROS 2 (Parte 6)
tests/                    pruebas sin cámara
configs/                  ejemplo de data.yaml
docs/                     las guías
```

## Prueba sin cámara

```bash
python tests/test_mapa.py
python tests/ejemplo_sintetico.py
python scripts/crear_mapa.py --puntos salidas/sintetico_puntos.npz --salida salidas/mapa_sintetico
```

![Mapa sintético](docs/img/mapa_sintetico.png)
