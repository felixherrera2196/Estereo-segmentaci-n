# Estéreo-segmentación: mapa de maleza con ZED 2i

Tutorial paso a paso para:

1. **Segmentar** maleza (y otras clases del suelo) con YOLO11-seg.
2. **Ubicar** cada píxel segmentado en 3D usando la cámara estéreo ZED 2i.
3. **Crear un mapa** en rejilla con el porcentaje de maleza por celda.

Está pensado para trabajar primero **sin robot**: grabas con la cámara en la
mano (o en un carrito), procesas en tu computadora y, al final, lo pasas a un
nodo de ROS 2 para correrlo en la Jetson.

## Flujo general

```
ZED 2i ──► grabación .svo2 ──► imágenes ──► etiquetado (Roboflow) ──► entrenamiento YOLO11-seg
                │                                                              │
                └──────────────► segmentación + profundidad + posición ◄───────┘
                                              │
                                      puntos 3D en el mundo
                                              │
                                  mapa de cobertura de maleza
```

## Clases

| Código | Clase | Qué es |
|---|---|---|
| 0 | `suelo` | Tierra desnuda. No se etiqueta: es todo lo que no tenga otra clase |
| 1 | `maleza` | Cualquier planta viva que no sea el cultivo |
| 2 | `hojarasca` | Hojas secas y ramitas caídas |
| 3 | `tronco_rama` | Tronco y ramas bajas del árbol |

## Empieza aquí: modo laboratorio

¿Solo tienes la laptop y la ZED 2i? Practica todo el sistema con sillas,
mochilas o plantas en maceta usando un modelo ya entrenado, sin etiquetar nada:

**[Modo laboratorio](docs/laboratorio.md)** → `scripts/00_prueba_en_vivo.py`

```bash
python scripts/00_prueba_en_vivo.py        # segmentación + distancia en vivo
```

## Tutorial

| Parte | Tema | Script |
|---|---|---|
| [Lab](docs/laboratorio.md) | Modo laboratorio con objetos comunes (sin entrenar) | `scripts/00_prueba_en_vivo.py` |
| [0](docs/00_instalacion.md) | Instalación | — |
| [1](docs/01_grabar.md) | Grabar recorridos con la ZED 2i | `scripts/01_grabar_svo.py` |
| [2](docs/02_extraer_imagenes.md) | Extraer imágenes para etiquetar | `scripts/02_extraer_imagenes.py` |
| [3](docs/03_etiquetar.md) | Etiquetar en Roboflow | — |
| [4](docs/04_entrenar.md) | Entrenar YOLO11-seg | `scripts/03_entrenar.py` |
| [5](docs/05_probar_segmentacion.md) | Probar la segmentación | `scripts/04_segmentar_imagenes.py` |
| [6](docs/06_ubicacion_3d.md) | Ubicar la maleza en 3D | `scripts/05_ubicar_3d.py` |
| [7](docs/07_mapa.md) | Crear el mapa de cobertura | `scripts/06_crear_mapa.py` |
| [8](docs/08_ros2.md) | Llevarlo a ROS 2 | `ros2/nodo_mapa_maleza.py` |

## Estructura

```
estereo_seg/          código compartido
  zed_io.py           abrir la ZED o un SVO y leer imagen, XYZ, profundidad y posición
  segmentacion.py     YOLO-seg -> mapa de etiquetas por píxel
  proyeccion.py       píxeles etiquetados -> puntos 3D filtrados
  mapa.py             rejilla de cobertura de maleza
scripts/              un script por parte del tutorial
ros2/                 nodo de ROS 2
tests/                pruebas con datos sintéticos (no necesitan cámara)
docs/                 las guías
```

## Prueba rápida sin cámara

```bash
pip install numpy matplotlib
python tests/test_mapa.py
python tests/ejemplo_sintetico.py
python scripts/06_crear_mapa.py --puntos salidas/sintetico_puntos.npz --salida salidas/mapa_sintetico
```

Resultado con datos sintéticos:

![Mapa sintético](docs/img/mapa_sintetico.png)
