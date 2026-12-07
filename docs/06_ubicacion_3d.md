# Parte 6. Ubicar la maleza en 3D

Aquí está la ventaja de la cámara estéreo: además de la imagen, la ZED da la
**posición 3D de cada píxel**.

## La idea en 3 pasos

1. **Píxel → punto 3D respecto a la cámara.** La ZED calcula la profundidad de
   cada píxel y nos da su X, Y, Z en metros (`MEASURE.XYZ`).
2. **Cámara → mundo.** Activamos el *seguimiento de posición*: la ZED estima por
   dónde se mueve usando la imagen y su IMU. Con
   `measure3D_reference_frame = WORLD`, el SDK nos entrega los puntos ya en
   coordenadas del mundo. Así, aunque la cámara avance, una planta queda
   siempre en el mismo lugar.
3. **Nos quedamos con el suelo.** Quitamos puntos muy lejanos o sin profundidad,
   y los que no están a la altura del suelo (por ejemplo la copa del árbol).

## Sistema de coordenadas

Usamos `RIGHT_HANDED_Z_UP_X_FWD`:

- **X** hacia adelante, **Y** hacia la izquierda, **Z** hacia arriba.
- El origen del mundo es el lugar donde arrancó la cámara.
- Z está alineado con la gravedad (gracias a la IMU de la ZED 2i).

Por eso, si la cámara arrancó a 0.60 m del suelo, el suelo está más o menos en
**z = -0.60**. Ese es el dato `--altura-camara`.

## Ejecutar

```bash
python scripts/05_ubicar_3d.py \
    --svo datos/svo/recorrido1.svo2 \
    --pesos runs/segment/maleza/weights/best.pt \
    --altura-camara 0.60 \
    --salida salidas/recorrido1_puntos.npz
```

| Opción | Defecto | Qué hace |
|---|---|---|
| `--cada` | `3` | Segmenta 1 de cada 3 cuadros (el seguimiento sí usa todos) |
| `--paso` | `8` | Toma 1 de cada 8 píxeles en cada dirección |
| `--dist-max` | `3.0` | Descarta puntos a más de 3 m: el error de profundidad crece mucho con la distancia |
| `--alto-max` | `1.0` | Altura máxima de maleza sobre el suelo |
| `--vistas` | `50` | Guarda una imagen de revisión cada 50 cuadros en `salidas/vistas/` |

El resultado es un `.npz` con todos los puntos, su clase, su cuadro y la
trayectoria de la cámara.

## El fragmento clave

```python
rt = sl.RuntimeParameters()
rt.measure3D_reference_frame = sl.REFERENCE_FRAME.WORLD   # puntos en el mundo

zed.grab(rt)
zed.retrieve_measure(nube, sl.MEASURE.XYZ)
xyz = nube.get_data()[:, :, :3]          # (alto, ancho, 3) en metros

puntos_maleza = xyz[etiquetas == 1]      # etiquetas = salida del segmentador
```

## Cosas que debes saber

- **Precisión de profundidad:** el error de una cámara estéreo crece más o menos
  con el cuadrado de la distancia. A 1–2 m es muy bueno; a 8–10 m no sirve para
  ubicar plantas. Por eso el límite de 3 m.
- **Distancia mínima:** la ZED 2i no mide bien a menos de ~30 cm.
- **Deriva:** el seguimiento de posición acumula error en recorridos largos.
  Para recorridos de unos cuantos metros funciona bien; para mapas de una
  huerta completa se combina con GPS (RTK idealmente). En la tesis se asume la
  posición conocida y se analiza cómo afecta su error al mapa.
- Los cuadros sin seguimiento confiable (`tracking_ok = False`) se descartan.

Siguiente: [Parte 7. Crear el mapa](07_mapa.md)
