# Empieza aquí: modo laboratorio (sin maleza y sin entrenar)

Antes de ir a campo, practica todo el sistema en el laboratorio con objetos
comunes. Solo necesitas **tu laptop y la ZED 2i**.

Usamos el modelo **YOLO11-seg preentrenado en COCO**, que ya reconoce 80 tipos
de objetos: personas, sillas, laptops, mochilas, botellas, plantas en maceta,
etc. No hay que etiquetar ni entrenar nada: se descarga solo la primera vez.

El flujo es exactamente el mismo que tendrá la tesis; solo cambia qué se
segmenta:

| Laboratorio | Tesis |
|---|---|
| Sillas (o mochilas, plantas en maceta) | Maleza |
| Piso del laboratorio | Suelo de la huerta |
| Mapa de dónde están las sillas | Mapa de dónde hay maleza |
| Posiciones medidas con cinta | Cuadrantes medidos en campo |

## Paso 1. Instalar

Sigue la [Parte 0](00_instalacion.md). Para el modo laboratorio basta con el
ZED SDK, `pyzed` y `pip install -r requirements.txt`.

## Paso 2. Segmentación y distancia en vivo

```bash
python scripts/00_prueba_en_vivo.py
```

Se abre una ventana con cada objeto pintado de un color y un texto como:

```
silla 2.13 m  (x=2.08 y=0.35 z=-0.42)
```

- **distancia**: qué tan lejos está el objeto de la cámara (mediana de la profundidad de sus píxeles).
- **x**: hacia adelante, **y**: hacia la izquierda, **z**: hacia arriba (negativo = más abajo que la cámara). Todo en metros y respecto a la cámara.

Teclas: `q` para salir, `g` para guardar una captura en `salidas/capturas/`.

### Mini experimento: ¿qué tan precisa es la distancia?

1. Pon una silla a 1, 2, 3, 4 y 5 m de la cámara, medidos con cinta.
2. Anota la distancia que reporta la ZED en cada caso.
3. Haz una tabla real contra medido.

Vas a ver que el error crece con la distancia. Es la razón por la que en el
mapa solo usamos puntos a menos de 3–4 m, y es un resultado que puedes
reportar en la tesis para tu propia cámara.

## Paso 3. Mapa de sillas del laboratorio

### 3.1 Preparar la escena

1. Acomoda 4 a 6 sillas (o mochilas en el piso) en un área de unos 3 × 4 m.
2. Marca en el piso el punto de inicio de la cámara.
3. Con cinta, mide la posición de cada silla respecto a ese punto:
   **x** = hacia adelante, **y** = hacia la izquierda. Anótalas.
4. Mide la altura de la cámara sobre el piso cuando la sostengas (por ejemplo 1.0 m).

### 3.2 Grabar

```bash
python scripts/01_grabar_svo.py --salida datos/svo/lab1.svo2
```

- Deja la cámara quieta unos 2 segundos al empezar, en el punto de inicio y mirando hacia adelante.
- Camina despacio en línea recta (o rodeando las sillas), con la cámara inclinada hacia el piso.
- Ctrl+C para terminar.

### 3.3 Segmentar y ubicar en 3D

```bash
python scripts/05_ubicar_3d.py \
    --svo datos/svo/lab1.svo2 \
    --pesos yolo11n-seg.pt \
    --objetivo chair \
    --altura-camara 1.0 \
    --alto-max 1.2 \
    --dist-max 4 \
    --salida salidas/lab1_puntos.npz
```

- `--objetivo chair` le dice al programa que la clase de interés es "silla".
  Usa el nombre en inglés de COCO: `chair`, `backpack`, `potted plant`, `bottle`...
  Puedes poner varias separadas por coma: `--objetivo "chair,backpack"`.
- `--alto-max 1.2`: una silla mide hasta ~1 m, así que dejamos pasar puntos hasta 1.2 m sobre el piso.
- Revisa las imágenes en `salidas/vistas/` para ver qué detectó.

### 3.4 Crear el mapa

```bash
python scripts/06_crear_mapa.py \
    --puntos salidas/lab1_puntos.npz \
    --celda 0.2 \
    --salida salidas/mapa_lab1
```

Abre `salidas/mapa_lab1.png`: deberías ver manchas donde están las sillas y la
trayectoria de la cámara en rojo. (Los archivos dicen "maleza" porque es la
clase de interés del proyecto; aquí significa "silla".)

### 3.5 Validar

Compara el centro de cada mancha del mapa con las posiciones que mediste con
cinta. La diferencia es el **error de ubicación** de tu sistema. Es la misma
validación que harás en campo con cuadrantes.

Prueba también qué pasa si:

- caminas más rápido,
- cambias `--celda` (0.1, 0.2, 0.5),
- cambias `--dist-max` (2, 4, 6).

## Consejos

- **Sillas mejor que personas:** el mapa supone que los objetos no se mueven.
  Una persona caminando deja un "rastro" en el mapa.
- **Plantas en maceta** (`potted plant`) son lo más parecido a la maleza, si hay en tu edificio.
- El seguimiento de posición necesita textura: evita apuntar solo a una pared lisa.
- Si las detecciones parpadean, baja `--conf` en el paso 2 o usa un modelo más grande (`yolo11s-seg.pt`).

## Paso 4 (opcional). En ROS 2

```bash
python3 ros2/nodo_mapa_maleza.py --ros-args \
    -p pesos:=yolo11n-seg.pt -p objetivo:=chair \
    -p altura_camara:=1.0 -p alto_max:=1.2 -p dist_max:=4.0
```

Ver [Parte 8](08_ros2.md) para RViz2.

## Cuando pases a maleza

Todo lo anterior se queda igual. Solo cambias:

1. Entrenas tu propio modelo con imágenes de campo ([Partes 2 a 5](02_extraer_imagenes.md)).
2. Usas `--pesos runs/segment/maleza/weights/best.pt` y **quitas** `--objetivo`.
3. Ajustas `--altura-camara` y `--alto-max` a la altura de la cámara en el robot y de la maleza.
