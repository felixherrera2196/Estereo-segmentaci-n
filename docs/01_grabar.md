# Parte 1. Grabar recorridos con la ZED 2i

Grabamos en **SVO2**, el formato de Stereolabs. Guarda las dos imágenes (izquierda
y derecha) y la IMU. Con eso, después puedes calcular profundidad y posición en
tu computadora **sin la cámara conectada**, todas las veces que quieras.

## Opción A: con ZED Explorer (sin código)

1. Abre ZED Explorer.
2. Elige resolución **HD720** y **15 fps** (suficiente y los archivos pesan menos).
3. Presiona el botón de grabar (REC) y luego detenlo.

## Opción B: con el script

```bash
python scripts/01_grabar_svo.py --salida datos/svo/recorrido1.svo2
```

Ctrl+C para terminar.

## Cómo grabar bien

- **Altura:** pon la cámara a la altura que tendría en el robot (por ejemplo 50–70 cm) y **mide esa altura**: la necesitas en la Parte 6.
- **Ángulo:** inclínala hacia abajo, de forma que el suelo ocupe la mayor parte de la imagen.
- **Arranque quieto:** deja la cámara inmóvil unos 2 segundos al empezar. El seguimiento de posición usa ese momento para inicializarse.
- **Movimiento suave:** camina despacio y sin giros bruscos. Los movimientos rápidos difuminan la imagen y confunden el seguimiento.
- **Variedad:** graba varios recorridos, en distintas hileras, horas del día (sol y sombra) y días. Anota cuál es cuál.

## Sin huerta todavía

Puedes practicar todo el tutorial con un jardín, un camellón o un terreno con
hierba. El código es el mismo; después solo cambias el dataset.

Siguiente: [Parte 2. Extraer imágenes](02_extraer_imagenes.md)
