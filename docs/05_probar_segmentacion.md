# Parte 5. Probar la segmentación

Antes de pasar a 3D, revisamos a ojo qué tan bien segmenta.

```bash
python scripts/04_segmentar_imagenes.py \
    --pesos runs/segment/maleza/weights/best.pt \
    --imagenes datos/imagenes/recorrido6 \
    --salida salidas/segmentacion_recorrido6
```

Genera en la carpeta de salida:

- Cada imagen con las clases pintadas: **verde = maleza**, **naranja = hojarasca**, **magenta = tronco/rama**.
- `cobertura.csv`: % de suelo, maleza y hojarasca en cada imagen.

## Cómo funciona por dentro

`estereo_seg/segmentacion.py` convierte la salida de YOLO en un **mapa de
etiquetas**: una imagen del mismo tamaño que la original donde cada píxel vale
0, 1, 2 o 3 según su clase.

- `retina_masks=True` hace que las máscaras salgan del tamaño de la imagen original.
- Si dos máscaras se enciman, gana tronco/rama, luego maleza, luego hojarasca.

Ese mapa de etiquetas es lo que después combinamos con la profundidad.

## Qué revisar

- ¿Confunde hojas del árbol con maleza? → etiqueta más `tronco_rama`.
- ¿Confunde hojarasca verde con maleza? → etiqueta más `hojarasca`.
- ¿Falla en sombra o a pleno sol? → graba más en esas condiciones.

Siguiente: [Parte 6. Ubicar en 3D](06_ubicacion_3d.md)
