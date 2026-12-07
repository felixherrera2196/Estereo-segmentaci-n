# Parte 3. Etiquetar en Roboflow

## Crear el proyecto

1. En Roboflow: **New Project** → tipo **Instance Segmentation**.
2. Crea exactamente estas clases (en minúsculas, con guion bajo):
   - `maleza`
   - `hojarasca`
   - `tronco_rama`

El código busca esos nombres. **No** crees una clase `suelo`: todo lo que no
etiquetes se toma como suelo automáticamente.

## Subir imágenes

Sube cada carpeta de recorrido como un **batch** distinto, con el nombre del
recorrido. Así después puedes asignar recorridos completos a train/valid/test.

## Etiquetar

- Usa **polígonos**, no cajas.
- Usa **Smart Polygon**: das un clic sobre la planta y te propone el contorno; solo lo corriges.
- **Maleza:** un polígono por planta, o por manchón si las plantas están pegadas y no se distinguen.
- **Hojarasca:** un polígono por zona de hojas secas.
- **Tronco/rama:** el tronco y las ramas u hojas del árbol que aparezcan en la imagen.
- Si dudas si algo es maleza, decide una regla, escríbela y aplícala siempre igual. La consistencia importa más que la perfección.

## Dividir y exportar

1. Asigna los batches a **Train / Valid / Test** por recorrido (ver Parte 2).
2. **Generate** una versión del dataset. Sin aumentos al principio (los hace YOLO al entrenar).
3. **Export** → formato **YOLOv11** → descarga el zip.
4. Descomprime en `datos/dataset/`. Debe quedar:

```
datos/dataset/
  data.yaml
  train/images  train/labels
  valid/images  valid/labels
  test/images   test/labels
```

En `configs/data_ejemplo.yaml` tienes un ejemplo de cómo debe verse `data.yaml`.
Si las rutas de tu `data.yaml` no funcionan, cámbialas por rutas absolutas.

Siguiente: [Parte 4. Entrenar](04_entrenar.md)
