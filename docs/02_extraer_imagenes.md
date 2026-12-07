# Parte 2. Extraer imágenes para etiquetar

Un SVO de 1 minuto a 15 fps tiene 900 cuadros casi idénticos. Para etiquetar
solo necesitamos algunos: por ejemplo 1 por segundo.

```bash
python scripts/02_extraer_imagenes.py \
    --svo datos/svo/recorrido1.svo2 \
    --salida datos/imagenes/recorrido1 \
    --cada 15
```

Repite para cada recorrido. Cada imagen se llama `<recorrido>_<cuadro>.jpg`,
así siempre sabes de qué grabación viene.

## ¿Cuántas imágenes?

- **Prueba de viabilidad:** 200–300 imágenes.
- **Tesis:** se va creciendo por etapas (500, 1000...) y se reporta cómo mejora el modelo.

## Importante: separa por recorrido, no al azar

Las imágenes de un mismo recorrido se parecen mucho entre sí. Si mezclas al azar
imágenes del mismo recorrido en entrenamiento y prueba, el resultado sale
"inflado" y no refleja lo que pasará en una hilera nueva.

Regla: **todas las imágenes de un recorrido van al mismo conjunto.**
Por ejemplo: recorridos 1–4 para entrenar, 5 para validar, 6 para probar.

Siguiente: [Parte 3. Etiquetar](03_etiquetar.md)
