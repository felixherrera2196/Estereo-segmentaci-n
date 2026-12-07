# Parte 7. Crear el mapa de cobertura

## La idea

Dividimos el suelo en celdas cuadradas (por ejemplo de 25 × 25 cm). En cada
celda contamos:

- **observados:** puntos de suelo visible que cayeron ahí (suelo + maleza + hojarasca; el tronco no cuenta),
- **maleza:** cuántos de esos puntos eran maleza.

```
cobertura de la celda = maleza / observados
```

Como cada zona aparece en muchos cuadros mientras la cámara avanza, cada celda
junta observaciones de todos ellos. Así, si el modelo se equivoca en un cuadro,
pesa poco en el resultado final.

## Ejecutar

```bash
python scripts/06_crear_mapa.py \
    --puntos salidas/recorrido1_puntos.npz \
    --celda 0.25 \
    --salida salidas/mapa_recorrido1
```

Genera:

- `mapa_recorrido1.png`: mapa de calor con la trayectoria de la cámara en rojo.
- `mapa_recorrido1.csv`: una fila por celda con su centro (x, y), observaciones y % de maleza.
- `mapa_recorrido1.npy`: la matriz de cobertura para analizarla en Python.

`--min-obs 20` deja en blanco las celdas con muy pocas observaciones, porque su
valor no es confiable.

## Probar sin cámara

```bash
python tests/ejemplo_sintetico.py
python scripts/06_crear_mapa.py --puntos salidas/sintetico_puntos.npz --salida salidas/mapa_sintetico
```

![Mapa sintético](img/mapa_sintetico.png)

## Experimentos que puedes hacer (material para la tesis)

Como los puntos ya están guardados, puedes rehacer el mapa sin volver a
segmentar:

- **Tamaño de celda:** compara 10, 25 y 50 cm.
- **Mínimo de observaciones:** ¿cuántas hacen falta para que una celda sea confiable?
- **Validación en campo:** marca cuadrantes de 50 × 50 cm en el suelo, mide a mano su % de maleza (o fotografíalos desde arriba) y compáralos con las celdas del mapa.

## Siguiente nivel

Este mapa usa un conteo simple. En la tesis puedes proponer una fusión
probabilística que tome en cuenta la incertidumbre de la profundidad (los
puntos lejanos pesan menos) y de la posición. Esa sería una de tus
aportaciones.

Siguiente: [Parte 8. ROS 2](08_ros2.md)
