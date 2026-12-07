# Parte 4. Entrenar YOLO11-seg

Es igual que entrenar detección; solo cambia el modelo base (`-seg`).

```bash
python scripts/03_entrenar.py --data datos/dataset/data.yaml
```

Opciones útiles:

| Opción | Valor por defecto | Para qué |
|---|---|---|
| `--modelo` | `yolo11s-seg.pt` | `n` es más rápido, `m` más preciso |
| `--imgsz` | `1024` | Tamaño de entrada. Más grande ve mejor plantas chicas |
| `--batch` | `8` | Bájalo a 4 si te quedas sin memoria de GPU |
| `--epocas` | `100` | Se detiene antes si deja de mejorar (paciencia 30) |

El mejor modelo queda en `runs/segment/maleza/weights/best.pt`.

## Qué métricas mirar

Ultralytics reporta dos grupos: `Box` (cajas) y `Mask` (máscaras).
**La que importa es la de máscara**: `mAP50(M)` y `mAP50-95(M)`, sobre todo para la clase `maleza`.

Revisa también en `runs/segment/maleza/`:

- `results.png`: las curvas deben bajar (pérdidas) y subir (mAP) sin separarse demasiado entre train y val.
- `val_batch*_pred.jpg`: predicciones sobre imágenes de validación. Míralas: te dicen más que el número.

## Evaluar en el conjunto de prueba

```bash
yolo segment val model=runs/segment/maleza/weights/best.pt data=datos/dataset/data.yaml split=test
```

Ese es el número que reportas, porque son recorridos que el modelo nunca vio.

Siguiente: [Parte 5. Probar la segmentación](05_probar_segmentacion.md)
