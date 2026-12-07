# Parte 3. Grabar recorridos (SVO2)

Grabamos en **SVO2**, el formato de Stereolabs. Guarda las dos imágenes y la
IMU, así que después puedes calcular profundidad, posición y segmentación en tu
laptop **sin la cámara conectada**, todas las veces que quieras. En campo
grabarás así y procesarás en el laboratorio.

## 3.1 Archivo de esta parte

### Archivo `scripts/grabar_svo.py`

- **Opción A (clonaste el repositorio):** ya existe. Verifica con `ls scripts/grabar_svo.py`.
- **Opción B (desde cero):** crea el archivo (`code scripts/grabar_svo.py` o `nano scripts/grabar_svo.py`), pega el código y guarda.

<details>
<summary>Ver el código completo de <code>scripts/grabar_svo.py</code></summary>

```python
"""Parte 3. Graba un recorrido con la ZED 2i en formato SVO2.

Uso:
    python scripts/grabar_svo.py --salida datos/svo/recorrido1.svo2

Presiona Ctrl+C para terminar la grabación.
El SVO2 guarda imagen estéreo + IMU, así que después puedes calcular
profundidad y posición sin tener la cámara conectada.
"""
import argparse
import os
import signal

import pyzed.sl as sl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", required=True, help="Archivo .svo2 de salida")
    ap.add_argument("--resolucion", default="HD720", help="HD720, HD1080, HD2K")
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)

    init = sl.InitParameters()
    init.camera_resolution = getattr(sl.RESOLUTION, args.resolucion)
    init.camera_fps = args.fps
    init.depth_mode = sl.DEPTH_MODE.NONE  # no hace falta calcular profundidad al grabar

    zed = sl.Camera()
    err = zed.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        raise SystemExit(f"No se pudo abrir la ZED: {err}")

    rec = sl.RecordingParameters(args.salida, sl.SVO_COMPRESSION_MODE.H264)
    err = zed.enable_recording(rec)
    if err != sl.ERROR_CODE.SUCCESS:
        zed.close()
        raise SystemExit(f"No se pudo iniciar la grabación: {err}")

    detener = {"si": False}
    signal.signal(signal.SIGINT, lambda *_: detener.update(si=True))

    print(f"Grabando en {args.salida} ... (Ctrl+C para terminar)")
    cuadros = 0
    while not detener["si"]:
        if zed.grab() == sl.ERROR_CODE.SUCCESS:
            cuadros += 1
            if cuadros % (args.fps * 5) == 0:
                print(f"  {cuadros} cuadros (~{cuadros / args.fps:.0f} s)")

    zed.disable_recording()
    zed.close()
    print(f"Listo: {cuadros} cuadros guardados.")


if __name__ == "__main__":
    main()
```

</details>

## 3.2 Preparar la escena del laboratorio

Vamos a hacer un mapa de dónde están unas sillas, igual que después harás un
mapa de dónde está la maleza.

1. Acomoda **4 a 6 sillas** (o mochilas en el piso) en un área de unos 3 × 4 m.
2. Marca con cinta adhesiva en el piso el **punto de inicio** de la cámara.
3. Con una cinta métrica, mide la posición de cada silla desde ese punto:
   **x** hacia adelante, **y** hacia la izquierda (negativo = a la derecha).
4. Mide la **altura de la cámara** sobre el piso como la vas a sostener (por ejemplo 1.0 m).

| Silla | x medida (m) | y medida (m) |
|---|---|---|
| 1 | | |
| 2 | | |
| 3 | | |
| 4 | | |

## 3.3 Grabar

```bash
mkdir -p datos/svo
python scripts/grabar_svo.py --salida datos/svo/lab1.svo2
```

- Párate en el punto de inicio, mirando hacia adelante (eje x).
- Deja la cámara **quieta 2 segundos** antes de moverte.
- Inclínala hacia el piso y camina **despacio** entre o junto a las sillas.
- Presiona **Ctrl+C** para terminar.

✅ **Debe imprimir** cada 5 segundos cuántos cuadros lleva y, al final, `Listo: N cuadros guardados.`

## 3.4 Verificar la grabación

¿Existe el archivo y cuánto pesa?

```bash
ls -lh datos/svo/
```

¿Cuántos cuadros tiene?

```bash
python -c "import pyzed.sl as sl; i = sl.InitParameters(); i.set_from_svo_file('datos/svo/lab1.svo2'); z = sl.Camera(); print(z.open(i)); print('cuadros:', z.get_svo_number_of_frames()); z.close()"
```

✅ **Debe imprimir** `SUCCESS` y un número de cuadros cercano a *segundos grabados × 15*.

Reprodúcelo con la segmentación y el seguimiento, sin la cámara:

```bash
python scripts/segmentar_en_vivo.py --svo datos/svo/lab1.svo2 --tracking
```

✅ Deben verse las sillas pintadas y la posición de la cámara avanzando como
caminaste. Si la posición final se parece a lo que recorriste, la grabación sirve.

## 3.5 Consejos para grabar (también en campo)

- Siempre **arranca quieto** unos segundos.
- **Sin giros bruscos**: el movimiento rápido difumina la imagen y confunde el seguimiento.
- Anota en una libreta qué es cada grabación (lugar, hora, condiciones de luz).
- Graba varias veces la misma escena: te servirá para medir qué tan repetible es el mapa.

Siguiente: [Parte 4. Ubicar en 3D](04_ubicar_3d.md)
