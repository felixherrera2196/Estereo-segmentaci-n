"""Parte 4. Entrena YOLO11-seg con el dataset exportado de Roboflow.

Uso:
    python scripts/03_entrenar.py --data datos/dataset/data.yaml

Los resultados quedan en runs/segment/<nombre>/ ; el mejor modelo es
runs/segment/<nombre>/weights/best.pt
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="data.yaml de Roboflow")
    ap.add_argument("--modelo", default="yolo11s-seg.pt",
                    help="yolo11n-seg.pt (rápido) ... yolo11m-seg.pt (más preciso)")
    ap.add_argument("--epocas", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--nombre", default="maleza")
    args = ap.parse_args()

    modelo = YOLO(args.modelo)
    modelo.train(data=args.data, epochs=args.epocas, imgsz=args.imgsz,
                 batch=args.batch, name=args.nombre, patience=30)

    metricas = modelo.val()
    print("mAP50 de máscara:", metricas.seg.map50)
    print("mAP50-95 de máscara:", metricas.seg.map)


if __name__ == "__main__":
    main()
