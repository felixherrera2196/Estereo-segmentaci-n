"""Segmentación de maleza con cámara estéreo ZED 2i y mapeo de cobertura."""

# Códigos de clase usados en todo el proyecto.
# 0 = suelo (todo lo que no se etiqueta se considera suelo / fondo)
SUELO = 0
MALEZA = 1
HOJARASCA = 2
TRONCO_RAMA = 3

NOMBRES_CLASE = {
    SUELO: "suelo",
    MALEZA: "maleza",
    HOJARASCA: "hojarasca",
    TRONCO_RAMA: "tronco_rama",
}

# Colores BGR para dibujar cada clase sobre la imagen
COLORES_BGR = {
    MALEZA: (0, 255, 0),         # verde
    HOJARASCA: (0, 165, 255),    # naranja
    TRONCO_RAMA: (255, 0, 255),  # magenta
}
