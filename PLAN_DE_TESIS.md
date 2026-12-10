# Plan de tesis doctoral

**Sistema de percepción con cámara estéreo para el mapeo de la cobertura de maleza bajo la copa en huertas de naranjo**

Felix Alejandro Herrera Atilano · Diciembre de 2026 · Documento de trabajo para revisión con el asesor

---

## 1. Resumen

Se propone desarrollar y validar un sistema de visión, montado en un robot terrestre, que detecte la maleza en la banda bajo la copa de los naranjos y genere un **mapa de cobertura de maleza** (porcentaje de maleza por celda del terreno). El sistema combina segmentación con aprendizaje profundo y la profundidad de una cámara estéreo ZED 2i, y se ejecuta en una tarjeta embebida NVIDIA Jetson Thor.

La tesis se organiza en **cuatro artículos** que forman una cadena:

1. **Los datos:** dataset público de imágenes RGB-D de maleza bajo la copa (artículo de datos).
2. **Ver la maleza:** comparación de modelos de segmentación con ese dataset.
3. **Ubicarla:** sistema de mapeo validado contra mediciones en campo.
4. **Actuar sobre ella:** estimación del ahorro de herbicida con aspersión selectiva guiada por el mapa.

El alcance es el **sistema de visión**. La construcción y el control del robot no forman parte de la tesis; se asume que la posición del robot en el campo es conocida.

## 2. Problema y justificación

- **Importancia regional.** Tamaulipas es el segundo estado del país en superficie sembrada de naranja, después de Veracruz [1].
- **Daño de la maleza.** La maleza compite con los cítricos por nutrientes, agua y luz, y en árboles jóvenes frena su crecimiento y los hace más susceptibles a plagas y enfermedades [2, 3]. Las enredaderas pueden crecer en las zonas de sombra y subir a la copa [3].
- **Dónde se controla.** La banda bajo la copa es la zona que se mantiene limpia. La maleza reaparece ahí en manchones irregulares, pero hoy se trata toda la banda por igual.
- **Contexto regulatorio.** En México, el glifosato ha estado sujeto a decretos para sustituirlo gradualmente (2020 y 2023), y la prohibición se pospuso en 2024 por falta de sustitutos viables [4]. Esto refuerza el interés en tecnologías que reduzcan la cantidad de herbicida aplicada.
- **Por qué un robot terrestre y no un dron.** Desde arriba, la copa del árbol tapa el suelo donde crece la maleza. Desde el suelo, la cámara ve directamente bajo la copa. Además, la plataforma terrestre permite en el futuro montar actuadores (aspersión puntual, láser) y sensores de suelo.

## 3. Estado del arte (revisión preliminar)

| Línea | Qué existe | Lo que falta |
|---|---|---|
| Maleza en huertos frutales desde el suelo | Detección, seguimiento y estimación de densidad de maleza en manzano con cámara lateral (YOLOv7-CBAM + DeepSORT) [5] | No genera un mapa georreferenciado; no es en cítricos |
| Datasets de maleza en frutales | CampanetaWeed: imágenes multiespectrales aéreas (dron) de un huerto en Valencia, España [6] | No hay dataset terrestre RGB-D bajo la copa en cítricos |
| Mapeo de densidad de maleza | Mapas con satélite, dron y sensores en tractores; la detección funciona, pero el mapeo de densidad sigue siendo un reto [7] | Poca validación cuantitativa del mapa contra verdad de campo |
| Error de posición en mapas de maleza | El error de GPS afecta mucho la estimación del área de manchones pequeños [8] | Falta analizar cómo se combina con el error de profundidad |
| Segmentación con poco etiquetado | Segmentación sin etiquetas de cultivo y maleza con modelos fundacionales [9] | Aplicación a huertas de cítricos |

**Brecha:** en esta revisión preliminar no se encontraron trabajos de mapeo terrestre de la cobertura de maleza bajo la copa de cítricos con cámara estéreo, validado contra mediciones en campo. Antes de cada artículo se hará una búsqueda formal en Scopus y Web of Science para confirmarlo.

## 4. Pregunta de investigación e hipótesis

**Pregunta:** ¿Es posible generar, con una cámara estéreo montada en un robot terrestre, un mapa confiable de la cobertura de maleza bajo la copa del naranjo, y cuánto herbicida podría ahorrarse al usarlo para aspersión selectiva?

**Hipótesis:**

1. Un modelo de segmentación entrenado con imágenes terrestres de la huerta distingue la maleza del suelo, la hojarasca y las ramas del naranjo con exactitud suficiente para estimar su cobertura.
2. Fusionar las observaciones de varios cuadros en una rejilla del terreno produce mapas más cercanos a la medición en campo que usar cuadros individuales.
3. La aspersión selectiva guiada por el mapa reduce de forma significativa el herbicida aplicado respecto a la aspersión de toda la banda, con una proporción baja de maleza sin tratar.

## 5. Objetivos

**General:** desarrollar y validar un sistema de percepción con cámara estéreo que genere mapas de cobertura de maleza bajo la copa de huertas de naranjo, y estimar su potencial de ahorro de herbicida.

**Específicos:**

1. Construir un dataset terrestre RGB-D de maleza bajo la copa en huertas de naranjo de Tamaulipas, en distintas temporadas y condiciones de luz.
2. Comparar modelos de segmentación y evaluar el efecto de la iluminación y la distancia en su desempeño.
3. Desarrollar el método de proyección 3D y fusión en rejilla para generar el mapa de cobertura.
4. Validar el mapa contra mediciones de campo y analizar su sensibilidad al tamaño de celda, a la distancia y al error de posición.
5. Implementar el sistema en tiempo real en la Jetson Thor.
6. Estimar, mediante simulación, el ahorro de herbicida y la maleza no tratada con aspersión selectiva.

## 6. Alcance

**Incluye:** captura de datos, etiquetado, entrenamiento y evaluación de modelos, proyección 3D, mapa de cobertura, validación en campo, implementación embebida y simulación de aspersión.

**No incluye:** diseño o construcción del robot, navegación y control, construcción del aspersor, identificación de especies de maleza.

**Definición de maleza:** toda vegetación que no sea naranjo dentro de la banda bajo la copa. Las clases a segmentar son: maleza, suelo, hojarasca y tronco/rama.

**Supuesto:** la posición del robot en el campo es conocida (GPS/odometría de la plataforma).

## 7. Plataforma y herramientas

| Elemento | Detalle |
|---|---|
| Robot | Plataforma terrestre de la escuela, 40 × 60 cm, con GPS |
| Cámara | Stereolabs ZED 2i (RGB estéreo, profundidad e IMU) |
| Cómputo embebido | NVIDIA Jetson Thor (T5000) |
| Desarrollo | Laptop con GPU RTX 4060, Ubuntu 24.04, ZED SDK 5.5.1 |
| Software | Python, OpenCV, Ultralytics YOLO26 (segmentación), ROS 2, Roboflow para etiquetado |

## 8. Metodología

```
ZED 2i ──► segmentación por píxel ──► puntos 3D de la maleza ──► filtro (altura sobre el suelo, distancia)
                                              │
                         posición del robot ──┘
                                              ▼
                             rejilla del terreno (fusión de cuadros)
                                              ▼
                             mapa de cobertura de maleza (% por celda)
                                              ▼
                             simulación de aspersión selectiva
```

1. **Captura:** grabaciones SVO2 con la ZED 2i desde el suelo, a la altura que tendrá en el robot, recorriendo hileras completas. Se procesan después en el laboratorio.
2. **Etiquetado:** segmentación por píxel con las 4 clases. La división en entrenamiento, validación y prueba se hace por hilera y fecha, no al azar.
3. **Segmentación:** comparación de segmentación por instancias (YOLO26-seg) y semántica (YOLO26-sem, SegFormer).
4. **Mapeo:** cada píxel de maleza se convierte en un punto 3D con la profundidad de la ZED, se transforma a coordenadas del campo con la posición del robot y se acumula en una rejilla. Se comparan una fusión por conteo simple y una ponderada por la incertidumbre de la profundidad.
5. **Validación:** cuadrantes de 50 × 50 cm marcados en campo, con su cobertura de maleza medida a mano o con foto cenital, comparados contra las celdas del mapa.
6. **Embebido:** exportación del modelo a TensorRT y medición de cuadros por segundo en la Jetson Thor.
7. **Aspersión simulada:** sobre los mapas, se simula un aspersor por secciones que solo rocía las celdas con maleza, usando la dosis y el costo reales que reporte el productor.

## 9. Artículos

Los artículos 1 y 2 salen del mismo trabajo pero son de tipo distinto: el 1 es un **artículo de datos**, que solo describe el dataset y cómo se obtuvo; el 2 es un **artículo de investigación** que usa ese dataset para responder una pregunta y lo cita. Por eso no se enciman.

### Artículo 1. Dataset (artículo de datos)

*Dataset RGB-D terrestre de maleza bajo la copa en huertas de naranjo de Tamaulipas*

- **Contenido:** cómo se capturaron las imágenes (equipo, altura y ángulo de la cámara, huertas, fechas, condiciones de luz), protocolo de etiquetado, clases, número de imágenes por clase y condición, formato de los archivos (imagen, profundidad, posición, etiquetas) y dónde se descargan.
- **Datos:** al menos 2 huertas de Tamaulipas, 2 temporadas (lluvias y secas), sol y sombra; unas 1000 imágenes etiquetadas por píxel con su profundidad y posición.
- **Análisis:** mínimo; solo estadísticas descriptivas del dataset, como lo pide este tipo de revista.
- **Aportación:** primer dataset terrestre RGB-D bajo la copa de cítricos, de acceso público.
- **Revista objetivo:** *Data in Brief* (contempla enviarse junto con un artículo de investigación; revisar sus instrucciones para autores).

### Artículo 2. Comparación de segmentadores

*Segmentación de maleza bajo la copa del naranjo: comparación de modelos y efecto de la iluminación*

- **Pregunta:** ¿qué tan bien segmentan los modelos actuales la maleza bajo la copa, y cómo les afectan la luz y la distancia?
- **Métodos:** segmentación por instancias (YOLO26-seg) contra semántica (YOLO26-sem, SegFormer), con división de datos por hilera y fecha.
- **Métricas:** IoU de la clase maleza, mIoU, resultados por condición de luz (sol contra sombra) y por distancia, velocidad (fps).
- **Aportación:** primer benchmark de segmentación de maleza bajo la copa de cítricos y análisis de cómo la iluminación afecta el desempeño.
- **Revista objetivo:** *Smart Agricultural Technology* o *Computers and Electronics in Agriculture*.

### Artículo 3. Sistema de mapeo

*Mapeo de la cobertura de maleza bajo la copa del naranjo mediante visión estéreo embebida*

- **Pregunta:** ¿qué tan exacto es el mapa de cobertura que genera el sistema?
- **Métodos:** proyección 3D, filtros por altura y distancia, fusión por conteo contra fusión ponderada por incertidumbre.
- **Validación:** cuadrantes medidos en campo.
- **Métricas:** error en el porcentaje de cobertura por celda, error de ubicación, sensibilidad al tamaño de celda, a la distancia máxima y al error de posición (con ruido añadido), fps en la Jetson Thor.
- **Aportación:** método de fusión, validación con verdad de campo, análisis de sensibilidad y funcionamiento embebido en tiempo real.
- **Revista objetivo:** *Computers and Electronics in Agriculture* o *Precision Agriculture*.

### Artículo 4. Ahorro de herbicida

*Estimación del ahorro de herbicida con aspersión selectiva guiada por mapas de maleza en naranjo*

- **Pregunta:** ¿cuánto herbicida se ahorra respecto a rociar toda la banda, y cuánta maleza queda sin tratar?
- **Métodos:** simulador de aspersor por secciones sobre los mapas del artículo 3; se varían el umbral de cobertura, el ancho de sección y la velocidad.
- **Métricas:** porcentaje de área rociada, litros y costo por hectárea, porcentaje de maleza no tratada (contra verdad de campo), curva de ahorro contra maleza omitida.
- **Aportación:** cuantifica el beneficio agronómico y económico del mapa y da recomendaciones de diseño para un aspersor selectivo.
- **Revista objetivo:** *Precision Agriculture*, *Crop Protection* o *Smart Agricultural Technology*.

Los cuatro artículos se encadenan: el dataset del 1 se usa para comparar modelos en el 2, el mejor modelo del 2 genera los mapas del 3, y esos mapas alimentan la simulación del 4.

## 10. Cronograma (24 meses)

| Meses | Actividad | Producto |
|---|---|---|
| 1–3 | Acceso a huertas, protocolo de captura, prueba piloto | Viabilidad confirmada |
| 2–8 | Capturas en 2 temporadas, etiquetado, entrenamiento de modelos | Dataset y benchmark |
| 8–10 | Redacción y envío del artículo de datos | **Artículo 1** |
| 8–11 | Redacción y envío de la comparación de segmentadores | **Artículo 2** |
| 9–14 | Mapeo, fusión, campañas de validación con cuadrantes | Mapas validados |
| 14–18 | Implementación en Jetson Thor, análisis de sensibilidad, redacción | **Artículo 3** |
| 16–22 | Datos de aplicación del productor, simulador de aspersión, redacción | **Artículo 4** |
| 22–24 | Redacción de la tesis y defensa | Tesis |

## 11. Datos que se recogen desde la primera salida

Para no repetir visitas a campo, cada salida registra:

- Grabaciones de **hileras completas**, de principio a fin.
- Altura de la cámara, hora, condiciones de luz y estado de la maleza (días desde el último control).
- **Ancho real de la banda** bajo la copa en varios árboles.
- Cuadrantes de validación con su posición y su cobertura de maleza, anotando también presencia o ausencia de maleza a resolución fina.
- Datos de aplicación del productor: producto, dosis por hectárea, ancho de banda rociado, tipo de aspersor y costo por aplicación.

## 12. Riesgos y mitigación

| Riesgo | Mitigación |
|---|---|
| Acceso a huertas | Asegurar acceso por escrito en el mes 1 (UAT o productores de la zona citrícola) |
| Condiciones de luz bajo la copa (sol y sombra) | Capturas en varias horas y condiciones; reportarlo como variable de estudio |
| Error de profundidad a distancia | Limitar la distancia útil (2–3 m) y medir el efecto en el artículo 3 |
| Error de posición del robot | Análisis de sensibilidad con ruido añadido; uso de GPS RTK si está disponible |
| Temporada sin maleza suficiente | Capturar en lluvias o semanas después del último control |
| Retraso en la captura de datos | Los artículos 1 a 3 son el núcleo; el artículo 4 usa los mismos datos sin campo adicional |

## 13. Alternativa evaluada: sorgo con polocote

Se evaluó detectar polocote (*Helianthus annuus*) en sorgo, la principal maleza de este cultivo en el norte de Tamaulipas, cuyo periodo crítico de competencia dura 6.5 semanas después de la emergencia [10]. Se descartó como cultivo principal porque:

- En los campos observados de la región, la separación entre surcos es menor de 40 cm, menos que el ancho del robot (40 cm), aunque la referencia regional es de 80 cm [11].
- La ventana útil para tomar datos es corta (unas 6 semanas por ciclo) y depende del temporal.
- Desde arriba, un dron puede ver el sorgo en esas primeras semanas, lo que debilita la justificación del robot terrestre.

## 14. Avance actual

- Tutorial de uso de la ZED 2i en Ubuntu con Python (detección con YOLO y ubicación 3D, seguimiento de posición, grabación SVO): [Tutorial-ZED2i](https://github.com/felixherrera2196/Tutorial-ZED2i).
- Prueba de concepto en laboratorio en este repositorio: segmentación con YOLO26-seg, ubicación 3D de cada objeto con la ZED 2i y mapa en vivo visto desde arriba, usando sillas en lugar de maleza. El sistema completo funciona; se identificó el efecto del error de profundidad a distancia y de los huecos del objeto en la forma de las manchas del mapa.

## Referencias

1. SIAP. *Panorama de la frontera agrícola, Tamaulipas, 2023*. https://www.gob.mx/cms/uploads/attachment/file/873726/Panorama_FA_2023_TAMPS.pdf
2. UC IPM. *Citrus Pest Management Guidelines: Integrated Weed Management*. https://ipm.ucanr.edu/agriculture/citrus/integrated-weed-management/
3. UF/IFAS. *Weed management in Florida citrus* (CG013). https://edis.ifas.ufl.edu/publication/CG013
4. Vilaboa-Arróniz, J., Aguilar-Ávila, J., & Martínez-González, E. G. (2025). Glyphosate in the media: the battle for public information. https://revistas.chapingo.mx/ctasci/article/download/1323/r.ctasci.2025.05.04/5088
5. YOLOv7-CBAM and DeepSORT with pixel grid analysis for real-time weed localization and intra-row density estimation in apple orchards. *Computers and Electronics in Agriculture*. https://pure.psu.edu/en/publications/yolov7-cbam-and-deepsort-with-pixel-grid-analysis-for-real-time-w/
6. Dataset for weed detection in fruit orchards (CampanetaWeed). *Data in Brief* (2025). https://pmc.ncbi.nlm.nih.gov/articles/PMC12681797/
7. Estudio sobre mapeo de densidad de maleza (introducción con revisión de métodos). https://www.proquest.com/docview/2479944023
8. Accuracy of a Global Positioning System (GPS) for weed mapping. *Weed Technology*. https://resolve.cambridge.org/core/journals/weed-technology/article/abs/accuracy-of-a-global-positioning-system-gps-for-weed-mapping/C231275C114D0F05D7CBCF2FECDC936D
9. Chong, Y. L., Nunes, L., Magistri, F., Zhong, X., Behley, J., & Stachniss, C. (2025). Zero-Shot Semantic Segmentation for Robots in Agriculture. https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/chong2025iros.pdf
10. Rosales-Robles, E., Sánchez-de la Cruz, R., et al. Período crítico de competencia del polocote (*Helianthus annuus* L.) en sorgo para grano. https://studylib.es/doc/5575722/per%C3%ADodo-cr%C3%ADtico-de-competencia-del-polocote
11. Sorgo en doble hilera versus surco sencillo en el noreste de México. https://dialnet.unirioja.es/descarga/articulo/5536559.pdf
