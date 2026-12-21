# PSIB 2026 Q2 — TPI — Grupo 11

Segmentación y cuantificación de lesiones hepáticas en cortes axiales de TC.
Integrantes: Vleugels, Moro y Pezzano.

La solución principal aplica una ventana HU, suavizado gaussiano, Otsu y
morfología dentro de una **máscara hepática de referencia**. La selección de
cortes también utiliza anotaciones. De forma opcional, un clasificador con
texturas GLCM y wavelets descarta después las regiones que considera falsos
positivos. No es un detector autónomo sobre TC sin
máscara, ni una validación clínica.

El código separa el **flujo final** (el método elegido, con su análisis 2D y 3D)
del **laboratorio** (filtros, umbrales, detectores, presets y barridos que se
probaron). La GUI tiene un modo para cada uno.

## Datos y alcance

Se utiliza **Medical Segmentation Decathlon, Task03 Liver**, con 131 casos
etiquetados. Hay dos carpetas de trabajo:

| Carpeta | Casos | Uso |
| --- | ---: | --- |
| `data/Task03_Liver` | 131 | Base completa. |
| `data/Selected_database` | 21 | Subconjunto de desarrollo (20 con tumor y el 105 como control). Es la carpeta de `config.yaml`. |

Los parámetros de Otsu se ajustaron con diez pacientes (3, 9, 45, 57, 76, 94, 99,
101, 105 y 117) y el clasificador con los 21 de `Selected_database`. Como ambos
están dentro de los 131, un resultado sobre la base completa no es una evaluación
independiente. Este repositorio no incluye resultados de corridas.

Fuente: [Medical Segmentation Decathlon](https://medicaldecathlon.com/).
Referencia: Antonelli et al., *A large annotated medical image dataset for the
development and evaluation of segmentation algorithms*,
[arXiv:1902.09063](https://arxiv.org/abs/1902.09063).
Los metadatos de origen conservados por el proyecto indican CC-BY-SA 4.0;
conservar la atribución y los avisos originales del dataset.

Los volúmenes no se distribuyen en este repositorio. Colocar los pares así (la
misma estructura vale para `data/Selected_database/`):

```text
data/Task03_Liver/
  imagesTr/liver_0.nii.gz
  labelsTr/liver_0.nii.gz
  ...
```

Los identificadores no tienen que ser consecutivos. También se admiten pares
`volume-N.nii[.gz]` y `segmentation-N.nii[.gz]` dentro de la carpeta configurada.
Las etiquetas son 0=fondo, 1=hígado y 2=tumor. Se requieren imágenes y máscaras
alineadas; las imágenes sin anotación de `imagesTs` no son entradas de este flujo.

## Instalación y ejecución

Usar Python 3.12 de 64 bits. Ejecutar los comandos desde la raíz del proyecto.

### Windows

Instalar Python 3.12 con el lanzador `py` y abrir `PSIB.bat`. Crea `.venv`,
comprueba dependencias y abre la GUI. La instalación inicial requiere internet.
Para trabajar por consola:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip check
python scripts/gui.py
```

### Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
./liver_tumor.sh
```

La GUI requiere Tk y una sesión gráfica. En Ubuntu/Debian, instalar el paquete
Tk correspondiente al Python utilizado (por ejemplo, `python3-tk`). El lanzador
Linux utiliza el entorno `.venv` creado en este directorio. No copiar entornos
virtuales entre equipos o sistemas.

## Configuración final

`config.yaml` usa `data/Selected_database` y pide hasta cinco cortes por paciente,
con semilla 2026 y separación mínima de 10 mm. **Tal como está, pide 131 casos
(`selection.n_cases`) y esa carpeta tiene 21, así que `run_tpi.py` sin opciones
termina con un error.** Para correrlo por consola: usar `--all`, bajar `n_cases` a
21 o menos, o cambiar `data_dir` a `data/Task03_Liver`. La GUI no tiene ese
problema, porque ajusta la cantidad a los casos de la carpeta.

La selección estratificada busca cortes con tumor mayor, mediano, pequeño, percentil 75 y
uno sin tumor. Si no puede completar
los roles, informa la limitación y puede producir menos cortes.

El método principal usa ventana centro 30/ancho 150 HU, gaussiano σ=1 píxel,
sin CLAHE, contraste 1, Otsu, apertura y cierre con disco de radio 2 píxeles,
relleno de huecos y área mínima de 50 píxeles.

Para IDs concretos, agregar `selection.case_ids: [3, 9]`: esta lista prevalece
sobre `n_cases`.

**Sin selección (volúmenes completos).** `python scripts/final/run_tpi.py --all`
(o `selection.scope: all` en la configuración) aplica el método a todos los casos
de `data_dir` y a todos sus cortes con hígado de referencia, ignorando `n_cases`,
`case_ids` y `slices_per_case`. Los cortes sin hígado se omiten porque el método
solo segmenta dentro de la máscara hepática. El Dice por caso suma los píxeles de
todos esos cortes (Dice 3D sobre los cortes con hígado); `summary_tumor_slices.csv`
repite la cuenta solo con los cortes con al menos `min_tumor_pixels` de tumor, la
misma regla de la selección 2D. No se guardan figuras ni máscaras por corte. La
lista de cortes va a `selected_all_liver_slices.csv`, así que la selección 2D
habitual (`selected_cases_slices.csv`) no se pisa. En la GUI equivale al botón
**Usar base de datos entera**, que además pasa a `data/Task03_Liver`.

`config.yaml` contiene solo el flujo final. Lo exploratorio (CLAHE, operadores
de bordes, detectores, umbral global/estadístico) está en
`config/explore/lab.yaml`, que empieza con `extends: ../../config.yaml`: hereda
todo y agrega o reemplaza solo lo que define. Los presets del laboratorio están
en `config/explore/presets/`. Un YAML con `extends` puede elegirse como
configuración del flujo final siempre que no active un detector.

Puede copiarse el archivo completo a `config.local.yaml`, ignorado por Git.
Ese archivo **reemplaza** la configuración base; no la combina. Las rutas
relativas se resuelven respecto del YAML seleccionado. Los comandos que admiten
`--config` permiten elegir otro archivo; un `config.local.yaml` a su lado también
lo reemplaza. Las salidas se escriben bajo `output_dir` (por defecto `results/`).

## Clasificador opcional: Otsu + GLCM + wavelets

Otsu y el clasificador se aplican uno después del otro: Otsu marca regiones
candidatas y una regresión logística conserva o descarta cada región completa.
Usa intensidad, forma, textura GLCM y, en la variante con wavelets, energía de
detalle Haar en dos escalas y tres orientaciones. No agrega regiones nuevas.

**Usar el modelo incluido.** `config/explore/mejor Dice.yaml` trae el modelo
entrenado (`mejor Dice.model.json`). En la GUI: **Flujo final → Método → Usar
otra configuración…**. Por consola:

```bash
python scripts/final/run_tpi.py --all --config "config/explore/mejor Dice.yaml"
```

Es un modelo provisorio, entrenado con la comparación rápida sobre los 21
pacientes de `data/Selected_database`. Al evaluarlo sobre esos mismos pacientes
el resultado es optimista, porque el modelo ya los vio.

**Comparar y entrenar.** En la GUI, **Laboratorio → Método de clasificación →
Comparar Dice y entrenar modelos**, en modo **Rápida** (hasta 8 cortes por caso)
o **Completa** (más cortes). Por consola:

```bash
python scripts/explore/compare_wavelets.py --quick
```

Los tres métodos se evalúan sobre los mismos cortes, y cada paciente con un modelo
entrenado sin sus datos. Las tablas y los modelos quedan en
`results/wavelet_comparison/`. Resultado de la comparación rápida (21 de diciembre
de 2026, 21 pacientes):

| Método | Dice medio por paciente |
| --- | ---: |
| Otsu | 0,370 |
| Otsu + GLCM | 0,494 |
| Otsu + GLCM + wavelets | 0,510 |

La mejora sobre Otsu es significativa (Wilcoxon, p = 0,006); la que aportan las
wavelets sobre GLCM no lo es (p = 0,68). Son cortes seleccionados, en su mayoría
con tumor, y se ignoran los tumores menores de 10 mm: estos valores no son comparables con un Dice de volúmenes completos.
Falta la corrida sobre los 131 pacientes.

**Guardar otra configuración.** Al guardar el YAML desde el Laboratorio, el modelo
se copia a su lado como `<nombre>.model.json`; para compartirlo hay que llevar los
dos archivos. Si se cambia un parámetro que modifica la máscara de Otsu (ventana,
suavizado, morfología, área mínima…), el modelo se rechaza y hay que repetir la
comparación.

El clasificador se aplica en la corrida 2D y en la segmentación 3D. Los
experimentos de compresión y reconstrucción usan siempre Otsu solo.

## Uso de la GUI

Al abrir la interfaz se elige entre dos modos; los botones de arriba permiten
pasar de uno a otro en cualquier momento. Las explicaciones de cada pantalla están
en los íconos «i».

**Flujo final del TPI.** Pasos fijos, con **◀ Anterior / Siguiente ▶**:

1. **Casos**: cantidad de casos y cortes por caso, semilla, o casos marcados a
   mano; la muestra sale de `data/Selected_database`. **Generar selección ahora**
   permite revisarla antes de ejecutar. **Usar base de datos entera** pasa a los
   131 casos de `data/Task03_Liver` con todos sus cortes con hígado; si después se
   cambia la cantidad o se marcan casos, vuelve a la muestra.
2. **Método**: el método elegido, de solo lectura, leído del archivo de
   configuración (por defecto `config.yaml`). Para usar otro, **Usar otra
   configuración…**; las configuraciones con detectores experimentales se
   rechazan.
3. **Ejecutar**: resumen de lo que se va a correr, **▶ Ejecutar el flujo 2D** y
   el registro en vivo.
4. **Resultados 2D**: tabla por caso con fila de media, tumores medianos
   (10–20 mm) y grandes (≥ 20 mm) cubiertos (**Calcular por tamaño**), figuras
   y tablas de la corrida.
5. **Análisis 3D**: **Medir la referencia 3D** y **Segmentar en 3D** (con
   procesos en paralelo), tablas por caso y superficies.
6. **Extras**: texturas GLCM, compresión y reconstrucción simulada.

Además del clasificador integrado, hay un estudio GLCM por consola con su propio
flujo de desarrollo, congelado y evaluación por paciente. Puede agregar regiones al resultado del método
final o descartar componentes que considera falsos positivos; la variante con
descarte fue la elegida y se evaluó en 30 pacientes no vistos. Ver
[GLCM_IMPLEMENTATION.md](GLCM_IMPLEMENTATION.md) para comandos, resultados y reglas
de exclusión de tumores de referencia menores de 10 mm.

**Laboratorio de imágenes.** Se elige un caso y un corte; arriba aparece la
**tira de etapas** (original, ventana, suavizado, realce, bordes, umbral,
morfología y resultado). Al hacer clic en una etapa se agranda y a la
izquierda quedan solo sus parámetros; cada cambio recalcula únicamente esa
etapa y las siguientes. El mouse sobre la imagen muestra las HU y el valor de
la etapa.

- **Método de clasificación**: Otsu, Otsu + GLCM u Otsu + GLCM + wavelets, y la
  comparación que entrena los modelos (ver la sección del clasificador). No se
  combina con un detector experimental.
- **Umbral** también permite activar un detector experimental (histéresis,
  watershed, crecimiento/contorno/graph cut local o híbrido).
- **Configuración de partida y presets**: el método final, los presets
  históricos (`default` es un nombre histórico, no el Otsu final), los presets
  locales o cualquier YAML.
- **Comparar A/B**: fija la variante actual como A, y la tira y la etapa elegida
  se muestran lado a lado con la nueva (B), junto con la lista de parámetros
  que cambiaron.
- **Herramientas**: lanzan cada script de `scripts/explore/` con los parámetros
  actuales: corrida 2D con barrido, detectores, segmentación local,
  comparación de filtros y de métodos (Wilcoxon + Holm), evaluación por lesión,
  Bland–Altman, texturas, inventario del dataset y exportación de la tira.
- **Guardar como configuración…** escribe un YAML nuevo (con `extends`). El
  flujo final no cambia hasta que ese archivo se elige en su paso **Método**.

Solo se ejecuta una tarea a la vez; **Cancelar** (barra inferior) la detiene.
Los archivos temporales de la interfaz quedan en `.psib_gui/`.

## Flujo reproducible por consola

Con el entorno activado:

```bash
# Contextualización: inventario de una muestra de hasta 15 casos y figuras.
python scripts/explore/explore_dataset.py
# Segmentación principal: todos los casos de data_dir y sus cortes con hígado.
python scripts/final/run_tpi.py --all
# Selección 2D que usan los comandos siguientes. Requiere n_cases <= casos de data_dir.
python scripts/final/select_slices_2d.py
# Mejoramiento: imágenes antes/después y comparación de filtros.
python scripts/explore/preprocess_selected.py
python scripts/explore/compare_filters.py
# Geometría y texturas GLCM sobre regiones de referencia.
python scripts/final/extract_features.py
python scripts/explore/plot_features.py
# Comparación adicional de cuantización.
python scripts/final/extract_features.py --levels 8 16 32
# Compresión/descompresión y reconstrucción simulada.
python scripts/final/run_compression.py
python scripts/final/run_reconstruction.py
```

Cada corrida de segmentación tiene un ID, impreso al finalizar y usado como
nombre de carpeta en `results/segmentation/`. Para los comandos siguientes,
reemplazar `ID_CORRIDA` por ese valor:

```bash
python scripts/final/analyze_lesion_sizes_2d.py --run-id ID_CORRIDA
python scripts/explore/evaluate_lesions.py --run-id ID_CORRIDA --configuration-id cfg_000
python scripts/explore/analyze_agreement.py --lesion-matches results/segmentation/ID_CORRIDA/lesion_eval/lesion_matches.csv
```

`analyze_lesion_sizes_2d.py` agrega la cobertura de tumores medianos y grandes
que muestra la tabla por caso. La evaluación por lesión produce métricas por
lesión y paciente; el análisis de acuerdo
incluye correlaciones y Bland–Altman. Para comparar dos configuraciones dentro
de una misma corrida, usar `scripts/explore/compare_methods.py --run-id
ID_CORRIDA --compare cfg_000,cfg_001`, siempre que ambos IDs existan en
`configurations.csv`. `scripts/explore/run_segmentation_lab.py --config
config/explore/lab.yaml --run-id ID_NUEVO --sweep` genera un barrido básico de
configuraciones; debe existir la selección. Las comparaciones usan Wilcoxon
pareado y corrección de Holm. No implican validación independiente.

`scripts/final/run_segmentation.py` ejecuta solo el método final. Los
detectores experimentales se corren desde el laboratorio:
`run_segmentation_lab.py` para el 2D y `scripts/explore/run_with_detector.py`
(`compression`, `reconstruction` o `morphology3d`) para el resto. Las rutas
viejas (`scripts/run_tpi.py`, etc.) siguen funcionando como atajos.

La reconstrucción simula proyecciones de cortes ya reconstruidos: no utiliza
sinogramas adquiridos por un tomógrafo. La compresión compara el control de
8 bits con PNG, Huffman, RLE y DCT tipo JPEG. No incluye un decodificador de
archivos JPEG clínicos ni una evaluación de adquisición real.

La [guía técnica](documentation.md) explica cada script, las salidas y las
extensiones 3D. No se incluyen resultados precalculados, datos, informe ni
presentación en este repositorio.

## Verificación

```bash
python scripts/check_requirements.py
python -m pip check
python -m unittest discover -s tests -v
```

Los tests usan datos sintéticos temporales y no requieren descargar el dataset.
Los barridos de investigación y las
auditorías históricas no forman parte del árbol final; el historial Git se conserva.

Verificación actual (21 de diciembre de 2026, Windows): 199 tests aprobados,
incluidos los de las wavelets y el clasificador. La configuración `mejor Dice.yaml`
se corrió con `run_tpi.py` en cuatro pacientes y se abrió en la GUI. No se corrió
todavía sobre los 131 pacientes.

Verificación de la versión 2 (2 de diciembre de 2026, Windows): 169 tests
aprobados (incluidos los de la GUI sin pantalla y el que impide que el flujo
final importe código del laboratorio). La corrida principal del informe (30
casos, semilla 3408) se repitió desde cero con el código nuevo: misma selección
de 150 cortes, mismas máscaras y métricas (Dice 0,430 en los 26 casos con
tumor; 49/67 grandes y 18/33 medianos cubiertos; Dice 3D 0,314; diferencia
máxima por caso en 3D de 3·10⁻¹⁴). Tiempos medidos: segmentación 3D de un
volumen de ~40 s a 4–7 s (y casos en paralelo: 30 volúmenes en 2,7 min con 4
procesos), compresión de ~4,3 s a 1,1 s por corte, lectura de una máscara de
~11 s a ~1 s. La GUI se probó abriendo ambos modos, recorriendo un caso en el
laboratorio, la comparación A/B, un detector y una herramienta.

Verificación anterior (5 de noviembre de 2026): 134 tests aprobados;
selección sintética de 131 pacientes y 655 cortes; corrida real reducida de tres
cortes del caso 94; inicio de GUI y carga de seis presets; ayuda de 16 comandos,
dependencias y sintaxis del lanzador Linux verificadas. Se utilizó un entorno
Python 3.12 existente, sin copiarlo a la entrega. La instalación desde cero y la
ejecución nativa en Windows no se verificaron. Los resultados de estas pruebas
fueron temporales y no se incluyen.
