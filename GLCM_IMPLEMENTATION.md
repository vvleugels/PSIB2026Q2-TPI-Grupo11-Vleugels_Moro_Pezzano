# Clasificación GLCM

El clasificador trabaja sobre la máscara del método final, dentro de la máscara hepática suministrada, y usa HU y textura local. Hay dos familias:

- **Aditiva** (secciones siguientes, comandos `freeze` / `local-volumes` / `test`): agrega regiones y no elimina ningún píxel del resultado original.
- **Con descarte de componentes** (sección [Ronda 2](#ronda-2-21-pacientes-y-descarte-de-componentes), comandos `freeze-best` / `test-sample`): además puede eliminar componentes enteros del resultado base que un segundo modelo considera falsos positivos. Es la variante que ganó en desarrollo y la evaluada en la prueba de 30 pacientes.

Este documento describe ese estudio, que se corre por consola con `scripts/explore/glcm_classifier.py`. El clasificador que se elige en la GUI y en el flujo final (Otsu + GLCM, con o sin wavelets) es otro modelo, entrenado con `scripts/explore/compare_wavelets.py`: ver [Relación con el clasificador del flujo final](#relación-con-el-clasificador-del-flujo-final).

En ambas, los tumores de referencia menores de 10 mm se ignoran al entrenar y puntuar, nunca se etiquetan como tejido sano. No se filtran las predicciones por diámetro.

## Instalación y pruebas

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python -m unittest discover -s tests -p 'test_glcm*.py' -v
```

En Windows, definir `PYTHONPATH=src` con la sintaxis de su terminal. Los scripts añaden `src` automáticamente y no necesitan esa variable.

## Desarrollo en esta PC

```bash
python scripts/explore/glcm_classifier.py manifest --run-id glcm_dev
python scripts/explore/glcm_classifier.py audit --run-id glcm_dev
python scripts/explore/plot_glcm_audit.py --run-id glcm_dev
python scripts/explore/glcm_classifier.py develop --run-id glcm_dev --workers 2
python scripts/explore/glcm_classifier.py local-volumes --run-id glcm_dev
python scripts/explore/glcm_classifier.py freeze --run-id glcm_dev
```

El manifiesto usa los pacientes de desarrollo listados en la sección `development` de `data/Selected_database/dataset.json`: desde la ronda 2 son 21 (20 con tumor y el 105 como control; ver `data/Selected_database/README.md`). La corrida `glcm_20261203_v2` descrita más abajo usó los nueve anteriores: 3, 9, 57, 76, 94, 99, 101, 105 y 117. `--data-dir` permite otra ubicación con los mismos pacientes. Cada lesión elegible aporta sus cortes inicial, central y final al piloto, además de cortes distribuidos y controles sin lesiones elegibles. Los pacientes con solo tumores pequeños siguen aportando hígado sano; esos tumores no aportan objetivos de entrenamiento.

El diámetro es el máximo Feret axial entre centros de vóxeles, en mm, medido sobre lesiones 3D de conectividad 26. Una lesión exactamente de 10 mm está incluida, al igual que sus cortes extremos estrechos.

`develop` compara intensidad, energía e intensidad+GLCM con separación por paciente. El conjunto de parámetros está fijado en el script: ventanas de 7/11/15 mm, dos valores de regularización, siete umbrales y cuatro limpiezas. El escalador y el modelo se ajustan exclusivamente con los pacientes de entrenamiento de cada fold. Los resultados locales se usan para seleccionar parámetros: no son una estimación independiente final.

Las cachés validan fuente, cortes, configuración de extracción, método base y versión del código. Un cambio invalida la caché. Para cambiar el manifiesto, crear otra corrida. Las ventanas sin pares suficientes se abstienen; se conserva el resultado base. Los mapas de pares se calculan en lotes para limitar la memoria.

`local-volumes` vuelve a entrenar excluyendo a cada paciente evaluado y procesa todos sus cortes hepáticos. `--cases 3 9` permite comprobar un subconjunto; un informe de un subconjunto no representa la cohorte completa. Este paso puede tardar considerablemente más que el piloto.

`freeze` selecciona la mejor configuración de intensidad+GLCM, priorizando las que aumentan tanto Dice como cobertura. Si ninguna pasa ambos criterios, exporta un candidato explícitamente marcado como no satisfactorio en desarrollo, sin afirmar una mejora. Puede compararse otra familia con `--feature-set intensity` o `--feature-set energy` usando corridas separadas. No sobrescribe un bundle congelado.

## Evaluación en la otra PC

Solo para bundles de la familia aditiva (`freeze`): la evaluación verifica que se conserve todo el resultado base, por lo que falla con un bundle de `freeze-best` que descarta componentes. Para esos, usar `test-sample` (ronda 2).

Copiar el repositorio con estos cambios y `results/glcm_classifier/glcm_dev/bundle.json` a la otra PC; instalar sus dependencias y ejecutar:

```bash
python scripts/explore/glcm_classifier.py test \
  --bundle /ruta/bundle.json \
  --data-dir /ruta/Task03_Liver \
  --output /ruta/resultados_glcm_test
```

La carpeta de prueba debe contener pacientes diferentes. Si se incluye cualquier ID de desarrollo, el comando falla; puede limitarse explícitamente con `--cases ID1 ID2`. No se entrena ni se ajustan umbrales durante `test`. Reanudar el mismo comando omite pacientes ya completados, validando la identidad del bundle y las fuentes. No reutilizar esa carpeta para un modelo o cohorte distintos.

## Resultados y criterio de éxito

- `manifest.json`, `lesions.csv`: datos, geometría, tamaño de lesiones y folds.
- `audit_per_slice.csv`, `audit_coverage.csv`: pérdidas de cobertura por etapa.
- `develop_summary.csv`, `develop_best_per_feature_set.csv`: comparación local.
- `bundle.json`: parámetros numéricos del escalador/modelo, configuración completa, IDs, versiones y hash de integridad; no utiliza pickle.
- `local_volumes/intensity_glcm/` o la carpeta de test: métricas por paciente/lesión, máscaras NIfTI y NPZ en RAS canónico, overlays y `report.md`/`summary.json`.

El éxito exige aumentar **ambas** medias por paciente: cobertura de tumores elegibles y Dice. Recall es indefinido y se excluye de su media cuando no hay tumor elegible; Dice vale 1 si ambas máscaras evaluables están vacías y 0 si solo la predicción contiene píxeles. Se muestran separadamente pacientes con tumores elegibles, solo pequeños y sin tumores.

Las predicciones sobre vóxeles de referencia ignorados no puntúan; las predicciones sobre tejido sano siguen siendo falsos positivos, cualquiera sea su tamaño. Se informa volumen falso positivo, componentes falsos positivos, lesiones tocadas y lesiones con al menos 50% de cobertura. Componentes de predicción conectados con cualquier lesión elegible no se cuentan como componentes totalmente falsos, pero su exceso de volumen sigue penalizando Dice y volumen falso positivo. El informe incluye intervalos bootstrap pareados por paciente cuando hay al menos dos pacientes válidos; una mejora observada no implica significación ni validación clínica.

Si no se alcanzan ambos objetivos, conservar el método base. No retocar el modelo con los resultados de prueba y seguir llamándolos prueba independiente.

## Ejecución local completada (familia aditiva, nueve pacientes)

Corrida `glcm_20261203_v2`: nueve pacientes, 80 lesiones elegibles y 58 lesiones pequeñas ignoradas. Se completaron el piloto, la auditoría, la comparación de características y la evaluación de los nueve volúmenes con modelos que excluyen al paciente evaluado. El modelo seleccionado combina intensidad y GLCM, ventana de 11 mm, C=1, umbral 0.95, apertura de 1 mm y área mínima de 50 mm². Energía sola no agregó regiones con la configuración ganadora de esa familia en el piloto.

| Métrica media por paciente, volúmenes completos | Base | Híbrido |
| --- | ---: | ---: |
| Dice (9 pacientes) | 0.45117 | 0.45287 |
| Cobertura (8 pacientes con lesiones elegibles) | 0.72421 | 0.73103 |
| Volumen falso positivo (ml) | 37.54481 | 37.91242 |

Se alcanza el criterio observado de aumentar ambas medias, pero el cambio es pequeño. El intervalo bootstrap pareado del cambio en Dice es [-0.00239, 0.00810], compatible con ausencia de mejora. No se recuperaron lesiones adicionales por el criterio de cualquier solapamiento: ambos métodos detectaron 78/80; las lesiones con cobertura de al menos 50% aumentaron de 59 a 60. Estos resultados siguen siendo de desarrollo, porque los parámetros se seleccionaron con pacientes locales.

El informe está en `results/glcm_classifier/glcm_20261203_v2/local_volumes/intensity_glcm/report.md`, con intervalos y subgrupos en `summary.json`. El bundle entrenado con los nueve pacientes está en `results/glcm_classifier/glcm_20261203_v2/bundle.json`. Su evaluación independiente no se hizo: la ronda 2 reemplazó a esta variante. Como `results/` no se versiona, estos archivos están solo en la PC donde se corrió.

Validación de implementación (en ese momento): 183 pruebas del repositorio pasaban, incluyendo el flujo sintético completo, exclusión por paciente, umbral de referencia de 10 mm y preservación de detecciones originales. Las máscaras guardadas de los nueve volúmenes también se verificaron para confirmar que preservan todos los vóxeles del método base.

## Ronda 2: 21 pacientes y descarte de componentes

### Por qué

En la corrida de nueve pacientes el Dice estaba limitado por **falsos positivos**, no por tumores no detectados: alrededor de un tercio de los píxeles predichos por el método base caían en tejido sano. Agregar regiones solo puede subir la sensibilidad, así que la variante aditiva no podía mover mucho el Dice. La ronda 2 amplió la base de desarrollo y agregó un modelo que descarta componentes falsos positivos.

### Base de desarrollo

`build-devset` recorre las 131 máscaras de Task03, conserva los casos de `data/Selected_database` con al menos una lesión de 10 mm o más, completa hasta 20 pacientes con tumor con un sorteo estratificado por tercil de volumen tumoral (semilla 2026) y mantiene el caso 105 como control sin tumor. Copia los pares faltantes, actualiza `dataset.json` y escribe `devset.csv`. Detalle de casos en `data/Selected_database/README.md`.

### Variantes

Todas parten del resultado base del método final, corte por corte:

| Variante | Resultado |
| --- | --- |
| `baseline` | El método final sin cambios. |
| `additions` | Base ∪ regiones agregadas por el clasificador de píxeles (familia aditiva). |
| `reject` | Base menos los componentes descartados. |
| `refine` | (Base menos componentes descartados) ∪ regiones agregadas. |

**Modelo de componentes.** Cada componente conexo 2D (conectividad 8) del resultado base se describe con 14 características: área (log mm²), media y desvío de HU, HU media relativa a la mediana hepática del corte, distancia media al borde hepático y fracción sobre el borde, excentricidad, solidez, contraste/homogeneidad/energía/correlación/entropía GLCM medias dentro del componente y **soporte 3D** (fracción del componente que se superpone con el resultado base de los cortes z−1 y z+1). Se entrena con el mismo `LinearModel` (regresión logística regularizada): etiqueta 1 si al menos 50 % de sus píxeles es tumor, 0 si menos de 10 %; los intermedios o los que caen sobre lesiones chicas ignoradas no entrenan. Un componente se descarta si P(conservar) < `reject_threshold`. Si un fold no tiene ambas clases, no se descarta nada.

**Conjunto de características nuevo** para el clasificador de píxeles: `intensity_rel_glcm`, con HU y media local relativas a la mediana hepática del corte, más GLCM.

### Desarrollo (`dev2`)

```bash
python scripts/explore/glcm_classifier.py build-devset
python scripts/explore/glcm_classifier.py manifest --run-id dev2
python scripts/explore/glcm_classifier.py audit --run-id dev2
python scripts/explore/glcm_classifier.py develop --run-id dev2 --workers 4
python scripts/explore/glcm_classifier.py freeze-best --run-id dev2
python scripts/explore/glcm_classifier.py test-sample --run-id dev2 --workers 4
```

Separación por paciente sobre los 21 (cortes piloto: hasta 20 con tumor y 8 de control por paciente). Grilla: ventanas de 7 y 11 mm; C ∈ {0.1, 1}; umbrales 0.6–0.98; cuatro limpiezas; C del modelo de componentes ∈ {0.1, 1}; `reject_threshold` ∈ {0.1, …, 0.5}. Mejor configuración de cada variante (media por paciente, 21 pacientes):

| Variante | Dice | Sensibilidad | Precisión |
| --- | ---: | ---: | ---: |
| baseline | 0.403 | 0.644 | 0.391 |
| additions (`intensity_rel_glcm`, 11 mm, umbral 0.8) | 0.412 | 0.691 | 0.370 |
| reject (11 mm, C 1, umbral de descarte 0.5) | **0.559** | 0.583 | 0.661 |
| refine | 0.559 | 0.602 | 0.607 |

`freeze-best` congela automáticamente la fila de mayor Dice medio de `develop_summary.csv`: ganó `reject` por muy poco sobre `refine`. Reentrena con los 21 pacientes y guarda `results/glcm_classifier/dev2/frozen_bundle.json` (variante, selección, IDs, configuración de características y modelos). El umbral de descarte elegido (0.5) está en el borde de la grilla; no se amplió después de ver la prueba para no contaminarla.

### Prueba independiente (`test-sample`)

- 30 pacientes de Task03 sorteados (semilla 2026) excluyendo los 21 de desarrollo; 26 tienen tumor.
- Volumen completo: todos los cortes con hígado de referencia, máscara hepática de referencia como ROI, sin posprocesado 3D. Modelo congelado; no se ajusta nada.
- Métricas por paciente, base contra variante congelada, con prueba de Wilcoxon pareada:
  - **Dice 3D**: píxeles sumados sobre todo el volumen.
  - **Dice 3D acotado**: lesiones de 10 mm o más; las chicas se ignoran.
  - **Dice 2D**, comparable con el informe: solo cortes con al menos 20 píxeles de tumor (misma regla que `select_slices_2d.py`), con píxeles sumados por paciente como en `run_segmentation.py`, y también como promedio por corte.

Medias sobre los 26 pacientes con tumor:

| Métrica | Base | Descarte | Mejoran / empeoran | p (Wilcoxon) |
| --- | ---: | ---: | ---: | ---: |
| Dice 3D | 0.302 | 0.419 | 23 / 3 | < 0.0001 |
| Dice 3D acotado (≥ 10 mm) | 0.301 | 0.420 | 23 / 3 | < 0.0001 |
| Dice 2D, cortes con tumor, píxeles sumados por paciente | 0.434 | 0.513 | 22 / 4 | 0.0001 |
| Dice 2D, promedio por corte con tumor | 0.407 | 0.439 | 16 / 10 | 0.094 |
| Sensibilidad | 0.610 | 0.529 | 0 / 21 | 0.0001 |
| Precisión | 0.281 | 0.455 | 26 / 0 | < 0.0001 |

El Dice 2D es más alto que el 3D porque excluye los cortes sin tumor, donde el método base acumula falsos positivos; por la misma razón la mejora es menor. El promedio por corte da el mismo peso a los cortes con poco tumor (por ejemplo, los extremos de cada lesión), donde probablemente el descarte elimina más a menudo componentes verdaderos (caso 4: 0.816 → 0.570; no verificado corte a corte): con esa métrica la mejora no es significativa. El descarte cambia sensibilidad por precisión: 7.9 % de los píxeles descartados eran tumor. Los pacientes donde el método base casi no detecta el tumor (20, 39, 67, 86) no pueden mejorar, porque esta variante no agrega regiones. Resultados en `results/glcm_classifier/dev2/test/` (`test_per_case.csv`, `test_summary.csv`, `test_manifest.json`).

### Reproducibilidad

Después de `dev2` se integraron en el mismo script la selección de cortes por lesión, el tope de 12 000 muestras por paciente, los desplazamientos GLCM en mm y la huella de caché que incluye el código. Una corrida nueva recalcula todas las cachés y puede no reproducir exactamente estos números; los resultados guardados de `dev2` siguen siendo los de referencia.

El 21 de diciembre de 2026 las funciones GLCM pasaron a `src/psib/core/glcm_features.py` y las de componentes a `src/psib/core/component_classifier.py`, sin cambiar los cálculos; los imports anteriores siguen funcionando. La huella del código cambió, así que las cachés de `dev2` se recalculan si se vuelve a correr.

Validación de implementación: 199 pruebas del repositorio pasan.

## Relación con el clasificador del flujo final

| | Estudio GLCM (`dev2`, variante `reject`) | Flujo final (`glcm`, `glcm_wavelets`) |
| --- | --- | --- |
| Script | `glcm_classifier.py` | `compare_wavelets.py` |
| Acción | Descarta componentes de Otsu | Descarta componentes de Otsu |
| Características | 14, con soporte 3D (cortes vecinos) | 13 sin soporte 3D; con wavelets, 19 |
| Tumores < 10 mm | Se ignoran al entrenar y puntuar | También se ignoran en la comparación; las métricas del flujo final sí los cuentan |
| Evaluación | 30 pacientes no vistos, volumen completo: Dice 3D 0.302 → 0.419 | 21 pacientes, dejando uno afuera, cortes seleccionados: 0.370 → 0.494 (GLCM) y 0.510 (con wavelets) |
| Uso en la GUI | No | Sí |

Los dos resultados no se pueden comparar entre sí: cambian los pacientes, los cortes y la forma de medir. Detalle del segundo en [documentation.md](documentation.md) y [README.md](README.md).
