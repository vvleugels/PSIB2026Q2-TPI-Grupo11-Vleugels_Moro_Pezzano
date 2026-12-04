# Clasificación GLCM aditiva

El clasificador agrega regiones a la máscara del método final; no elimina ningún píxel del resultado original. Usa HU y textura local dentro de la máscara hepática suministrada. Los tumores de referencia menores de 10 mm se ignoran al entrenar y puntuar, nunca se etiquetan como tejido sano. No se filtran las predicciones por diámetro.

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

El manifiesto usa los nueve pacientes activos de `data/Selected_database`: 3, 9, 57, 76, 94, 99, 101, 105 y 117. `--data-dir` permite otra ubicación con los mismos pacientes. Cada lesión elegible aporta sus cortes inicial, central y final al piloto, además de cortes distribuidos y controles sin lesiones elegibles. Los pacientes con solo tumores pequeños siguen aportando hígado sano; esos tumores no aportan objetivos de entrenamiento.

El diámetro es el máximo Feret axial entre centros de vóxeles, en mm, medido sobre lesiones 3D de conectividad 26. Una lesión exactamente de 10 mm está incluida, al igual que sus cortes extremos estrechos.

`develop` compara intensidad, energía e intensidad+GLCM con separación por paciente. El conjunto de parámetros está fijado en el script: ventanas de 7/11/15 mm, dos valores de regularización, siete umbrales y cuatro limpiezas. El escalador y el modelo se ajustan exclusivamente con los pacientes de entrenamiento de cada fold. Los resultados locales se usan para seleccionar parámetros: no son una estimación independiente final.

Las cachés validan fuente, cortes, configuración de extracción, método base y versión del código. Un cambio invalida la caché. Para cambiar el manifiesto, crear otra corrida. Las ventanas sin pares suficientes se abstienen; se conserva el resultado base. Los mapas de pares se calculan en lotes para limitar la memoria.

`local-volumes` vuelve a entrenar excluyendo a cada paciente evaluado y procesa todos sus cortes hepáticos. `--cases 3 9` permite comprobar un subconjunto; un informe de un subconjunto no representa la cohorte completa. Este paso puede tardar considerablemente más que el piloto.

`freeze` selecciona la mejor configuración de intensidad+GLCM, priorizando las que aumentan tanto Dice como cobertura. Si ninguna pasa ambos criterios, exporta un candidato explícitamente marcado como no satisfactorio en desarrollo, sin afirmar una mejora. Puede compararse otra familia con `--feature-set intensity` o `--feature-set energy` usando corridas separadas. No sobrescribe un bundle congelado.

## Evaluación en la otra PC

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

## Ejecución local completada

Corrida `glcm_20261203_v2`: nueve pacientes, 80 lesiones elegibles y 58 lesiones pequeñas ignoradas. Se completaron el piloto, la auditoría, la comparación de características y la evaluación de los nueve volúmenes con modelos que excluyen al paciente evaluado. El modelo seleccionado combina intensidad y GLCM, ventana de 11 mm, C=1, umbral 0.95, apertura de 1 mm y área mínima de 50 mm². Energía sola no agregó regiones con la configuración ganadora de esa familia en el piloto.

| Métrica media por paciente, volúmenes completos | Base | Híbrido |
| --- | ---: | ---: |
| Dice (9 pacientes) | 0.45117 | 0.45287 |
| Cobertura (8 pacientes con lesiones elegibles) | 0.72421 | 0.73103 |
| Volumen falso positivo (ml) | 37.54481 | 37.91242 |

Se alcanza el criterio observado de aumentar ambas medias, pero el cambio es pequeño. El intervalo bootstrap pareado del cambio en Dice es [-0.00239, 0.00810], compatible con ausencia de mejora. No se recuperaron lesiones adicionales por el criterio de cualquier solapamiento: ambos métodos detectaron 78/80; las lesiones con cobertura de al menos 50% aumentaron de 59 a 60. Estos resultados siguen siendo de desarrollo, porque los parámetros se seleccionaron con pacientes locales.

El informe está en `results/glcm_classifier/glcm_20261203_v2/local_volumes/intensity_glcm/report.md`, con intervalos y subgrupos en `summary.json`. El bundle entrenado con los nueve pacientes está en `results/glcm_classifier/glcm_20261203_v2/bundle.json`. Usar ese archivo con el comando `test` anterior en la otra PC. Esa evaluación independiente está pendiente. El flujo base sigue disponible; el clasificador se ejecuta explícitamente mediante estos comandos.

Validación de implementación: 183 pruebas del repositorio pasan, incluyendo el flujo sintético completo, exclusión por paciente, umbral de referencia de 10 mm y preservación de detecciones originales. Las máscaras guardadas de los nueve volúmenes también se verificaron para confirmar que preservan todos los vóxeles del método base.
