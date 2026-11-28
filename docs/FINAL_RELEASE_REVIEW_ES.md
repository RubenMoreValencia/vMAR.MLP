# vMAR.MLP — Cierre documental y comparación de fuentes

**Fecha de preparación:** 27 de noviembre de 2026.

**Naturaleza:** carpeta candidata para revisión del autor antes de actualizar
el repositorio oficial. No equivale a una publicación remota confirmada.

## 1. Comparación que sí puede acreditarse

Se compararon los cuatro archivos fuente C23 y los cuatro encabezados
públicos de esta distribución contra el paquete entregado anteriormente
`G11R_integracion_vMAR_MLP_2026-11-23.zip`:

| Archivo | Comparación SHA-256 |
| --- | --- |
| `src/mlp.c` | Coincide |
| `src/dynamics.c` | Coincide |
| `src/training.c` | Coincide |
| `src/recovery.c` | Coincide |
| `include/vmar_mlp/mlp.h` | Coincide |
| `include/vmar_mlp/dynamics.h` | Coincide |
| `include/vmar_mlp/training.h` | Coincide |
| `include/vmar_mlp/recovery.h` | Coincide |

Esto significa que **no se modificaron las ecuaciones ni los contratos
C23 recuperados en esos ocho archivos**. `CMakeLists.txt` sí incluye la
extensión aprobada `VMAR_MLP_BUILD_SHARED` para consumidores externos,
la instalación opcional de la biblioteca compartida y el registro
condicional del oráculo de recuperación G1.1-R. Estos son cambios de
construcción y pruebas, no cambios en los ocho archivos matemáticos.

El paquete R `R-package/` procede del ZIP original
`vMAR.MLP.R(1).zip` proporcionado por el investigador, versión 0.1.3.
Su contenido matemático no ha sido reescrito en esta consolidación.

**Límite de la comparación:** no se ha recibido una copia directamente
extraída del último directorio CLion del investigador después de sus
ejecuciones recientes. La coincidencia con la fuente disponible del
23-11-2026 no prueba que no existan cambios locales posteriores.

## 2. Estado comprobado por el autor en macOS

- AppleClang 17 compila `libvmar_mlp.a` y `libvmar_mlp.dylib`.
- CTest: 4/4 pruebas aprobadas.
- Instalación Python nativa `vmar-mlp-native 0.1.2a1`: correcta.
- Ejemplo Python: pérdida inicial 0.5906284874708748;
  pérdida final 0.24104172234277926; 21 puntos de trayectoria.
- Contratos Python: 5/5 pruebas aprobadas.
- R/testthat: 79 pruebas aprobadas.
- R CMD check: 0 errores, 0 advertencias y 0 notas.

Las referencias científicas R–C23 opcionales no se encontraban presentes
en esa compilación (`vMAR`: 0/14). No deben constar como validadas por
esa ejecución. Existen resultados independientes históricos que deben
documentarse y asociarse a los archivos y revisiones pertinentes.

## 3. Decisión de documentación roxygen2

`devtools::document()` informa que **no regenera** `NAMESPACE` ni las ayudas
`vmar_mlp_evaluate_actions.Rd` y `vmar_mlp_temporal_windows.Rd`, porque
se conservan como archivos existentes de mantenimiento manual.

La documentación de estas dos funciones fue examinada: las páginas
presentan los argumentos, retornos y ejemplos, y sus funciones están
exportadas en `NAMESPACE`. Se preservan los archivos y la compatibilidad
con el paquete validado. R CMD check no informó errores ni notas.

Para evitar incertidumbre editorial, se acuerda que **esta versión
conserva el NAMESPACE y esas dos ayudas como documentación manual**.
Una migración posterior a documentación generada por roxygen2 debe
realizarse de forma explícita y comprobando que no cambie la API;
no forma parte de este cierre de publicación.

## 4. Metadatos y límites de publicación

| Campo | Estado |
| --- | --- |
| Identidad/autoria | Rubén Alexander More Valencia |
| C23 | Versión 0.1.2 en CMake |
| R | Versión 0.1.3 en DESCRIPTION |
| Python | Distribución 0.1.2a1 |
| Licencia | MIT; conservar los archivos LICENSE existentes |
| Cita | `CITATION.cff` corresponde a la biblioteca C23 0.1.2 |
| Documentación | README español/inglés, matriz y guías de consumidores |
| Mantenedor R | **Pendiente:** reemplazar `ruben@example.org` por correo autorizado |
| Versión CLion última | **Pendiente:** cotejar con la carpeta de origen real |
| Publicación GitHub | **No ejecutada**, requiere revisión del autor |

No se debe inventar un correo ni elevar silenciosamente la numeración de
una implementación a la versión de otra. El paquete R `0.1.3` puede
seguir distinguiéndose del proyecto C23 `0.1.2`.

## 5. Instrucciones de comprobación final

Con `vMAR/` y `vMAR.MLP/` como carpetas hermanas:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug -DVMAR_MLP_BUILD_SHARED=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

Python:

```sh
python3 -m pip install ./python
export VMAR_MLP_LIBRARY="$(pwd)/build/libvmar_mlp.dylib"
python3 python/examples/complete_consumer.py
python3 -m unittest discover -s python/tests -v
```

En RStudio, dentro de `R-package/`:

```r
devtools::load_all()
devtools::document()
devtools::test()
devtools::check()
```

Solo después de incorporar el correo correcto, comparar con la fuente
CLion vigente y confirmar que no hay diferencias inesperadas, subir
**los contenidos de la carpeta `vMAR.MLP/`** al repositorio propio.
No incluir carpetas `build`, `__pycache__`, `.Rcheck` ni binarios locales.

## 6. Continuidad

No agregar más mecanismos a `vMAR` ni `vMAR.MLP` solo por el caso clínico.
El siguiente componente dependiente es `vMAR.MLP.RL`, cuya distribución
C23–R–Python debe reutilizar estos contratos y mantener los resultados
experimentales negativos junto con los positivos.
