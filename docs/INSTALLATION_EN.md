# Distribution installation: CLion, RStudio, Python, Colab

Keep the separately versioned source trees as siblings:

```text
vMAR_Proyecto/
  vMAR/                  # vMAR C23 0.1.16, already distributed
  vMAR.MLP/              # this distribution
    CMakeLists.txt
    R-package/           # vMAR.MLP R 0.1.3
    python/              # native Python consumer
```

## C23 build and contracts (CLion / terminal)

Open `vMAR.MLP` in CLion (not the parent directory), or run:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug -DVMAR_MLP_BUILD_SHARED=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

The 68-coordinate G1.1-R R–C23 parity test is conditional on its
independently generated fixture. `0/14` optional vMAR fixtures is not a
scientific parity pass. The default C23 build does not require R.

To install into a private shared prefix, install **vMAR** first, then
**vMAR.MLP**:

```sh
cmake -S ../vMAR -B build-core-release -DCMAKE_INSTALL_PREFIX="$PWD/prefix" -DVMAR_BUILD_TESTS=OFF
cmake --build build-core-release
cmake --install build-core-release
cmake -S . -B build-mlp-release -DCMAKE_INSTALL_PREFIX="$PWD/prefix"
cmake --build build-mlp-release
cmake --install build-mlp-release
cmake -S examples/external_consumer -B build-consumer -DCMAKE_PREFIX_PATH="$PWD/prefix"
cmake --build build-consumer
ctest --test-dir build-consumer --output-on-failure
```

## RStudio

The original `R-package/` is version 0.1.3, while this C23 project is
version 0.1.2. Install the independently distributed `vMAR.Core` first:

```r
devtools::install("/absolute/path/to/vMAR.Core", upgrade = FALSE)
devtools::install("/absolute/path/to/vMAR.MLP/R-package", upgrade = FALSE)
setwd("/absolute/path/to/vMAR.MLP/R-package")
devtools::load_all()
devtools::document()
devtools::test()
devtools::check()
```

`vMAR.Core`'s C23 counterpart `vMAR` is not an R package; they are separate
implementations. R-generated CSV oracles are used to compare specific
numerical contracts with C23, not to replace C23 computation.

**Publication gate:** the supplied R DESCRIPTION contains the placeholder
maintainer email `ruben@example.org`. The author must replace it with an
authorized real maintainer address before a public package release. The
archive intentionally leaves the original R metadata unchanged.

## Python from source

Build the C23 library with `VMAR_MLP_BUILD_SHARED=ON` as shown above.
From `vMAR.MLP`:

```sh
python3 -m pip install ./python
export VMAR_MLP_LIBRARY="$(pwd)/build/libvmar_mlp.dylib"  # macOS
python3 python/examples/complete_consumer.py
python3 -m unittest discover -s python/tests -v
```

Linux uses `libvmar_mlp.so`; adapt the path for other generators. This
package is an FFI consumer of C23, not a duplicate Python MLP engine.

## Google Colab before GitHub update

Upload both reviewed source ZIPs and extract them under `/content` so that
`/content/vMAR` and `/content/vMAR.MLP` are siblings:

```python
from google.colab import files
files.upload()
```

```python
import zipfile
for filename in ("vMAR_distribucion_GitHub.zip", "vMAR.MLP_distribucion_GitHub.zip"):
    with zipfile.ZipFile("/content/" + filename) as z:
        z.extractall("/content")
```

```python
%pip install /content/vMAR
%pip install /content/vMAR.MLP/python
```

```python
import subprocess
subprocess.run([
    "cmake", "-S", "/content/vMAR.MLP", "-B", "/content/build-vmar-mlp",
    "-DVMAR_MLP_BUILD_SHARED=ON"], check=True)
subprocess.run(["cmake", "--build", "/content/build-vmar-mlp",
                "--target", "vmar_mlp_shared"], check=True)
```

```python
import os
os.environ["VMAR_MLP_LIBRARY"] = "/content/build-vmar-mlp/libvmar_mlp.so"
subprocess.run(["python", "/content/vMAR.MLP/python/examples/complete_consumer.py"], check=True)
subprocess.run(["python", "-m", "unittest", "discover", "-s",
                "/content/vMAR.MLP/python/tests", "-v"], check=True)
```

The runtime must provide CMake and a C23-capable compiler. If Colab resets,
repeat the source/build/install steps. Once GitHub has the approved revision,
the source folders can instead be retrieved from its tagged revisions.
