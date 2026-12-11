#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/.."
lite_dir="$repo_dir/lite"

cd "$repo_dir"

rm -rf "$lite_dir/_output"
rm -rf "$lite_dir/.cache"
rm -rf "$lite_dir/.jupyterlite.doit.db"


mkdir -p "$lite_dir/content/examples"
cp "$repo_dir/examples/getting_started.ipynb" "$lite_dir/content/getting_started.ipynb"
cp "$repo_dir/examples/heat_equation.ipynb" "$lite_dir/content/examples/heat_equation.ipynb"
cp "$repo_dir/examples/convolution.ipynb" "$lite_dir/content/examples/convolution.ipynb"
cp "$repo_dir/examples/hydrogen_atom.ipynb" "$lite_dir/content/examples/hydrogen_atom.ipynb"
cp "$repo_dir/examples/inverse.ipynb" "$lite_dir/content/examples/inverse.ipynb"
cp "$repo_dir/examples/min_max.ipynb" "$lite_dir/content/examples/min_max.ipynb"
cp "$repo_dir/examples/picture_compression.ipynb" "$lite_dir/content/examples/picture_compression.ipynb"
cp "$repo_dir/examples/findus_catus.jpg" "$lite_dir/content/examples/findus_catus.jpg"
cp "$repo_dir/examples/quantum_fourier_transform.ipynb" "$lite_dir/content/examples/quantum_fourier_transform.ipynb"

mkdir -p "$lite_dir/content/binary_tensors"
cp "$repo_dir/binary_tensors/convolution.ipynb" "$lite_dir/content/binary_tensors/convolution.ipynb"
cp "$repo_dir/binary_tensors/comparison.ipynb" "$lite_dir/content/binary_tensors/comparison.ipynb"
cp "$repo_dir/binary_tensors/linear_functions.ipynb" "$lite_dir/content/binary_tensors/linear_functions.ipynb"
cp "$repo_dir/binary_tensors/modulo_functions.ipynb" "$lite_dir/content/binary_tensors/modulo_functions.ipynb"
cp "$repo_dir/binary_tensors/range_functions.ipynb" "$lite_dir/content/binary_tensors/range_functions.ipynb"
cp "$repo_dir/binary_tensors/reordering.ipynb" "$lite_dir/content/binary_tensors/reordering.ipynb"
cp "$repo_dir/binary_tensors/slicing.ipynb" "$lite_dir/content/binary_tensors/slicing.ipynb"
cp "$repo_dir/binary_tensors/wavelet.ipynb" "$lite_dir/content/binary_tensors/wavelet.ipynb"

python -m pip wheel --no-deps --wheel-dir "$lite_dir/wheels" "$repo_dir"
rm -rf "$repo_dir/build"
cd "$lite_dir"
jupyter lite build \
    --base-url "${JUPYTERLITE_BASE_URL:-/}" \
    --contents content \
    --output-dir _output
rm -rf "$lite_dir/wheels"
