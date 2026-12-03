#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/.."
lite_dir="$repo_dir/lite"

cd "$repo_dir"

rm -rf "$lite_dir/_output"
rm -rf "$lite_dir/.cache"
rm -rf "$lite_dir/.jupyterlite.doit.db"

mkdir -p "$lite_dir/content/examples"
cp "$repo_dir/examples/heat_equation.ipynb" "$lite_dir/content/examples/heat_equation.ipynb"
cp "$repo_dir/examples/convolution.ipynb" "$lite_dir/content/examples/convolution.ipynb"
cp "$repo_dir/examples/hydrogen_atom.ipynb" "$lite_dir/content/examples/hydrogen_atom.ipynb"
cp "$repo_dir/examples/inverse.ipynb" "$lite_dir/content/examples/inverse.ipynb"
cp "$repo_dir/examples/min_max.ipynb" "$lite_dir/content/examples/min_max.ipynb"
cp "$repo_dir/examples/picture_compression.ipynb" "$lite_dir/content/examples/picture_compression.ipynb"
cp "$repo_dir/examples/quantum_fourier_transform.ipynb" "$lite_dir/content/examples/quantum_fourier_transform.ipynb"
cp "$repo_dir/examples/findus_catus.jpg" "$lite_dir/content/examples/findus_catus.jpg"

#cp "$repo_dir/examples/binary_" "$lite_dir/content/examples/findus_catus.jpg"

python -m pip wheel --no-deps --wheel-dir "$lite_dir/wheels" "$repo_dir"
rm -rf "$repo_dir/build"
cd "$lite_dir"
jupyter lite build \
    --base-url "${JUPYTERLITE_BASE_URL:-/}" \
    --contents content \
    --output-dir _output
rm -rf "$lite_dir/wheels"
