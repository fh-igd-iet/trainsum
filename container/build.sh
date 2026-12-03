#!/usr/bin/env bash
set -euo pipefail

container_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$container_dir/.." && pwd)"

podman build --tag trainsum --file "$container_dir/Containerfile"
