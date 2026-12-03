#!/usr/bin/env bash
set -euo pipefail

if (($# != 1)); then
    printf 'Usage: %s PATH\n' "$0" >&2
    exit 2
fi

if [[ ! -e "$1" ]]; then
    printf 'Path does not exist: %s\n' "$1" >&2
    exit 1
fi
host_path="$(realpath -- "$1")"

mount_name="$(basename -- "$host_path")"
if [[ -z "$mount_name" || "$mount_name" == "/" ]]; then
    mount_name="mounted"
fi

workdir=/home/app
if [[ -d "$host_path" ]]; then
    workdir="/home/app/$mount_name"
fi

podman run --rm --interactive --tty \
    --userns=keep-id:uid=1000,gid=1000 \
    --volume "$host_path:/home/app/$mount_name:Z" \
    --workdir "$workdir" \
    trainsum
