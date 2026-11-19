#!/usr/bin/env bash
# Build or run the development container with Docker (or CONTAINER_ENGINE=podman).
# DEV_GPU=1 gives the container the NVIDIA GPUs (needs the NVIDIA container toolkit). DEV_SHM sets its
# shared memory (default 2g; PyTorch's data workers pass batches through it).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
engine="${CONTAINER_ENGINE:-docker}"
image=pdf2latex-dev:local

case "${1:-}" in
    build)
        exec "$engine" build --tag "$image" "$root"
        ;;
    run)
        shift
        ;;
    *)
        printf 'Usage: %s build | run [command [args...]]\n' "$0" >&2
        exit 2
        ;;
esac

args=(run --rm --network none --cap-drop ALL --security-opt no-new-privileges
      --shm-size "${DEV_SHM:-2g}" --mount "type=bind,source=$root,target=/workspace")
if [[ "${engine##*/}" == podman ]]; then
    args+=(--userns=keep-id)
fi
args+=(--user "$(id -u):$(id -g)")
if [[ -d "$root/data" ]]; then
    args+=(--mount "type=bind,source=$root/data,target=/workspace/data,readonly")
fi
if [[ "${DEV_GPU:-0}" == 1 ]]; then
    if [[ "${engine##*/}" == podman ]]; then
        args+=(--device nvidia.com/gpu=all)
    else
        args+=(--gpus all)
    fi
fi
if [[ -t 0 && -t 1 ]]; then
    args+=(-it)
fi
exec "$engine" "${args[@]}" "$image" "$@"
