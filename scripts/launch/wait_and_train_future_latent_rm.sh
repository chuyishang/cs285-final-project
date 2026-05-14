#!/usr/bin/env bash
set -euo pipefail

: "${RUN_NAME:?RUN_NAME is required}"
: "${LATENT_CACHE_DIR:?LATENT_CACHE_DIR is required}"

DATA_VOLUME="${DATA_VOLUME:-go-browse-wa-raw-text}"
TRAIN_SCRIPT="${TRAIN_SCRIPT:-scripts/launch/modal_train_future_latent_rm_qwen3_4b.sh}"
POLL_SECONDS="${POLL_SECONDS:-300}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-21600}"

case "${LATENT_CACHE_DIR}" in
  /mnt/go-browse-wa-raw-text/*)
    MANIFEST_VOLUME_PATH="/${LATENT_CACHE_DIR#/mnt/go-browse-wa-raw-text/}/manifest.json"
    ;;
  *)
    echo "LATENT_CACHE_DIR must be under /mnt/go-browse-wa-raw-text: ${LATENT_CACHE_DIR}" >&2
    exit 2
    ;;
esac

deadline=$((SECONDS + TIMEOUT_SECONDS))
until uvx --from modal modal volume ls "${DATA_VOLUME}" "${MANIFEST_VOLUME_PATH}" >/dev/null 2>&1; do
  if [ "${SECONDS}" -ge "${deadline}" ]; then
    echo "[watcher] timeout waiting for latent manifest: ${MANIFEST_VOLUME_PATH}" >&2
    exit 1
  fi
  echo "[watcher] waiting for latent manifest: ${MANIFEST_VOLUME_PATH}"
  sleep "${POLL_SECONDS}"
done

echo "[watcher] found latent manifest; starting RM training: ${RUN_NAME}"
RUN_NAME="${RUN_NAME}" LATENT_CACHE_DIR="${LATENT_CACHE_DIR}" bash "${TRAIN_SCRIPT}"
