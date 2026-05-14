#!/bin/bash
set -euo pipefail

# Move to the perception directory so relative output paths resolve correctly
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "[$(date)] Starting web_perception_preprocessing..."
python web_perception_preprocessing.py
echo "[$(date)] Done."
