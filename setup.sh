#!/usr/bin/env bash
# setup.sh — one-time environment bootstrap for ad-evidence-trail
# Run from the repo root: bash setup.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$REPO_ROOT/.venv"
DATA_DIR="$REPO_ROOT/data"
PRIMEKG_DIR="$DATA_DIR/primekg"
DALK_DIR="$DATA_DIR/dalk"
PATIENTS_DIR="$DATA_DIR/patients"

# ── 1. Virtual environment ────────────────────────────────────────────────────
if [ ! -d "$VENV_DIR" ]; then
    echo "[setup] Creating venv at $VENV_DIR"
    python3 -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/Scripts/activate"
echo "[setup] venv active: $(which python)"

python -m pip install --upgrade pip -q
python -m pip install -r "$REPO_ROOT/requirements.txt" -q
echo "[setup] Python dependencies installed."

# ── 2. Directory skeleton ─────────────────────────────────────────────────────
mkdir -p "$PRIMEKG_DIR" "$DALK_DIR" "$PATIENTS_DIR" \
         "$REPO_ROOT/results" \
         "$REPO_ROOT/tests/graph"
echo "[setup] Data directories created."

# ── 3. PrimeKG — kg.csv + nodes.csv ─────────────────────────────────────────
#  Source: Harvard Dataverse  https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/IXA7BM
#  Direct download URLs (as of 2024; re-check if stale):
KG_URL="https://dataverse.harvard.edu/api/access/datafile/6180620"   # kg.csv
NODES_URL="https://dataverse.harvard.edu/api/access/datafile/6180617" # nodes.csv

if [ ! -f "$PRIMEKG_DIR/kg.csv" ]; then
    echo "[setup] Downloading PrimeKG kg.csv (~1.5 GB) — this will take a while..."
    curl -L -o "$PRIMEKG_DIR/kg.csv" "$KG_URL"
    echo "[setup] kg.csv downloaded."
else
    echo "[setup] kg.csv already present, skipping download."
fi

if [ ! -f "$PRIMEKG_DIR/nodes.csv" ]; then
    echo "[setup] Downloading PrimeKG nodes.csv..."
    curl -L -o "$PRIMEKG_DIR/nodes.csv" "$NODES_URL"
    echo "[setup] nodes.csv downloaded."
else
    echo "[setup] nodes.csv already present, skipping download."
fi

# ── 4. DALK AD-literature KG ─────────────────────────────────────────────────
if [ ! -d "$DALK_DIR/.git" ]; then
    echo "[setup] Cloning DALK repository..."
    git clone --depth 1 https://github.com/David-Li0406/DALK.git "$DALK_DIR"
    echo "[setup] DALK cloned."
else
    echo "[setup] DALK already cloned, skipping."
fi

# ── 5. Ollama model ───────────────────────────────────────────────────────────
# Only pull if ollama is available; non-fatal if not (used in M5 onwards).
if command -v ollama &>/dev/null; then
    echo "[setup] Pulling medgemma:4b via Ollama..."
    ollama pull medgemma:4b
    echo "[setup] medgemma:4b ready."
else
    echo "[setup] ollama not found — skipping model pull (required for M5+)."
fi

echo ""
echo "========================================="
echo " Setup complete.  Activate venv with:"
echo "   source .venv/bin/activate    (Linux/Mac)"
echo "   .venv\\Scripts\\activate       (Windows)"
echo "========================================="
