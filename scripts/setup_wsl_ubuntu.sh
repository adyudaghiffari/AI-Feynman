#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

sudo apt update
sudo apt install -y build-essential gfortran tcsh coreutils dos2unix git unzip python3 python3-venv python3-pip

if [[ ! -e /bin/csh ]] && command -v tcsh >/dev/null 2>&1; then
  sudo ln -s "$(command -v tcsh)" /bin/csh
fi

python3 - <<'PYVER'
import sys
if sys.version_info < (3, 10):
    raise SystemExit("Python 3.10 or newer is required by current PyTorch builds.")
PYVER

python3 -m venv "$PROJECT_ROOT/.venv"
# shellcheck disable=SC1091
source "$PROJECT_ROOT/.venv/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r "$PROJECT_ROOT/requirements.txt"
python -m ipykernel install --user --name semf-aifeynman --display-name "Python 3 (SEMF-AIFeynman)"

CODE_DIR="$PROJECT_ROOT/third_party/AI-Feynman/Code"
dos2unix "$CODE_DIR/compile.sh" "$CODE_DIR"/*.scr
chmod +x "$CODE_DIR/compile.sh" "$CODE_DIR"/*.scr
(
  cd "$CODE_DIR"
  bash compile.sh
)

python "$PROJECT_ROOT/scripts/check_environment.py"
printf '\nSetup complete. Activate the environment with:\nsource "%s/.venv/bin/activate"\n' "$PROJECT_ROOT"
