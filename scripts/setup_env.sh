#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON_BIN:-python3}"
"$python_bin" -c 'import sys; assert (3,8) <= sys.version_info[:2] <= (3,10), "Use Python 3.8, 3.9 or 3.10 (3.10 recommended)"'
"$python_bin" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
if [[ "$(uname -s)" == Darwin ]]; then
  .venv/bin/python -m pip install torch==2.4.1 torchvision==0.19.1
else
  torch_flavor="${TORCH_FLAVOR:-cpu}"
  case "$torch_flavor" in cpu|cu118|cu121|cu124) ;; *) echo "TORCH_FLAVOR must be cpu, cu118, cu121 or cu124" >&2; exit 2;; esac
  .venv/bin/python -m pip install torch==2.4.1 torchvision==0.19.1 \
    --index-url "https://download.pytorch.org/whl/$torch_flavor"
fi
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python tools/check_environment.py
echo 'Environment ready. Run: source .venv/bin/activate'
