#!/usr/bin/env bash
# User-space runtime environment for white-box PyTorch 2.14 + Transformers 5.24.1 + Playwright Chromium on node-02.
WORK_ROOT="${WORK_ROOT:-$HOME/mysky/whitebox-env}"
COMPAT_DIR="$WORK_ROOT/cuda_compat/usr/local/cuda-13.0/compat"
BLIB_DIR="$WORK_ROOT/browser_libs"
export PATH="$WORK_ROOT/venv/bin:$HOME/.local/bin:$PATH"
export LD_LIBRARY_PATH="$COMPAT_DIR:$BLIB_DIR/usr/lib/x86_64-linux-gnu:$BLIB_DIR/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export TOKENIZERS_PARALLELISM=false
