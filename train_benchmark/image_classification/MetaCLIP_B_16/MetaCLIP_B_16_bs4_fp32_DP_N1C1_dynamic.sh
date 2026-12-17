#!/usr/bin/env bash
if [[ ${BASH_SOURCE[0]} != "$0" ]]; then
    printf '%s\n' 'Run this case directly with bash and explicit arguments.' >&2
    return 2
fi
set -euo pipefail

case_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
paddlex_root=$(cd -- "$case_dir/../../.." && pwd)
exec "${PYTHON:-python}" "$case_dir/run_metaclip.py" dynamic \
    --paddlex "$paddlex_root" "$@"
