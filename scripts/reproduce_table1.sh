#!/usr/bin/env bash
# Existing Table 1 entry point.
if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    echo "Usage: bash scripts/reproduce_table1.sh {nsd|laion|vif} [new-output-directory]"
    exit 0
fi
exec bash "$(dirname -- "$0")/reproduce_tables.sh" 1 "$@"
