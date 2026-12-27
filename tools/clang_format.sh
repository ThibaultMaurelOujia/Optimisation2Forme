#!/usr/bin/env bash
set -euo pipefail

mode="${1:---check}"

if [[ "$mode" == "--fix" ]]; then
    find app include src tests -type f \( -name '*.cpp' -o -name '*.hpp' \) -print0 \
        | sort -z \
        | xargs -0 clang-format -i
elif [[ "$mode" == "--check" ]]; then
    find app include src tests -type f \( -name '*.cpp' -o -name '*.hpp' \) -print0 \
        | sort -z \
        | xargs -0 clang-format --dry-run --Werror
else
    echo "Usage: $0 [--check|--fix]" >&2
    exit 2
fi
