#!/usr/bin/env bash
# SPDX-License-Identifier: MIT-0
#
# Licence policy check (run in CI and locally):
# REUSE-IgnoreStart
#   1. every source file outside third_party/ has an SPDX-License-Identifier
# REUSE-IgnoreEnd
#      header within its first 10 lines, and it is MIT-0;
#   2. no source file (including third_party/) declares or embeds copyleft
#      GPL-family code (GPL, LGPL, AGPL);
#   3. no prebuilt binaries / SPIR-V blobs are committed;
#   4. bundled shaders (effects/third_party/<repo>/) keep a licence file and a
#      REUSE.toml annotation.
# Usage: tools/check-licences.sh [repo-root]
set -euo pipefail

root="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$root"

# Build the copyleft patterns from fragments so this script does not match itself.
g='G''PL'
# REUSE-IgnoreStart
copyleft_re="(SPDX-License-Identifier:.*\b(A|L)?${g}\b|GNU (Affero |Lesser |Library )?General Public License|\b(A|L)?${g}-[0-9])"
# REUSE-IgnoreEnd

# The shader manifest (from-author tier): its licence metadata lines, and only
# those, may name a copyleft licence. One key per line: `"licence": "...",`.
manifest=cli/refrakt_fx.py
manifest_meta_re='^[[:space:]]*"(licence|licence_marker|licence_summary)":[[:space:]]*"[^"]*",?[[:space:]]*(#.*)?$'

list_files() {
    if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        # tracked + untracked-but-not-ignored files
        git ls-files -z --cached --others --exclude-standard
    else
        find . -type f -not -path './.git/*' -not -path './build*' -print0 | sed -z 's|^\./||'
    fi
}

is_source() {
    case "$1" in
        *.c|*.cc|*.cpp|*.cxx|*.h|*.hh|*.hpp|*.hxx|*.inl) return 0 ;;
        *.glsl|*.comp|*.vert|*.frag|*.geom|*.tesc|*.tese|*.fx|*.fxh) return 0 ;;
        *.sh|*.bash|*.py|*.toml|*.yml|*.yaml|*.json.in) return 0 ;;
        meson.build|*/meson.build|meson.options|*/meson.options|meson_options.txt) return 0 ;;
        .gitignore|.editorconfig) return 0 ;;
    esac
    return 1
}

fail=0
checked=0
while IFS= read -r -d '' f; do
    [ -f "$f" ] || continue
    case "$f" in
        *.spv|*.dll|*.so|*.so.*|*.dylib|*.exe|*.a|*.o|*.lib)
            echo "BINARY: $f (prebuilt binaries/SPIR-V must not be committed)"; fail=1; continue ;;
    esac
    is_source "$f" || continue
    checked=$((checked + 1))
    if [ "$f" = "tools/check-licences.sh" ]; then
        :
    elif [ "$f" = "$manifest" ]; then
        # The fx manifest may *name* a copyleft / proprietary licence as data for an
        # entry fetched from its author at install time (never stored here), but only
        # as the value of a metadata key; anything else in the file is checked.
        if grep -vE "$manifest_meta_re" "$f" | grep -qEi "$copyleft_re"; then
            echo "COPYLEFT: $f mentions GPL-family licensed code outside licence metadata:"
            grep -vE "$manifest_meta_re" "$f" | grep -nEi "$copyleft_re" | head -3 | sed 's/^/    /'
            fail=1
        fi
    elif grep -qEi "$copyleft_re" "$f"; then
        echo "COPYLEFT: $f mentions GPL-family licensed code:"
        grep -nEi "$copyleft_re" "$f" | head -3 | sed 's/^/    /'
        fail=1
    fi
    case "$f" in
        third_party/*|*/third_party/*) continue ;;
    esac
    # REUSE-IgnoreStart
    hdr=$(head -n 10 "$f" | grep -o 'SPDX-License-Identifier: *[^ */#>-]*[^ */#>]*' | head -1 || true)
    # REUSE-IgnoreEnd
    if [ -z "$hdr" ]; then
        echo "MISSING SPDX: $f"; fail=1
    # REUSE-IgnoreStart
    elif ! printf '%s' "$hdr" | grep -qE 'SPDX-License-Identifier: *MIT-0$'; then
    # REUSE-IgnoreEnd
        echo "WRONG LICENCE: $f ($hdr), own code must be MIT-0"; fail=1
    fi
done < <(list_files)

# 4. bundled third-party shaders (effects/third_party/<repo>/): every repo
#    directory keeps a licence file, and every file is covered by a REUSE.toml
#    annotation (the files are upstream copies without our SPDX header).
if [ -d effects/third_party ]; then
    for d in effects/third_party/*/; do
        d=${d%/}
        if ! compgen -G "$d/LICENSE*" >/dev/null && ! compgen -G "$d/COPYING*" >/dev/null; then
            echo "NO LICENCE FILE: $d (bundled shaders need their licence next to them)"; fail=1
        fi
        if ! grep -q "\"$d/" REUSE.toml; then
            echo "NO REUSE ANNOTATION: $d (add its files to REUSE.toml)"; fail=1
        fi
    done
fi

if [ "$fail" -ne 0 ]; then
    echo "licence check FAILED ($checked source files checked)"
    exit 1
fi
echo "licence check OK ($checked source files checked)"
