#!/usr/bin/env bash
# SPDX-License-Identifier: MIT-0
#
# Export a public source tree from a git ref, ready for `git init` in a fresh repo.
#
#   tools/release/export-public.sh [-r REF] [-o OUT_DIR] [-d DENYLIST] [-f]
#
#   -r REF       git ref to export (default: main)
#   -o OUT_DIR   output directory (default: $XDG_CACHE_HOME/refrakt/release/refrakt-public);
#                must not exist or be empty, unless -f (then it is replaced)
#   -d DENYLIST  deny-list file (default: $REFRAKT_RELEASE_DENYLIST, else
#                ~/.config/refrakt/release-denylist.txt)
#   -f           replace an existing OUT_DIR
#
# Steps: `git archive REF` -> drop the internal files (INTERNAL below) -> fail if anything still
# links to them -> deny-list grep over every file (contents, binary files included, and paths)
# -> tools/check-licences.sh on the export (and `reuse lint` if reuse is available).
# Exits nonzero on any hit or failure.
#
# The deny-list is a local, untracked file: one extended regular expression per line, blank
# lines and lines starting with '#' ignored. It holds the personal values that must never be
# published (home path, account ids, private repo names, ...), so this script contains none.
set -euo pipefail

INTERNAL=(CLAUDE.md CHECKLIST.md docs/overnight-log.md)

ref=main
out="${XDG_CACHE_HOME:-$HOME/.cache}/refrakt/release/refrakt-public"
deny="${REFRAKT_RELEASE_DENYLIST:-$HOME/.config/refrakt/release-denylist.txt}"
force=0
while getopts "r:o:d:fh" opt; do
    case $opt in
        r) ref=$OPTARG ;;
        o) out=$OPTARG ;;
        d) deny=$OPTARG ;;
        f) force=1 ;;
        h) sed -n '3,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) exit 2 ;;
    esac
done

root=$(cd "$(dirname "$0")/../.." && pwd)
die() { echo "export-public: $*" >&2; exit 1; }

[ -r "$deny" ] || die "deny-list not found: $deny (one ERE per line; see the header of this script)"
mapfile -t patterns < <(grep -vE '^[[:space:]]*(#|$)' "$deny")
[ "${#patterns[@]}" -gt 0 ] || die "deny-list $deny has no patterns"
for p in "${patterns[@]}"; do
    # an invalid regex must fail loudly, not silently match nothing
    rc=0; grep -qE -e "$p" </dev/null 2>/dev/null || rc=$?
    [ "$rc" -le 1 ] || die "invalid pattern in deny-list: $p"
done

git -C "$root" rev-parse --verify -q "$ref^{commit}" >/dev/null || die "unknown ref: $ref"

if [ -e "$out" ] && [ -n "$(ls -A "$out" 2>/dev/null)" ]; then
    [ "$force" = 1 ] || die "$out exists and is not empty (use -f to replace it)"
    rm -rf -- "$out"
fi
mkdir -p "$out"
out=$(cd "$out" && pwd)

echo "== archive $ref ($(git -C "$root" rev-parse --short "$ref")) -> $out"
git -C "$root" archive --format=tar "$ref" | tar -x -C "$out"

echo "== drop internal files"
for f in "${INTERNAL[@]}"; do
    if [ -e "$out/$f" ]; then rm -f -- "$out/$f"; echo "   removed $f"; fi
done

fail=0

echo "== links to internal files"
names=()
for f in "${INTERNAL[@]}"; do names+=(-e "$(basename "$f")"); done
if hits=$(cd "$out" && grep -rnIF --exclude=export-public.sh "${names[@]}" . 2>/dev/null); then
    echo "$hits" | sed 's/^/   /'
    echo "   FAIL: the export still refers to internal files"
    fail=1
else
    echo "   none"
fi

echo "== deny-list ($deny, ${#patterns[@]} patterns)"
dl_fail=0
for p in "${patterns[@]}"; do
    # contents (binary files included: -a), then file and directory names
    if hits=$(cd "$out" && grep -rnaoE -e "$p" . 2>/dev/null | cut -c1-200); then
        echo "   HIT /$p/:"; echo "$hits" | head -n 20 | sed 's/^/     /'
        dl_fail=1
    fi
    if hits=$(cd "$out" && find . -mindepth 1 | grep -E -e "$p"); then
        echo "   HIT /$p/ in path names:"; echo "$hits" | head -n 20 | sed 's/^/     /'
        dl_fail=1
    fi
done
if [ "$dl_fail" = 0 ]; then echo "   clean"; else echo "   FAIL: deny-list hits"; fail=1; fi

echo "== tools/check-licences.sh"
rc=0; log=$(bash "$out/tools/check-licences.sh" "$out" 2>&1) || rc=$?
echo "$log" | tail -n 5 | sed 's/^/   /'
if [ "$rc" != 0 ]; then echo "   FAIL: licence check"; fail=1; fi

reuse_bin=${REUSE:-$(command -v reuse || true)}
if [ -n "$reuse_bin" ] && [ -x "$reuse_bin" ]; then
    echo "== reuse lint"
    rc=0; log=$(cd "$out" && "$reuse_bin" lint 2>&1) || rc=$?
    if [ "$rc" = 0 ]; then
        echo "$log" | tail -n 1 | sed 's/^/   /'
    else
        echo "$log" | tail -n 30 | sed 's/^/   /'
        echo "   FAIL: reuse lint"; fail=1
    fi
else
    echo "== reuse lint: skipped (reuse not found; set REUSE=/path/to/reuse)"
fi

if [ "$fail" != 0 ]; then
    echo "export-public: FAILED, $out is not ready" >&2
    exit 1
fi
echo "== OK: $out is ready for 'git init'"
