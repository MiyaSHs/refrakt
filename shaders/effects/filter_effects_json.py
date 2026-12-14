#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""Copy effects.json, leaving out the entries of effects this build does not
contain (e.g. dlss_dlaa without -Ddlss=enabled), so the panel never offers an
effect the layer would drop as "unknown effect".

usage: filter_effects_json.py IN OUT [NAME ...]
"""
import json
import sys


def main() -> int:
    src, dst, drop = sys.argv[1], sys.argv[2], set(sys.argv[3:])
    with open(src, encoding="utf-8") as f:
        text = f.read()
    if drop:
        doc = json.loads(text)
        effects = doc["effects"] if isinstance(doc, dict) else doc
        kept = [e for e in effects if e.get("name") not in drop]
        if isinstance(doc, dict):
            doc["effects"] = kept
        else:
            doc = kept
        text = json.dumps(doc, indent=2) + "\n"
    with open(dst, "w", encoding="utf-8") as f:
        f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
