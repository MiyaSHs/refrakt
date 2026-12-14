# SPDX-License-Identifier: MIT-0
"""Compile a compute shader with glslangValidator and emit comma-separated
SPIR-V words (same format as `glslc -mfmt=num`)."""
import struct
import subprocess
import sys
import tempfile

glslang, src, out = sys.argv[1:4]
with tempfile.NamedTemporaryFile(suffix=".spv") as tmp:
    subprocess.run([glslang, "-V", "--target-env", "vulkan1.1", "-S", "comp", src, "-o", tmp.name],
                   check=True, stdout=subprocess.DEVNULL)
    data = open(tmp.name, "rb").read()
words = struct.unpack("<%dI" % (len(data) // 4), data)
with open(out, "w") as f:
    for i in range(0, len(words), 8):
        f.write(",".join("0x%08x" % w for w in words[i:i + 8]) + ",\n")
