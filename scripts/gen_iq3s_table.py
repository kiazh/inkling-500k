"""Extract iq3s_grid (512 u32) from ggml-common.h into a Rust table.

CPU only. The table is the reference implementation's own table, not retyped.
Writes src/bin/iq3s_table.rs with the same formatting as iq3_table.rs.
"""
import re
import sys
from pathlib import Path

HDR = Path(r"C:\Users\kiash\inkling-500k\build\atomic-src\ggml\src\ggml-common.h")
OUT = Path(__file__).resolve().parents[1] / "rust-engine" / "src" / "bin" / "iq3s_table.rs"


def load_grid():
    txt = HDR.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"GGML_TABLE_BEGIN\(uint32_t,\s*iq3s_grid,\s*512\)(.*?)GGML_TABLE_END", txt, re.S)
    if not m:
        raise SystemExit("iq3s_grid not found")
    body = re.sub(r"//.*", "", m.group(1))
    vals = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", body)]
    if len(vals) != 512:
        raise SystemExit(f"expected 512 entries, got {len(vals)}")
    return vals


def main():
    vals = load_grid()
    lines = [
        "// Generated from llama.cpp ggml-common.h iq3s_grid (512 u32 entries).",
        "// entry byte j = (entry >> (8*j)) & 0xFF, no sign extension.",
        "pub const IQ3S_GRID: [u32; 512] = [",
    ]
    for i in range(0, 512, 8):
        row = ", ".join(f"0x{v:08x}" for v in vals[i:i + 8])
        lines.append(f"    {row},")
    lines.append("];")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(vals)} entries)")


if __name__ == "__main__":
    main()
