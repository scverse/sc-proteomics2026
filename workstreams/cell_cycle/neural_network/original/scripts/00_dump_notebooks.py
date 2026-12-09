"""Dump each notebook's markdown, code and text outputs to notes/nb/<name>.txt (images skipped)."""
import json, sys, pathlib
src = pathlib.Path("/data/output/folder")
out = pathlib.Path("/codeflower-state/workspace/notes/nb")
for nb in sorted(src.glob("*.ipynb")):
    d = json.loads(nb.read_text())
    lines = []
    for i, c in enumerate(d["cells"]):
        s = "".join(c.get("source", []))
        lines.append(f"\n##### [{i}] {c['cell_type']} (exec={c.get('execution_count')})\n{s}")
        for o in c.get("outputs", []):
            if "text" in o:
                t = "".join(o["text"])
            elif "data" in o:
                dd = o["data"]
                t = "".join(dd.get("text/plain", [])) if "text/plain" in dd else ""
                if "image/png" in dd: t += " [IMAGE]"
            elif o.get("output_type") == "error":
                t = "ERROR " + o.get("ename","") + ": " + o.get("evalue","")
            else:
                t = ""
            if len(t) > 3000: t = t[:1500] + "\n...[truncated]...\n" + t[-1500:]
            lines.append("---> " + t)
    (out / (nb.stem + ".txt")).write_text("\n".join(lines))
    print(nb.name, len(d["cells"]), "cells")
