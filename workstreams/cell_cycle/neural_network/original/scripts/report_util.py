"""Helpers shared by the report scripts: links to the notebooks and scripts shipped in the archive.

The archive keeps the report at its root, the hackathon notebooks in notebooks/ and these scripts in
scripts/, so relative links from the report open the files once the archive is unpacked."""


def nb(name):
    return f"[{name}](notebooks/{name})"


def sc(name):
    """'02_benchmark.py' or '02_benchmark.py (what it does)' -> a link plus the description."""
    file, _, note = name.partition(" (")
    return f"[{file}](scripts/{file})" + (f" ({note}" if note else "")


def sources(r, notebooks=(), scripts=()):
    parts = []
    if notebooks:
        parts.append("hackathon notebooks " + " · ".join(nb(n) for n in notebooks))
    if scripts:
        parts.append("re-analysis scripts " + " · ".join(sc(s) for s in scripts))
    r.text("📁 *Sources in the archive:* " + "; ".join(parts) + ".")
