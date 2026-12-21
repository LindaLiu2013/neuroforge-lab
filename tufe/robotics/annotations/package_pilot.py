"""Bundle the two verified viewer pages, optionally with the unchanged image tars."""

import json
import shutil
import zipfile
from html import escape
from pathlib import Path
from urllib.parse import quote

from ..experiments.oakink_inventory import digest
from .pilot import build

OUT = Path("data/derived/pilot")


def start_page(protocol, recordings, full):
    base = f"https://huggingface.co/datasets/{protocol['source']}"
    links = []
    for i, record in enumerate(recordings, 1):
        name = Path(record).name
        code = name.split("__")[1].split("++")[0]
        target = f"{base}/resolve/{protocol['revision']}/{quote(record)}?download=true"
        source = (
            "Included in this folder"
            if full
            else f'<a href="{target}">Download recording from Hugging Face</a>'
        )
        links.append(f"""<article><small>PILOT 0{i}</small>
        <h2><a href="{escape(Path(name).stem)}.html">Open {escape(code)} viewer →</a></h2>
        <p>{source} · {protocol["downloads"][record]["bytes"] / 1e9:.2f} GB</p>
        <code>{escape(name)}</code></article>""")
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>OakInk2 · Start here</title>
    <style>body{{margin:5vh auto;padding:0 5%;max-width:920px;background:#101720;color:#eef6ff;font:17px/1.6 system-ui}}
    a,small{{color:#7be1c6}} main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:18px}}
    article{{background:#192533;border:1px solid #324152;padding:22px;border-radius:16px;min-width:0}}
    code{{overflow-wrap:anywhere;color:#b9ccdf;font-size:14px}}h2{{margin:8px 0}}footer{{color:#a6bfd4;font-size:14px}}</style>
    <small>OAKINK2 &nbsp; / &nbsp; M1 RESEARCH PILOT</small>
    <h1>Review hand movements</h1>
    <p>Extract this ZIP first. Open a viewer in desktop Chrome, then choose its matching <b>.tar</b> file.
    Leave the tar intact. Your images and edits stay on this device.</p>
    <main>{"".join(links)}</main>
    <h2>First pass</h2>
    <ol><li>Enter a private reviewer ID. Use only your own observations. Keep other reviews and predictions hidden.</li>
    <li>Inspect all four views. Click to zoom. Optional wrist trails show source estimates and can be inaccurate.</li>
    <li>Choose a hand and state. Mark the first included and first excluded IDs, then click <b>Add interval</b>.
    Cover both hands completely. Use <b>unknown</b> for ambiguous or unobserved spans. See the viewer’s label guide.</li>
    <li>Click <b>Save draft</b> before leaving. Keep the latest .draft.json in your own folder.
    To resume, load the same tar, enter the same reviewer ID and choose <b>Resume draft</b>.</li>
    <li>When both timelines are complete, click <b>Export complete first pass</b>. Preserve each .pilot.json separately for review.</li></ol>
    <footer>Internal research copy. OakInk2 by Zhan et al., CVPR 2024.
    <a href="{base}/tree/{protocol["revision"]}">Dataset and release</a> ·
    <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a> per dataset card.
    Original camera archives are unchanged. Projected wrist paths are derived from source poses and calibration.
    Check applicable component terms before redistribution. Viewer code license included.</footer></html>"""


def package(full):
    protocol = json.loads(Path("data/manifests/m1_protocol.json").read_text())
    recordings = sorted(k for k in protocol["downloads"] if k.startswith("data/"))
    size = sum(protocol["downloads"][r]["bytes"] for r in recordings) if full else 0
    if shutil.disk_usage(OUT).free < size + 100_000_000:
        raise OSError("Insufficient space for pilot package")
    dest = OUT.parent / ("OakInk2-offline.zip" if full else "OakInk2-viewers.zip")
    tmp = dest.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("START.html", start_page(protocol, recordings, full))
        z.write("LICENSE", "VIEWER-LICENSE.txt")
        for key in recordings:
            name = Path(key).name
            page = Path(name).with_suffix(".html")
            z.write(OUT / page, page.name)
            if full:
                z.write(
                    Path("data/raw/oakink2") / name,
                    name,
                    compress_type=zipfile.ZIP_STORED,
                )
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError("Package CRC mismatch")
    tmp.replace(dest)
    print(dest, dest.stat().st_size, digest(dest), flush=True)


if __name__ == "__main__":
    build()
    package(False)
    package(True)
