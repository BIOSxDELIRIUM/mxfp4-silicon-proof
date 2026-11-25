#!/usr/bin/env python3
"""Deterministic LaTeX validator and reproducible arXiv source tarball builder."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
from typing import Dict, List


def validate_tex(tex_path: Path) -> Dict[str, object]:
    text = tex_path.read_text(encoding="utf-8")
    errors: List[str] = []

    non_ascii = [(i + 1, ch) for i, ch in enumerate(text) if ord(ch) > 127]
    if non_ascii:
        errors.append(f"Non-ASCII characters found: {non_ascii[:5]}")

    if re.search(r"(?<!`)`[^`\n]+`", text):
        errors.append("Raw Markdown inline-code backtick (`...`) found in LaTeX source")

    stripped = re.sub(r"(?<!\\)%[^\n]*", "", text)

    stack: List[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", stripped):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            if not stack or stack[-1] != env:
                errors.append(f"Mismatched environment end: \\end{{{env}}} (stack={stack})")
            else:
                stack.pop()
    if stack:
        errors.append(f"Unclosed environments: {stack}")

    clean_braces = re.sub(r"\\[{}]", "", stripped)
    depth = 0
    for ch in clean_braces:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                errors.append("Unexpected closing brace '}'")
                break
    if depth != 0:
        errors.append(f"Unbalanced braces: net depth {depth}")

    clean_dollars = re.sub(r"\\\$", "", stripped)
    clean_dollars = clean_dollars.replace("$$", "")
    dollar_count = clean_dollars.count("$")
    if dollar_count % 2 != 0:
        errors.append(f"Odd number of unescaped '$' signs: {dollar_count}")

    bibitems = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", stripped))
    cites = set()
    for grp in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", stripped):
        for key in grp.split(","):
            if key.strip():
                cites.add(key.strip())
    missing_cites = sorted(cites - bibitems)
    if missing_cites:
        errors.append(f"Missing bibliography items for citations: {missing_cites}")

    labels = set(re.findall(r"\\label\{([^}]+)\}", stripped))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", stripped))
    missing_refs = sorted(refs - labels)
    if missing_refs:
        errors.append(f"Missing labels for references: {missing_refs}")

    if "\\documentclass" not in stripped or "\\begin{document}" not in stripped or "\\end{document}" not in stripped:
        errors.append("Missing documentclass or document boundaries")

    return {
        "file": tex_path.name,
        "valid": len(errors) == 0,
        "errors": errors,
        "citations": sorted(cites),
        "bibitems": sorted(bibitems),
        "labels": sorted(labels),
        "refs": sorted(refs),
        "lines": len(text.splitlines()),
        "bytes": len(text.encode("utf-8")),
    }


def build_reproducible_tarball(paper_dir: Path, tex_name: str, out_name: str) -> Dict[str, object]:
    tex_path = paper_dir / tex_name
    report = validate_tex(tex_path)
    if not report["valid"]:
        raise ValueError(f"LaTeX validation failed for {tex_path}: {report['errors']}")

    out_path = paper_dir / out_name
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        info = tf.gettarinfo(str(tex_path), arcname=tex_name)
        info.mtime = 0
        info.uid = 0
        info.gid = 0
        info.uname = "root"
        info.gname = "root"
        info.mode = 0o644
        with tex_path.open("rb") as fh:
            tf.addfile(info, fh)

    gz_bytes = gzip.compress(buf.getvalue(), mtime=0)
    out_path.write_bytes(gz_bytes)
    sha256 = hashlib.sha256(gz_bytes).hexdigest()
    return {
        "validation": report,
        "tarball": str(out_path),
        "tarball_bytes": len(gz_bytes),
        "tarball_sha256": sha256,
    }


def test_validate_and_reproducible_tarball() -> None:
    here = Path(__file__).resolve().parent
    r1 = build_reproducible_tarball(here, "mxfp4_silicon_proof.tex", "mxfp4_silicon_proof_arxiv_src.tar.gz")
    r2 = build_reproducible_tarball(here, "mxfp4_silicon_proof.tex", "mxfp4_silicon_proof_arxiv_src.tar.gz")
    assert r1["validation"]["valid"] is True
    assert r1["tarball_sha256"] == r2["tarball_sha256"]
    with tarfile.open(r1["tarball"], "r:gz") as tf:
        assert tf.getnames() == ["mxfp4_silicon_proof.tex"]
        assert tf.extractfile("mxfp4_silicon_proof.tex").read() == (here / "mxfp4_silicon_proof.tex").read_bytes()


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    res = build_reproducible_tarball(here, "mxfp4_silicon_proof.tex", "mxfp4_silicon_proof_arxiv_src.tar.gz")
    print(json.dumps(res, indent=2))
