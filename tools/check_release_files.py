#!/usr/bin/env python3
"""Read-only release allowlist, integrity, and basic secret-pattern check.

Default: inspect expected working-tree files, not arbitrary untracked data.
--staged: also inspect the entire Git index (what the next commit would contain).
Neither mode imports ML packages, reads private datasets, or accesses a network.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "docs/release_file_manifest.json"
APPROVED_FIGURES = {'docs/figures/F1.pdf': '3af3fed78877b835e3cbee49f9276e1deb2a1ebe20e1d68debe9c6e2312b8ba0', 'docs/figures/F1.png': 'd26b176340f6295044e91a5b4cb02df1fb43acc1d02c7e16207e5b6b1c0c68cc'}
FORBIDDEN = {
    ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".gif",
    ".jp2", ".pdf", ".docx", ".pt", ".pth", ".ckpt", ".safetensors",
    ".onnx", ".engine", ".npy", ".npz", ".xml", ".zip", ".tar", ".gz",
    ".7z", ".rar", ".pkl", ".pickle", ".pem", ".key", ".log",
}
PRIVATE_DIRS = {
    ".git", ".venv", "__pycache__", "ssdd", "datasets", "train", "val",
    "test", "results", "runs", "external_models", "logs", "reports",
    "weights", "checkpoints", "predictions", "check", "test_for_trail",
    "large scene", "large_scene", "outputs", "publication_review", "images", "labels",
}
# These are high-signal patterns, not a comprehensive security audit.
SECRET_PATTERNS = (
    re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{25,}\b"),
    re.compile(rb"\bgithub_pat_[A-Za-z0-9_]{25,}\b"),
    re.compile(rb"\bsk-[A-Za-z0-9_-]{24,}\b"),
    re.compile(rb"\bAKIA[A-Z0-9]{16}\b"),
    re.compile(rb"-{5}BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-{5}"),
    re.compile(rb"https?://[^\s/:@]+:[^\s/@]+@[^\s/]+"),
)
ALLOWED_SUFFIXES = {".py", ".md", ".json", ".csv", ".txt", ""}
ALLOWED_NOSUFFIX = {".gitignore", ".gitattributes", "LICENSE"}
ALLOWED_TXT = {"requirements-lock.txt"}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def path_policy(name):
    require(isinstance(name, str) and name and "\\" not in name, "Noncanonical path")
    p = PurePosixPath(name)
    require(not p.is_absolute() and str(p) == name and
            not any(x in ("", ".", "..") for x in p.parts), "Unsafe path")
    require(not ({s.casefold() for s in p.parts[:-1]} & PRIVATE_DIRS),
            f"Private directory: {name}")
    if name in APPROVED_FIGURES:
        return  # Exact author-supplied framework paths only.
    require(p.suffix.lower() not in FORBIDDEN and p.suffix.lower() in ALLOWED_SUFFIXES,
            f"Disallowed file type: {name}")
    # Only the corrected, explicitly reviewed large-scene driver may be released.
    require(name == "predict_s2shipnet_large_scene_v2.py" or
            not p.name.lower().startswith(("predict_s2shipnet_large_scene", "predict_s2shipnet_check",
                                            "figure12_large_scene", "scene_labels", "sstd_scene_labels",
                                            "review_s2shipnet_check", "render_s2shipnet_manuscript",
                                            "compare_s2shipnet_crops", "refine_s2shipnet_figure7",
                                            "finalize_s2shipnet_figures", "reviewed_ship_labels",
                                            "predictions", "raw_predictions")),
            f"Local-only artifact: {name}")
    if not p.suffix:
        require(name in ALLOWED_NOSUFFIX, f"Unapproved extensionless file: {name}")
    if p.suffix.lower() == ".txt":
        require(name in ALLOWED_TXT, f"Unapproved text file: {name}")
    if p.suffix.lower() == ".csv":
        require(p.parts[0] == "metrics" and len(p.parts) == 2,
                f"CSV outside aggregate metrics: {name}")

def workspace_bytes(name):
    path_policy(name)
    p = ROOT / name
    require(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ROOT),
            f"Missing, symlinked or external path: {name}")
    require(all(not parent.is_symlink() for parent in p.parents if parent != ROOT),
            f"Symlinked parent: {name}")
    return p.read_bytes()

def git(*args):
    p = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, check=False)
    require(p.returncode == 0, f"Git command failed: {args[0]}; run in the release repository")
    return p.stdout

def git_index():
    out = {}
    for entry in git("ls-files", "--stage", "-z").split(b"\0"):
        if not entry:
            continue
        header, rawpath = entry.split(b"\t", 1)
        mode, digest, stage = header.decode("ascii").split()
        name = rawpath.decode("utf-8", errors="strict")
        require(stage == "0", f"Unmerged file: {name}")
        require(mode in ("100644", "100755"), f"Non-regular staged file: {name}")
        require(name not in out, f"Duplicate staged file: {name}")
        out[name] = digest
    return out

def validated(raw, name):
    if name in APPROVED_FIGURES:
        signature = b"%PDF-" if name.endswith(".pdf") else b"\x89PNG\r\n\x1a\n"
        require(raw.startswith(signature), "Approved figure format changed")
        require(digest(raw) == APPROVED_FIGURES[name], "Approved framework figure bytes changed")
        return
    require(b"\x00" not in raw, f"Unexpected binary content: {name}")
    require(all(not rx.search(raw) for rx in SECRET_PATTERNS), f"Credential-like pattern: {name}")
    try:
        raw.decode("utf-8-sig")
    except UnicodeError:
        raise ValueError(f"Not UTF-8 text: {name}") from None
    if name.endswith(".py"):
        ast.parse(raw, filename=name)
    elif name.endswith(".json"):
        json.loads(raw)

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--staged", action="store_true", help="Check the full Git index as well")
    a = ap.parse_args()
    try:
        raw_manifest = workspace_bytes(MANIFEST)
        validated(raw_manifest, MANIFEST)
        manifest = json.loads(raw_manifest)
        require(manifest.get("schema") == 1, "Unknown release manifest schema")
        rows = manifest["files"]
        expected = {}
        for row in rows:
            name = row["path"]
            path_policy(name)
            require(name != MANIFEST and name not in expected, f"Duplicate/self entry: {name}")
            require(re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) is not None, "Invalid manifest hash")
            require(type(row["bytes"]) is int and row["bytes"] >= 0, "Invalid manifest size")
            expected[name] = row
        require(len(expected) == manifest["file_count"], "Manifest count differs")
        require("source_manifest.json" in expected and "metrics/provenance.json" in expected
                and "generate_s2shipnet_qualitative_v1.py" in expected
                and "predict_s2shipnet_large_scene_v2.py" in expected
                and set(APPROVED_FIGURES).issubset(expected), "Required release records missing")

        # Do not scan arbitrary local files or follow symlinks.
        for name, row in sorted(expected.items()):
            raw = workspace_bytes(name)
            require(len(raw) == row["bytes"] and digest(raw) == row["sha256"], f"Working-tree bytes changed: {name}")
            validated(raw, name)

        if a.staged:
            index = git_index()
            allowed = set(expected) | {MANIFEST}
            extras = sorted(set(index) - allowed)
            missing = sorted(allowed - set(index))
            require(not extras, "Unexpected tracked/staged files (do not commit): " + ", ".join(extras))
            require(not missing, "Expected files not staged: " + ", ".join(missing))
            for name in sorted(allowed):
                raw = git("cat-file", "blob", index[name])
                if name == MANIFEST:
                    require(raw == raw_manifest, "Staged manifest differs from reviewed manifest")
                else:
                    row = expected[name]
                    require(len(raw) == row["bytes"] and digest(raw) == row["sha256"],
                            f"Staged bytes differ: {name}; check line endings or unexpected edits")
            print(f"PASS: Git index contains exactly {len(allowed)} approved regular files (one framework PDF and its exact PNG preview; remaining files are text).")

        print(f"PASS: {len(expected)} expected files match their reviewed SHA-256 and byte counts.")
        print("PASS: included Python syntax, JSON, exact framework PDF/PNG hashes, file-type policy, and basic credential-pattern checks.")
        print("No data read, training, inference, Git commit, or upload performed.")
        print("Review ownership, permissions, manuscript consistency, and any earlier Git history separately.")
        if not a.staged:
            print("Working-tree check only. Run --staged before committing.")
        return 0
    except (ValueError, OSError, KeyError, TypeError, SyntaxError) as e:
        print(f"RELEASE CHECK FAILED: {e}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
