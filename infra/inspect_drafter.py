"""Dump everything needed to implement DFlash: drafter config, tensor shapes,
and the pinned transformers reference implementation (read-only test reference).
"""

from __future__ import annotations

import glob
import json
import os


def inspect(drafter_path: str, checkpoint_path: str) -> dict:
    out: dict = {}

    cfg_path = os.path.join(drafter_path, "config.json")
    out["drafter_config"] = json.loads(open(cfg_path).read())
    out["drafter_files"] = sorted(os.listdir(drafter_path))

    from safetensors import safe_open
    tensors = {}
    for shard in sorted(glob.glob(os.path.join(drafter_path, "*.safetensors"))):
        with safe_open(shard, framework="pt") as f:
            for key in f.keys():
                sl = f.get_slice(key)
                tensors[key] = {"shape": list(sl.get_shape()), "dtype": str(sl.get_dtype()),
                                "shard": os.path.basename(shard)}
    out["drafter_tensors"] = tensors
    out["drafter_tensor_count"] = len(tensors)

    for extra in ("generation_config.json", "chat_template.jinja", "preprocessor_config.json"):
        p = os.path.join(drafter_path, extra)
        if os.path.isfile(p):
            out[f"drafter_{extra}"] = open(p).read()[:4000]

    # Reference implementation search inside the pinned transformers.
    try:
        import transformers
        tdir = os.path.dirname(transformers.__file__)
        out["transformers_version"] = transformers.__version__
        hits = []
        for pat in ("*mus*", "*flash*", "*assist*", "*glimmer*", "*dflash*"):
            hits += glob.glob(os.path.join(tdir, "models", pat))
        out["transformers_model_dirs"] = sorted(set(os.path.basename(h) for h in hits))
        sources = {}
        for d in sorted(set(hits)):
            if not os.path.isdir(d):
                continue
            for f in sorted(glob.glob(os.path.join(d, "*.py"))):
                name = f"{os.path.basename(d)}/{os.path.basename(f)}"
                sources[name] = len(open(f).read())
        out["transformers_sources"] = sources
    except Exception as exc:  # pragma: no cover
        out["transformers_error"] = repr(exc)

    tcfg = json.loads(open(os.path.join(checkpoint_path, "config.json")).read())
    out["target_text_config"] = tcfg.get("text_config", tcfg)
    return out


def dump_source(rel: str) -> str:
    import transformers
    tdir = os.path.join(os.path.dirname(transformers.__file__), "models")
    return open(os.path.join(tdir, rel)).read()


def grep_tree(pattern: str, limit: int = 400) -> dict:
    """Grep the installed transformers tree for a pattern."""
    import re
    import transformers
    tdir = os.path.dirname(transformers.__file__)
    rx = re.compile(pattern)
    hits: dict[str, list] = {}
    for root, _dirs, files in os.walk(tdir):
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(root, name)
            try:
                text = open(path, errors="replace").read()
            except OSError:
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    hits.setdefault(os.path.relpath(path, tdir), []).append([i, line[:220]])
                    if sum(len(v) for v in hits.values()) > limit:
                        return hits
    return hits


def dump_files(paths: list[str]) -> dict:
    """Dump arbitrary files relative to the transformers package root."""
    import transformers
    tdir = os.path.dirname(transformers.__file__)
    out = {}
    for rel in paths:
        p = os.path.join(tdir, rel)
        out[rel] = open(p, errors="replace").read() if os.path.isfile(p) else "<<missing>>"
    return out


def extract(spec: str) -> dict:
    """Extract named classes/functions from transformers files: file:Name,Name2;file2:Name"""
    import ast
    import transformers
    tdir = os.path.dirname(transformers.__file__)
    out = {}
    for part in spec.split(";"):
        rel, _, names = part.partition(":")
        path = os.path.join(tdir, rel)
        text = open(path, errors="replace").read()
        tree = ast.parse(text)
        lines = text.splitlines()
        wanted = set(n for n in names.split(",") if n)
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted:
                seg = "\n".join(lines[node.lineno - 1:node.end_lineno])
                out[f"{rel}:{node.name}"] = seg
    return out
