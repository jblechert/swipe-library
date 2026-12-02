#!/usr/bin/env python3
"""
Validate / merge scoring tables for the hand-written line parser in
src/engine.cpp (SwipeEngine::Impl::load_scoring_map).   [german-swipe]

How the table reaches the binary
  models/scoring.json --(CMake configure: make_includable)--> include/generated/scoring.json
  = R"for_c++_include(\n<file>)for_c++_include"  --#include--> DEFAULT_SCORING in engine.cpp
  The Kotlin/JNI side never passes a scoring path, so on device only this
  compiled-in table is used.

Parser constraints (checked below, all derived from engine.cpp:83-140):
  P1 one key header per line: trimmed line starts with '"' and ends with '{'
     ('"key": {').  Compact JSON (several keys on one line) parses to nothing.
  P2 one field per line: '"name": <number>' with optional trailing ','.
     The value is std::stof(text between ':' and ',') -> must be a finite
     number (a string/bool/null/NaN makes stof throw or yields NaN; a throw
     inside JNI aborts the process).
  P3 no nested objects and no empty objects: a nested '"x": {' is taken as a
     new top-level key; '"k": {}' is parsed as a field and stof throws.
  P4 key text = everything between the first two quotes; must not contain '"'.
     It must equal SwipeEngine key_for_flag(): 'encoder:<c>[ decoder:<c>][ contextlm:<c>]'
     with single spaces (codenames from each model's metadata.json).
  P5 all six fields gamma, lambda, beta, alpha, gamma_prune, beta_prune must be
     present: a missing one silently takes ScoringParams{} defaults
     (gamma .1017, lambda .0373, beta 2.1745, alpha 1.0, prunes 0).
  P6 a 'fallback' key must exist, otherwise load_scoring_map() returns false
     and SwipeEngine::init() fails (no swipe at all).
  P7 duplicate keys: C++ keeps the FIRST (emplace), Python json keeps the last.
  P8 the file must not contain ')for_c++_include"' (raw-string delimiter).
  Values are parsed as float32.

Usage:
  validate_scoring.py check  <scoring.json>            # validate a full table
  validate_scoring.py merge  <base.json> <entries.json> [--out FILE]
"""
import json, math, re, struct, sys

FIELDS = ("gamma", "lambda", "beta", "alpha", "gamma_prune", "beta_prune")
KEY_RE = re.compile(r"^(fallback|encoder:[A-Za-z0-9_.-]+( decoder:[A-Za-z0-9_.-]+)?( contextlm:[A-Za-z0-9_.-]+)?)$")
DEFAULTS = dict(gamma=0.1017, lambda_=0.0373)


def f32(x):
    return struct.unpack("f", struct.pack("f", float(x)))[0]


def emulate_cpp_parser(text):
    """Line-by-line port of load_scoring_map(); returns {key: {field: float32}}."""
    out, cur_key, cur = {}, "", {}
    for raw in text.split("\n"):
        if raw == "":
            continue
        line = raw.strip(" \t")
        if line and line[0] == '"' and line[-1] == "{":
            if cur_key and cur_key not in out:
                out[cur_key] = cur
            q1 = line.find('"'); q2 = line.find('"', q1 + 1)
            cur_key, cur = line[q1 + 1:q2], {}
            continue
        if cur_key:
            q1 = line.find('"')
            if q1 < 0: continue
            q2 = line.find('"', q1 + 1)
            if q2 < 0: continue
            sub = line[q1 + 1:q2]
            colon = line.find(":", q2)
            if colon < 0: continue
            comma = line.find(",", colon + 1)
            val = line[colon + 1:] if comma < 0 else line[colon + 1:comma]
            try:
                v = float(val)          # std::stof semantics for valid numbers
            except ValueError:
                raise SystemExit(f"P2/P3 violation: std::stof would throw on {val!r} (key {cur_key!r}, field {sub!r})")
            if sub in FIELDS:
                cur[sub] = f32(v)
    if cur_key and cur_key not in out:
        out[cur_key] = cur
    return out


def check_entries(d, where):
    errs = []
    if not isinstance(d, dict) or not d:
        return [f"{where}: top level must be a non-empty object"]
    for k, v in d.items():
        if '"' in k: errs.append(f"{where}: P4 key contains a quote: {k!r}")
        if not KEY_RE.match(k): errs.append(f"{where}: P4 key does not look like key_for_flag(): {k!r}")
        if not isinstance(v, dict) or not v:
            errs.append(f"{where}: P3 {k!r} must be a non-empty flat object"); continue
        for f in FIELDS:
            if f not in v: errs.append(f"{where}: P5 {k!r} missing field {f!r}")
        for f, x in v.items():
            if f not in FIELDS: errs.append(f"{where}: {k!r} unknown field {f!r} (silently ignored by C++)")
            elif isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
                errs.append(f"{where}: P2 {k!r}.{f} must be a finite number, got {x!r}")
    return errs


def check_full(path):
    text = open(path, encoding="utf-8").read()
    pairs = json.loads(text, object_pairs_hook=lambda p: p)
    keys = [k for k, _ in pairs]
    errs = []
    if len(keys) != len(set(keys)): errs.append("P7 duplicate top-level keys")
    d = json.loads(text)
    errs += check_entries(d, path)
    if "fallback" not in d: errs.append("P6 missing 'fallback' key")
    if ')for_c++_include"' in text: errs.append("P8 raw-string delimiter inside file")
    if errs:
        raise SystemExit("\n".join(errs))
    parsed = emulate_cpp_parser(text)
    want = {k: {f: f32(v[f]) for f in FIELDS} for k, v in d.items()}
    if parsed != want:
        diff = sorted(set(want) ^ set(parsed)) or [k for k in want if want[k] != parsed.get(k)]
        raise SystemExit(f"P1/P2 violation: C++ line parser would read something else for {diff}")
    print(f"OK {path}: {len(d)} keys, C++-parser emulation == json.load (float32)")
    for k in d:
        print(f"   {k}: " + " ".join(f"{f}={d[k][f]}" for f in FIELDS))


def _fmt_num(x):
    """4 decimals like the hand-written entries (3.508 -> 3.5080); full repr
    when that would lose digits (0.09503324510574113 stays as is)."""
    x = float(x)
    return f"{x:.4f}" if round(x, 4) == x else repr(x)


def _block(key, fields, indent, last):
    out = [f'{indent}"{key}": {{']
    for i, (f, txt) in enumerate(fields):
        out.append(f'{indent * 2}"{f}": {txt}' + ("," if i < len(fields) - 1 else ""))
    out.append(indent + "}" + ("" if last else ","))
    return out


def merge(base_path, entries_path, out_path):
    """Textual merge: only the blocks of the given keys are rewritten (or
    appended before the final '}'); every other line of base stays
    byte-identical. A field whose value is numerically unchanged keeps its
    original text, so re-merging the same entries is a byte-level no-op."""
    text = open(base_path, encoding="utf-8").read()
    json.loads(text)                                  # base must be valid JSON
    upd = json.load(open(entries_path, encoding="utf-8"))
    errs = check_entries(upd, entries_path)
    if errs:
        raise SystemExit("\n".join(errs))
    lines = text.split("\n")
    for k, v in upd.items():
        hdr = [i for i, l in enumerate(lines) if l.strip() == f'"{k}": {{']
        if len(hdr) > 1:
            raise SystemExit(f"P7 duplicate key in {base_path}: {k!r}")
        if hdr:
            i = hdr[0]
            indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
            j = next(n for n in range(i + 1, len(lines)) if lines[n].strip() in ("}", "},"))
            old = {}
            for l in lines[i + 1:j]:
                m = re.match(r'\s*"([^"]+)"\s*:\s*([^,]+?)\s*,?\s*$', l)
                if m:
                    old[m.group(1)] = m.group(2)
            fields = []
            for f in FIELDS:
                keep = f in old and float(old[f]) == float(v[f])
                fields.append((f, old[f] if keep else _fmt_num(v[f])))
            lines[i:j + 1] = _block(k, fields, indent, last=lines[j].strip() == "}")
            print(f"  replace: {k}")
        else:
            end = max(n for n, l in enumerate(lines) if l.strip() == "}" and l == l.lstrip())
            prev = max(n for n in range(end) if lines[n].strip() in ("}", "},"))
            indent = lines[prev][: len(lines[prev]) - len(lines[prev].lstrip())] or "    "
            if lines[prev].strip() == "}":
                lines[prev] = lines[prev] + ","
            lines[end:end] = _block(k, [(f, _fmt_num(v[f])) for f in FIELDS], indent, last=True)
            print(f"  add: {k}")
    new_text = "\n".join(lines)
    if new_text == text and out_path == base_path:
        print(f"  {base_path}: content unchanged, not rewritten")
    else:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(new_text)
    check_full(out_path)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "check":
        check_full(a[1])
    elif len(a) in (3, 5) and a[0] == "merge":
        out = a[4] if len(a) == 5 and a[3] == "--out" else a[1]
        merge(a[1], a[2], out)
    else:
        print(__doc__); sys.exit(2)
