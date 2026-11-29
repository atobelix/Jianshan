"""Read-only quality gate & static verifier for Jianshan iOS project.
Strictly follows Conex anti-laziness & anti-overengineering guardrails:
  1. Verifies NMEA-0183 XOR checksums without mutating files.
  2. Validates all JSON asset/geoid files.
  3. Checks balanced delimiters across all .swift and .metal files.
  4. Audits for hollow placeholders (TODO/FIXME/fatalError stubs/demo terrain/fake samples).
  5. Enforces file line-count discipline (UI <= 500 lines, ViewModels <= 400 lines).
  6. Confirms all Swift Package paths declared in project.yml exist.
"""
import json
import pathlib
import re
import sys

root = pathlib.Path(__file__).resolve().parent.parent
failures: list[str] = []

# 1. Read-only NMEA-0183 checksum validation
nmea_path = root / "Jianshan" / "Resources" / "MockData" / "sample_rtk.nmea"
nmea_count = 0
for idx, raw in enumerate(nmea_path.read_text(encoding="utf-8").splitlines(), start=1):
    line = raw.strip()
    if not line:
        continue
    nmea_count += 1
    if not line.startswith("$") or "*" not in line:
        failures.append(f"NMEA line {idx}: malformed sentence")
        continue
    body, cs = line[1:].split("*", 1)
    xor = 0
    for b in body.encode("ascii"):
        xor ^= b
    if f"{xor:02X}" != cs.upper():
        failures.append(f"NMEA line {idx}: checksum mismatch (expected {xor:02X}, got {cs})")
print(f"[CHECK] NMEA sentences verified: {nmea_count}")

SKIP_ROOT_DIRS = {"reference", "Vendor", ".build", ".git", "DerivedData", "dist", "build"}


def should_skip(path: pathlib.Path) -> bool:
    rel_parts = path.relative_to(root).parts
    return any(part in SKIP_ROOT_DIRS for part in rel_parts)


# 2. JSON validation
json_files = [jf for jf in sorted(root.rglob("*.json")) if not should_skip(jf)]
for jf in json_files:
    try:
        json.loads(jf.read_text(encoding="utf-8"))
    except Exception as exc:
        failures.append(f"JSON invalid in {jf.relative_to(root)}: {exc}")
print(f"[CHECK] JSON files validated: {len(json_files)}")

# 3. Delimiter balance + hollow placeholder audit + line count gate
FORBIDDEN_PATTERNS = [
    (re.compile(r"\bTODO\b|\bFIXME\b"), "Unresolved TODO/FIXME marker"),
    (re.compile(r"loadDemoTerrainIfNeeded"), "Fake demo terrain placeholder"),
    (re.compile(r"addSampleControlPoint"), "Hardcoded fake GCP generator"),
    (re.compile(r"fatalError\s*\(\s*\"[^\"]*not implemented", re.I), "Hollow fatalError stub"),
]

code_files = [
    cf for cf in sorted(list(root.rglob("*.swift")) + list(root.rglob("*.metal")))
    if not should_skip(cf)
]
for cf in code_files:
    rel = cf.relative_to(root)
    text = cf.read_text(encoding="utf-8")
    line_count = len(text.splitlines())

    # Line count gate for Features UI & ViewModels
    if rel.parts[0] == "Jianshan" and len(rel.parts) > 1 and rel.parts[1] == "Features":
        limit = 400 if "ViewModel" in cf.name else 500
        if line_count > limit:
            failures.append(f"{rel}: {line_count} lines exceeds limit ({limit})")

    # Placeholder audit (skip test files)
    if rel.parts[0] != "Tests":
        for pat, desc in FORBIDDEN_PATTERNS:
            if pat.search(text):
                failures.append(f"{rel}: {desc}")

    # Balanced delimiter check (tokenize strings & comments in one pass so URLs like http:// in strings stay intact)
    token_re = re.compile(r'"""[\s\S]*?"""|"(?:\\.|[^"\\])*"|/\*[\s\S]*?\*/|//[^\n]*')
    cleaned = token_re.sub("", text)
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    for ch in cleaned:
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack[-1] != pairs[ch]:
                failures.append(f"{rel}: unmatched delimiter '{ch}'")
                break
            stack.pop()
    if stack:
        failures.append(f"{rel}: unclosed delimiter '{stack[-1]}'")

print(f"[CHECK] Swift/Metal files audited: {len(code_files)}")

# 4. Verify all local package paths in project.yml exist
yml_text = (root / "project.yml").read_text(encoding="utf-8")
pkg_paths = re.findall(r"path:\s*(Packages/[A-Za-z0-9_]+)", yml_text)
for p in pkg_paths:
    if not (root / p / "Package.swift").exists():
        failures.append(f"project.yml references missing package: {p}")
print(f"[CHECK] Local Swift Packages verified: {len(pkg_paths)}")

if failures:
    print(f"\n[FAIL] {len(failures)} gate violation(s) found:")
    for item in failures:
        print("  -", item)
    sys.exit(1)

print("\n[PASS] All quality gates passed with 0 violations.")
sys.exit(0)
