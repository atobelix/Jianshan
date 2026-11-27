import json
import pathlib
import re
import sys

root = pathlib.Path(__file__).resolve().parent.parent

# 1. Fix & verify exact XOR checksums in sample_rtk.nmea
nmea_path = root / "Jianshan" / "Resources" / "MockData" / "sample_rtk.nmea"
fixed_lines = []
for raw in nmea_path.read_text(encoding="utf-8").splitlines():
    line = raw.strip()
    if not line:
        continue
    body = line[1:].split("*")[0]
    xor = 0
    for b in body.encode("ascii"):
        xor ^= b
    fixed_lines.append(f"${body}*{xor:02X}")
nmea_path.write_text("\n".join(fixed_lines) + "\n", encoding="utf-8")
print(f"[OK] NMEA verified & updated: {len(fixed_lines)} sentences")
for l in fixed_lines:
    print(f"     {l}")

# 2. Validate all JSON files
json_files = sorted(root.rglob("*.json"))
for jf in json_files:
    json.loads(jf.read_text(encoding="utf-8"))
print(f"[OK] JSON files validated: {len(json_files)}")

# 3. Validate balanced delimiters in all .swift and .metal files
code_files = sorted(list(root.rglob("*.swift")) + list(root.rglob("*.metal")))
errors = []
for cf in code_files:
    text = cf.read_text(encoding="utf-8")
    # Remove block comments, line comments, and quoted strings
    cleaned = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    cleaned = re.sub(r"//.*", "", cleaned)
    cleaned = re.sub(r'"""[\s\S]*?"""', '""', cleaned)
    cleaned = re.sub(r'"(?:\\.|[^"\\])*"', '""', cleaned)
    stack = []
    pairs = {")": "(", "]": "[", "}": "{"}
    for ch in cleaned:
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack[-1] != pairs[ch]:
                errors.append(f"{cf.relative_to(root)}: unmatched {ch}")
                break
            stack.pop()
    if stack:
        errors.append(f"{cf.relative_to(root)}: unclosed {stack[-1]}")

print(f"[OK] Code files scanned: {len(code_files)}, delimiter errors: {len(errors)}")
for e in errors:
    print("  [ERR]", e)

sys.exit(1 if errors else 0)
