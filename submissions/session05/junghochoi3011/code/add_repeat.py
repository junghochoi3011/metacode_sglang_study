"""s05_onebatch.csv에 repeat 열(r1/r2)을 붙인다. run_name이 _r2로 끝나면 r2, 아니면 r1.

    python code/add_repeat.py results/s05_onebatch.csv
"""
import csv
import sys

path = sys.argv[1]
with open(path, newline="") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    row["repeat"] = "r2" if row["run_name"].endswith("_r2") else "r1"
fields = ["run_name", "repeat"] + [k for k in rows[0] if k not in ("run_name", "repeat")]
with open(path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
print(f"repeat 열 추가: {len(rows)}행 → {path}")
