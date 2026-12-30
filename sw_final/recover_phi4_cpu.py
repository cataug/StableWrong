import csv
import json
import re
import sqlite3
import hashlib
import shutil
from pathlib import Path
from collections import Counter
from datetime import datetime

ROOT = Path("STATS/V3")
DB = ROOT / "audit_llm.sqlite3"
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
BACKUP = Path("BACKUPS") / f"SWV3_PHI4_{STAMP}"
BACKUP.mkdir(parents=True, exist_ok=False)

LABELS = {"CORRECT", "INCORRECT", "UNCERTAIN"}

def section(name):
    print("\n" + "=" * 100)
    print(name)
    print("=" * 100, flush=True)

def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def recover(raw):
    """
    Strict first-line policy.

    Only an exact standalone verdict on the first
    non-empty line is accepted.

    Conflicting standalone verdicts are rejected.
    No reference answers, EM labels or detector
    scores are used.
    """
    lines = [
        line.strip()
        for line in str(raw or "").splitlines()
        if line.strip()
    ]

    if not lines:
        return None, "empty"

    first = lines[0].upper()

    if first not in LABELS:
        return None, "first_line_not_label"

    others = {
        line.upper()
        for line in lines[1:]
        if line.upper() in LABELS
    }

    if others - {first}:
        return None, "conflicting_verdicts"

    return first, "exact_first_line"

section("01. BACKUP ORIGINAL AUDIT")

assert DB.is_file(), DB

con = sqlite3.connect(DB)
con.row_factory = sqlite3.Row

backup_db = BACKUP / DB.name

with sqlite3.connect(backup_db) as dst:
    con.backup(dst)

for p in ROOT.iterdir():
    if p.is_file() and (
        p.suffix in {".csv", ".json", ".md"}
    ):
        shutil.copy2(p, BACKUP / p.name)

print("BACKUP:", BACKUP)
print("DATABASE SHA256:", sha256(backup_db))

section("02. ORIGINAL LABEL DISTRIBUTION")

def distribution():
    rows = con.execute("""
        SELECT judge, tag, label, status, COUNT(*) AS n
        FROM labels
        GROUP BY judge, tag, label, status
        ORDER BY judge, tag, label, status
    """).fetchall()

    for r in rows:
        print(dict(r))

    return [dict(r) for r in rows]

before = distribution()

n_before = con.execute(
    "SELECT COUNT(*) FROM labels"
).fetchone()[0]

assert n_before == 1528, (
    f"Unexpected audit size: {n_before}"
)

phi_before = con.execute("""
    SELECT COUNT(*) FROM labels
    WHERE judge='phi4'
""").fetchone()[0]

assert phi_before == 764

olmo_before = [
    tuple(r) for r in con.execute("""
        SELECT * FROM labels
        WHERE judge='olmo'
        ORDER BY audit_id
    """)
]

section("03. STRICT CPU RECOVERY")

rows = con.execute("""
    SELECT judge, audit_id, tag, raw,
           label, status, input_hash
    FROM labels
    WHERE judge='phi4'
      AND label='INVALID'
      AND status='length'
    ORDER BY tag, audit_id
""").fetchall()

print("RECOVERY CANDIDATES:", len(rows))

recovered = []
unresolved = []
reasons = Counter()
counts = Counter()

for i, r in enumerate(rows, 1):
    label, reason = recover(r["raw"])
    reasons[reason] += 1

    item = {
        "judge": r["judge"],
        "audit_id": r["audit_id"],
        "tag": r["tag"],
        "old_label": r["label"],
        "old_status": r["status"],
        "new_label": label or "INVALID",
        "recovery_reason": reason,
        "raw": r["raw"],
        "input_hash": r["input_hash"],
    }

    if label is not None:
        recovered.append(item)
        counts[(r["tag"], label)] += 1
    else:
        unresolved.append(item)

    if i % 100 == 0 or i == len(rows):
        print(
            f"[RECOVERY] {i}/{len(rows)} | "
            f"recovered={len(recovered)} | "
            f"unresolved={len(unresolved)}",
            flush=True
        )

print("\nRECOVERY REASONS:", dict(reasons))

for key, n in sorted(counts.items()):
    print(key, n)

section("04. RECOVERY PROVENANCE")

fields = [
    "judge", "audit_id", "tag",
    "old_label", "old_status",
    "new_label", "recovery_reason",
    "raw", "input_hash"
]

for filename, data in [
    ("phi4_recovered_PRIVATE.csv", recovered),
    ("phi4_unresolved_PRIVATE.csv", unresolved)
]:
    p = ROOT / filename

    with p.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)

    print(p, "rows=", len(data))

section("05. APPLY TRANSACTION")

try:
    con.execute("BEGIN IMMEDIATE")

    for r in recovered:
        cur = con.execute("""
            UPDATE labels
            SET label = ?
            WHERE judge = 'phi4'
              AND audit_id = ?
              AND label = 'INVALID'
              AND status = 'length'
        """, (
            r["new_label"],
            r["audit_id"]
        ))

        assert cur.rowcount == 1, r["audit_id"]

    n_after = con.execute(
        "SELECT COUNT(*) FROM labels"
    ).fetchone()[0]

    assert n_after == n_before

    olmo_after = [
        tuple(r) for r in con.execute("""
            SELECT * FROM labels
            WHERE judge='olmo'
            ORDER BY audit_id
        """)
    ]

    assert olmo_before == olmo_after, (
        "OLMo records unexpectedly changed"
    )

    # Verify that raw outputs and input hashes
    # were not modified for either judge.
    con.execute(
        "ATTACH DATABASE ? AS original",
        (str(backup_db.resolve()),)
    )

    changed_raw = con.execute("""
        SELECT COUNT(*)
        FROM main.labels a
        JOIN original.labels b
          ON a.judge=b.judge
         AND a.audit_id=b.audit_id
        WHERE a.raw IS NOT b.raw
           OR a.input_hash IS NOT b.input_hash
           OR a.status IS NOT b.status
           OR a.tag IS NOT b.tag
    """).fetchone()[0]

    assert changed_raw == 0

    con.commit()

except Exception:
    con.rollback()
    raise

section("06. RECOVERED LABEL DISTRIBUTION")

after = distribution()

remaining = con.execute("""
    SELECT COUNT(*) FROM labels
    WHERE judge='phi4' AND label='INVALID'
""").fetchone()[0]

valid = phi_before - remaining

summary = {
    "policy": "strict_first_line_v1",
    "post_hoc_parser_recovery": True,
    "original_status_preserved": True,
    "gpu_used": False,
    "backup": str(BACKUP),
    "backup_db_sha256": sha256(backup_db),
    "total_labels": n_after,
    "phi4_total": phi_before,
    "recovery_candidates": len(rows),
    "recovered": len(recovered),
    "unresolved_candidates": len(unresolved),
    "remaining_invalid": remaining,
    "valid_phi4": valid,
    "valid_phi4_fraction": valid / phi_before,
    "reasons": dict(reasons),
    "before": before,
    "after": after,
}

con.close()

p = ROOT / "PHI4_RECOVERY_REPORT.json"

p.write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

section("07. RECOVERY SUMMARY")

print("TOTAL PHI4:", phi_before)
print("RECOVERED:", len(recovered))
print("REMAINING INVALID:", remaining)
print("VALID COVERAGE:", f"{valid/phi_before:.2%}")
print("OLMO UNCHANGED: YES")
print("RAW OUTPUTS UNCHANGED: YES")
print("ORIGINAL GENERATION STATUS PRESERVED: YES")
print("REPORT:", p)
print("BACKUP:", BACKUP)
print("CPU RECOVERY COMPLETE")

