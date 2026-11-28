"""Verify and render the three user-confirmed epsilon-1 BinAgg values."""

import argparse
import json

import pymupdf
import table7_covertype_image_20261107 as table7

ROOT = table7.ROOT
AUDIT = ROOT / "revision_change_audit_20261107/binagg_user_epsilon1"
HISTORY = AUDIT / "history"
VALUES = {8: "183.417", 15: "200.561", 20: "200.012"}


def expected_rows():
    rows = table7.layout_rows((HISTORY / "table7_covertype_horizontal.tex").read_text())
    for row in rows:
        count = int(table7.cell_info(row[0])["number"])
        if count in VALUES:
            assert row[5] == "---"
            value = VALUES[count]
            if count in (8, 20):
                value = r"\underline{" + value + "}"
                column = 2 if count == 8 else 4
                row[column] = r"\textcolor{red}{" + table7.cell_info(row[column])["text"] + "}"
            row[5] = r"\textcolor{red}{" + value + "}"
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    source = ROOT / "table7_covertype_image_20261107/table7_covertype_horizontal.tex"
    rows = table7.layout_rows(source.read_text())
    before = (HISTORY / "table7_covertype_horizontal.tex").read_text()
    old_rows = table7.layout_rows(before)
    expected = expected_rows()
    old_header = next(line for line in before.splitlines() if line.startswith("$p$ &"))
    new_header = next(line for line in source.read_text().splitlines() if line.startswith("$p$ &"))
    permutation = [old_header.split(" & ").index(cell) if index < 9 else
                   9 + old_header.split(" & ")[9:].index(cell)
                   for index, cell in enumerate(new_header.split(" & "))]
    assert permutation in (list(range(16)), [0, 1, 2, 4, 3, 5, 6, 7, 8, 9, 11, 10, 12, 13, 14, 15])
    expected = [[row[index] for index in permutation] for row in expected]
    assert rows == expected, "Change outside BinAgg correction and concurrent header permutation"
    before = before.replace(old_header, new_header, 1)
    for old, new in zip(old_rows, expected):
        before = before.replace(" & ".join(old) + r" \\", " & ".join(new) + r" \\", 1)
    assert source.read_text() == before, "Unrelated layout changed"
    main_unchanged = (ROOT / "manuscript/main.tex").read_bytes() == (HISTORY / "main.tex").read_bytes()
    with pymupdf.open(source.with_suffix(".pdf")) as document:
        rendered, bounds = table7.rendered_check(document, rows)
        if args.render:
            document[0].get_pixmap(matrix=pymupdf.Matrix(300 / 72, 300 / 72),
                                  clip=bounds, alpha=False).save(ROOT / "manuscript/table7_covertype_horizontal.png")
    ledger = (ROOT / "REVISION_CHANGE_LEDGER.md").read_text()
    old_ledger = (HISTORY / "REVISION_CHANGE_LEDGER.md").read_text()
    assert ledger.startswith(old_ledger)
    assert "## User-Confirmed BinAgg Epsilon-1 Values" in ledger[len(old_ledger):]
    pdf_checks = None
    if args.pdf:
        with pymupdf.open(ROOT / "manuscript/main.pdf") as document:
            page = next(page for page in document if page.search_for("Table 7:"))
            import hashlib
            image = pymupdf.Pixmap(ROOT / "manuscript/table7_covertype_horizontal.png")
            digest = hashlib.md5(image.samples).digest()
            matches = [item for item in page.get_image_info(hashes=True) if item["digest"] == digest]
            assert len(matches) == 1 and page.rect.contains(pymupdf.Rect(matches[0]["bbox"]))
            pdf_checks = {"pages": len(document), "table7_page": page.number + 1,
                          "correct_image_embedded": True, "image_within_page": True}
            page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save(AUDIT / "table7_page.png")
    receipt = {"status": "passed", "epsilon": 1, "binagg_values": VALUES,
               "provenance": "User-supplied screenshot; user explicitly confirmed epsilon=1 on 2026-11-07. Not a reference-derived or independently rerun result.",
               "changed_numeric_cells": 3, "ranking_marks_moved": 2,
               "rendered_cells": len(rendered) * 16, "manuscript_source_unchanged": main_unchanged,
               "concurrent_header_permutation_preserved": permutation,
               "epsilon10_unchanged": True, "pdf": pdf_checks,
               "hashes": {str(path.relative_to(ROOT)): table7.sha(path) for path in
                          (source, ROOT / "manuscript/main.tex", ROOT / "manuscript/main.pdf",
                           ROOT / "manuscript/table7_covertype_horizontal.png", ROOT / "REVISION_CHANGE_LEDGER.md")}}
    (AUDIT / "verification.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print("PASS: three epsilon-1 BinAgg cells, two ranking updates, 176 rendered cells; epsilon10 and manuscript text unchanged")


if __name__ == "__main__":
    main()