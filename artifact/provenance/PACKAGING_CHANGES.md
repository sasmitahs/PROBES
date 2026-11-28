# Packaging-only changes

The research workspace and the read-only attachment were not edited.
`source_manifest.json` records source locations, byte sizes, original
hashes, and editor-history recovery details. Paths in it identify
provenance and are not portable execution requirements.

## Recovered source

Thirty Chen-related text files were recovered from editor history.
Where a frozen experiment protocol provided a hash, recovery required an
exact match. In particular:

| File | Original SHA-256 |
|---|---|
| `engine.py` | `c69eb0a496d4dd4cabdd7f2733dbd8a149311d3d2899570525012482ba2eb975` |
| `prepare.py` | `2f6efe6650a6c70512b01826ca9f91598521be2b56d425f759f800b066b5258c` |

Recovered files without a known frozen hash are recorded as history
recoveries, not claimed to be the exact final registered version.
No deleted code was guessed or recreated from a paper description.

## Portable dataset preparation

Only the packaged copy of the recovered `prepare.py` was changed:

- The external loader and source/snapshot locations point inside this artifact.
- The included Appliances and Covertype source files are reused.
- California's official archive is downloaded with curl, checked against
  the pinned scikit-learn checksum, and used to populate the pinned
  scikit-learn loader's cache. This avoids the local Python TLS trust-store
  failure without disabling certificate verification.

Feature transformations, row sampling, random seeds, normalization,
algorithm parameters, and table targets were not changed. Regenerated
snapshots support the recorded prediction replays; D6 also matches the
frozen whole-file snapshot hash.

## New entry points

Top-level runtime, preparation, audit, replay, fresh-run, grid, test,
isolation, and integrity scripts are new artifact infrastructure.
The fresh runner uses explicitly new validation noise seeds and never
claims those are the original table-generation seeds.

The original experiment scripts and source hashes are retained for
provenance, not falsely relabeled as universally portable archived jobs.
Archived scripts may require old scheduler files or machine paths; use
the top-level commands.

## Manuscript handling

`paper/main.tex` is byte-identical to the supplied attachment. Four table
images were copied from the associated current manuscript directory; the
attachment itself contained no binary images. Their editable table
sources are included. Exact agreement with an unprovided accepted PDF
has not been certified.

`paper/build.tex` makes the black revision macro paragraph-safe under the
available LaTeX version. It changes no scientific text, table value, or
algorithm. The manuscript's anonymous heading, font fallbacks, and layout
warnings are retained and disclosed.

## Evidence policy

No missing measurement is synthesized from a printed table.
Original raw measurements, historical summaries, regenerated OLS anchors,
and alternate-run evidence are distinguished in the cell-level audit.
Missing evidence and disagreements are not converted into passes.
