# Assumptions

Choices that the paper (not yet available to us) or CLAUDE.md does not specify.

## Phase 1: data
- Sheet used: `All Raw Data`, the only sheet in Supplementary data 1.
- Censored values: `>X`, `<X`, `>=X`, `<=X` become X (AFP 2, CA125 2, CA19-9 10 values).
- Stray tabs and spaces are stripped before converting to numbers.
- The authors' own 235/114 train/test split (Supplementary data 4 and 5) is not used;
  CLAUDE.md's 279/70 split with seed 42 is used instead.
- `split.json` stores SUBJECT_IDs sorted ascending; rows are ordered by SUBJECT_ID when loaded.

## Environment
- Built and tested on Linux, Python 3.12.3, CPU. `requirements.txt` pins `tensorflow-cpu`,
  which is also available on Windows. On Windows, plain `tensorflow` (same version) works too.
