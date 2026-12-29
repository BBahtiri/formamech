# Check a new version of a part

You changed a part in CAD. Which of its requirements does it still meet, and what has to be solved or tested again?
`certify.check_revision_3d` answers that for a part that has a [design brief](design-brief-and-part-check.md), and
for its [requirement contract](requirement-contracts.md) if it has one.

It does this:

1. Meshes the new STEP file and finds which faces changed.
2. Puts the supports, loads, material and requirements of the old part onto the new one, in a folder of its own
   (`box_rev2`). The old version is not touched.
3. Checks the new shape where no saved result holds any more, and the old one too if it was never checked. A file
   that meshes to the same shape solves nothing new.
4. Says for each requirement, old against new: pass, review, fail, solve again or test needed.

| Requirement | Limit | Old | New | Change | Decision |
|---|---|---:|---:|---:|---|
| Largest displacement | at most 0.05 mm | 0.0233 mm | 0.0432 mm | +85.3% | Review |
| Mass | at most 200 g | 10 g | 8.04 g | -20.0% | Pass |
| Safety factor | at least 2 | 3.3 | 2.08 | -37.1% | Review |

## In the Workbench

Open **Certify**, then **Check a new version**, and choose the new CAD file. The result shows the table, the new
shape with its changed faces marked, and which earlier results still hold. The report downloads as Markdown.

## On the command line

```bash
formamech check-revision box_v2.step --project ./study --part box
```

`--project` is the project folder and `--part` the folder of the old version in it. The exit code says whether a
person has to look:

| Exit code | Meaning |
| ---: | --- |
| 0 | Every requirement passes, or what does not is named in `--allow`. |
| 3 | A requirement fails, needs review, a solve or a test, or the new part could not be loaded. |
| 2 or 1 | The check did not run. |

`--allow review` lets a version pass that only needs a review; `solve` and `test` work the same way, as in
`--allow review,solve`. A failed requirement is never allowed. `--json` prints the full result and
`--max-fem-solves` is how many solves the run has at least (default 64). `--stl-unit` gives the unit of an STL
file.

An agent calls the same capability, over MCP with `invoke_capability` or with
`formamech agent invoke certify.check_revision_3d`.

## What each decision means

| Decision | When |
| --- | --- |
| **Pass** | The requirement is met. |
| **Review** | It could not be proven, or the change used up more than half of the margin the old version had. Also for a quantity without a limit that got more than 10 % worse, and for quick answers where no quick model fits the new shape, and for stated faces whose size differs by more than a third. |
| **Fail** | It is outside its limit, or the part check refused the part. |
| **Solve again** | The old version had a result of its own (load cycles until it breaks, breaking load, quick answers for other loads) and the new one has none yet, with or without a limit on it. The check names the capability. Run it on the new folder, then run the check again. |
| **Test needed** | The sensor twin was calibrated on measured readings of the old shape. They do not carry over. Calibrating it on the new part clears this. |

The decision on the whole version is the worst of these.

## What carries over, and what stops the check

What the part has to do is always what the old version says: its loads, material, safety factor, load cycles and
requirement contract. A force, a support or a clamp stays on the faces that lie where they were. A face that was
split gets its share of the force by area. A pressure stays as stated, so on a face that got smaller it pushes with
less force than before. The table then shows both forces and marks them **Review**; if the load really is a force,
state it as a force on the part. The contract is written beside the new version as a new revision that says
it was carried. A contract that you set on the new folder yourself does not replace the part's: the check judges the
part's and marks the difference for review. A contract or a brief that was edited by hand stops the check.

When a held or loaded face is not where it was, for example because the part got longer, the result is **Blocked**
and only the mass is compared. FormaMech does not guess where the load goes now. State where the new folder is held
and loaded (on **Geometry** in the Workbench, or with `cad.set_design_brief_3d`), or pass `faces` to the capability,
and run the check again. Only the faces are taken from that: the total loads have to be the old ones, or the result
stays Blocked. If the part really has to carry something else now, change the brief of the old version.

Faces that you state this way are kept for that folder until the supports or loads of the old version change. After
such a change the faces are carried over again, or you state them again. Where the stated faces are much smaller or
larger than the old ones, for example because one of two pressure faces was left out, the result is **Review** and
says which. Once you accept such a version, give its folder as the part for the next check.

A changed shape can change the stress anywhere, so no solved value of the old shape is reused for the new one.

## In CI

Keep the project folder with the part in your repository. A pull request that changes the STEP file then gets the
table in its summary, and fails when something needs a person:

```yaml
name: Check the part
on:
  pull_request:
    paths: ["cad/box.step", "study/**"]

jobs:
  revision:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
      - uses: actions/setup-python@v6
        with:
          python-version: "3.12"
      - run: sudo apt-get update && sudo apt-get install -y libglu1-mesa
      # Until the next release, install from GitHub.
      - run: pip install "formamech[verify,cad-gpl] @ git+https://github.com/BBahtiri/formamech"
      - run: |
          set -o pipefail
          formamech check-revision cad/box.step --project study --part box | tee -a "$GITHUB_STEP_SUMMARY"
```

When a version is accepted, make its folder (`box_rev2`) the one the next run compares with: pass it as `--part`.

## Limits

- One part under the loads of its brief. It does not check assemblies or contact.
- The values are numerical agreement with FEM on two meshes. They are not a physical test or a release approval.
- Fatigue life and breaking load are not solved by the check; it says when they have to be.
