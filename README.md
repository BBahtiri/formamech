# FormaMech

**Engineering AI that knows when to trust itself.**

[![PyPI](https://img.shields.io/pypi/v/formamech?color=1648c7)](https://pypi.org/project/formamech/) [![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)](pyproject.toml) [![MIT License](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE) [![Read the limitations](https://img.shields.io/badge/read-limitations-d29922)](docs/limitations.md)

[Try it](#try-it) · [Workbench](#open-the-workbench) · [Your own work](#use-it-on-your-own-work) · [Install](#install) · [Solvers and files](#solvers-and-files) · [Documentation](docs/index.md)

FormaMech is an open-source tool for engineers who simulate the same part again and again. It learns how your part responds, checks itself against finite element (FEM) solves on cases it has not seen, and then answers new loads in milliseconds. What it cannot vouch for, it solves or refuses. It runs on your own machine.

<p><img src="https://raw.githubusercontent.com/BBahtiri/formamech/main/docs/assets/workbench/workbench-answer-hero.png" alt="FormaMech Workbench: a load set with sliders, the safety factor, peak stress and displacement each with an error band, and the stress on a bracket" width="760"></p>

## Try it

A trained model of a notched plate ships with the repository. You need Python 3.11 to 3.13 and Git, but no CAD tools and no training.

```bash
git clone https://github.com/BBahtiri/formamech.git
cd formamech
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[runtime]"
python -m examples.first_prediction
```

The script asks the model twice, once inside the range it was checked on and once outside:

```text
notched plate stretched to strain 0.15: answered
  peak stress   230 MPa
  error bound   peak 5.5%, displacement 0.6% (for at least 90 % of requests like the test cases)
  claim level   DEVELOPMENT_VERIFIED
notched plate stretched to strain 0.30: refused (PARAMETER_OUT_OF_BOUNDS), no numbers returned
```

The claim level says how far the checking got. This model is only `DEVELOPMENT_VERIFIED`: on the held-back cases its stress error was about 6 %, above the 5 % target. The DogBone model that ships beside it passed that final test and is `HOLDOUT_VERIFIED` ([benchmarks](docs/benchmarks.md)). Both levels mean agreement with FEM, not with physical tests. The [user guide](docs/user-guide.md) shows the same calls as plain `formamech` commands.

## Does it hold up?

A rubber bracket was asked 200 new loads in a repeatable study ([how well it does](docs/quick-answers.md#how-well-it-does)). You can [replay every load in your browser](https://bbahtiri.github.io/formamech/) without installing anything; the page shows saved results.

| | Result |
| --- | --- |
| Loads answered by the model | 159 of 200 |
| Loads sent to the solver instead | 41 |
| Answered peak stresses inside the error band | 159 of 159 |
| Answered displacements inside the error band | 158 of 159 |
| Time per answer, against a solve | about 10 ms, against 0.3 to 0.5 s |

These are the rubber results; the study also has a stiffer part and self-heating. A band is built to hold for at least 90 % of loads like these, so expect a miss now and then. It is measured against the solver on the same mesh, not against a test in the lab. Teaching the part and measuring the band cost a few dozen solves first, so this pays off when you ask many loads of one part.

## Open the Workbench

The Workbench is a browser app for people who would rather not start from a terminal.

```bash
python -m pip install -e ".[verify,cad-gpl,workbench]"
formamech ui
```

It opens in your browser. Add the sample block, then run a stress analysis. The other pages cover material, surrogate, design, validation, certification, robotics and export ([Workbench guide](docs/workbench.md)).

Meshing 3D parts uses Gmsh, which is GPL licensed, so you opt into it with `cad-gpl`. FormaMech itself is MIT. On Linux you may also need `libglu1-mesa`.

## Use it on your own work

| You have | Start here |
| --- | --- |
| A part you keep simulating | [Teach the solver your part](docs/teach-the-solver.md), then [try other loads without a solve](docs/quick-answers.md) |
| A part and a limit it must meet | [Design brief and part check](docs/design-brief-and-part-check.md) |
| A part whose CAD you changed | [Check the new version](docs/cad-revisions.md) against what the old one had to do |
| A 2D profile or a 3D STEP file | [Your own 2D CAD](docs/campaigns/own-cad-workflow.md) or the [3D workflow](docs/workflow_3d.md) |
| A model you trained elsewhere, for example with PhysicsNeMo | [Qualify it against your reference results](docs/epistemic-assurance.md#3-model-agnostic-external-surrogate-qualification) |
| Physical test data | [Validate against experiments](docs/real-world-validation.md) |
| A robot | [Bring your own robot](docs/bring-your-own-robot.md) |
| An AI agent such as Claude or Cursor | [Agents and MCP](docs/agents.md) |

[Everything FormaMech can do](docs/capabilities.md) lists the physics, the material models and the guides. [Validation studies](docs/validation.md) has the results on public data.

## Install

The latest release is older than this page. Pick the one you need:

| | From source (`main`) | From PyPI (release 0.4.0) |
| --- | --- | --- |
| Browser Workbench | yes, extra `workbench` | no, it has the classic Streamlit interface, extra `ui` |
| Shipped models and examples | yes | no |
| Guides linked on this page | match | may describe newer features |

```bash
pip install "formamech[all-mit]"       # the 0.4.0 release
pip install "formamech[all-mit,ui]"    # the release with its classic interface
```

All extras, Windows notes and meshing are in [installation](docs/installation.md). [CHANGELOG.md](CHANGELOG.md) lists what is not released yet.

## Solvers and files

<!-- solver-table:start (python scripts/sync_doc_facts.py) -->
| Solver | FormaMech reads | FormaMech writes | FormaMech runs it |
| --- | --- | --- | --- |
| CalculiX | `.inp` mesh with `.frd` results | `.inp` input file, for its own reference solves | **yes**, as the reference solver (install it yourself) |
| Abaqus | `.inp` mesh with results as CSV or JSON (not `.odb`) | shares the CalculiX writer, not tested in Abaqus | no, the adapter has not been tested against it |
| Ansys | `.cdb` mesh with results as CSV or JSON (Python only) | no | no, the adapter is not written yet |
| LS-DYNA | `.k` mesh with results as CSV or JSON (Python only) | no | no |
| Nastran | `.bdf` mesh with results as CSV or JSON | no | no |
| DOLFINx | no | no | no, the adapter is not written yet |
<!-- solver-table:end -->

Results and models also leave as VTU/PVD, glTF, USD, FMU, ONNX, C99 and UMAT, and robots as URDF, MJCF, USD and ROS 2 files. CAD comes in as STEP, DXF or STL. Details are in [compatibility](docs/compatibility.md).

## How it fits together

The Workbench, the MCP server for AI agents, `formamech agent` on the command line, the HTTP API and the Python SDK go through one harness. They all run the same 147 capabilities, under the same budgets, and leave the same receipts in a tamper-evident log.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BBahtiri/formamech/main/docs/assets/architecture/formamech-architecture-dark.svg">
  <img alt="FormaMech architecture: the Workbench, the formamech CLI, the MCP server, the REST API and the Python SDK all call one Agent Harness. The harness checks budgets and the mesh circuit breaker, writes a SHA-256 receipt to the session ledger and dispatches through the capability registry to the engine packages: CAD and geometry, materials and physics, FEM solvers, design optimisation, operators and training, verified bundles, the serving funnel, certify and qualify, the Sensor Twin, V&amp;V 10 validation, robotics, and export and governance." src="https://raw.githubusercontent.com/BBahtiri/formamech/main/docs/assets/architecture/formamech-architecture-light.svg" width="100%">
</picture>

[Architecture and lineage](docs/architecture.md) explains each layer.

## Limits

- "Verified" means agreement with a declared FEM model inside a declared geometry, material and load range. Physical validation is tracked separately, after ASME V&V 10.
- A newly trained model is `NOT_VERIFIED` until you qualify it.
- Contact between several bodies with friction, and self-contact, exist in the library but are not part of the verified interface.
- Read [the limitations](docs/limitations.md) before you use a number for a decision.

## Cite

```bibtex
@misc{bahtiri_formamech,
  author  = {Bahtiri, Betim},
  title   = {{FormaMech}},
  year    = {2026},
  version = {0.4.0},
  url     = {https://github.com/BBahtiri/formamech}
}
```

Record the output of `formamech --version` and `git rev-parse HEAD` with your results. [CITATION.cff](CITATION.cff) has the same metadata.

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md). FormaMech is [MIT licensed](LICENSE); [third-party licenses](THIRD_PARTY_LICENSES.md) describes what each extra brings in. FormaMech does not claim a faithful reproduction of GNOT, GINO or GINOT. The `piginot` command and imports remain as compatibility aliases.
