# FormaMech Workbench design language

Based on the Linear `DESIGN.md` from [VoltAgent/awesome-design-md](https://github.com/VoltAgent/awesome-design-md), used as reference material and adapted for an engineering tool. Tokens live in `src/theme/linear.css` as CSS variables. Components use only the semantic names, so another theme is one new file with the same variable names.

## Principles

- Dark by default; the canvas is never pure black. A light variant derives from the same tokens (`data-mode="light"`).
- Hairline 1px borders and a four-step surface ladder (canvas, surface-1, 2, 3), used in order. No drop shadows, gradients or spotlight cards.
- One accent (`--accent`), used only for the primary action, focus rings, links and running state. One primary button per view.
- Colour carries meaning only on trust badges: Certified, Held out, Fell back to FEM, Refused, Not verified.
- Lead with the real artefact (viewer, plot, result), not prose. Empty states give one sentence and one next action.
- Show cost before a run (`CostChip`) and the epistemic scope with every result (`EpistemicBanner`).
- Numbers, units, hashes and residuals are set in the mono face.

## Tokens (dark)

| Token | Value | Use |
|---|---|---|
| `--canvas` | `#010102` | App background, rail, top bar |
| `--surface-1` / `-2` / `-3` / `-4` | `#0f1011` / `#141516` / `#18191a` / `#191a1b` | Cards and inputs / selected and hovered / dropdowns / deepest |
| `--hairline` (`-strong`) | `#23252a` (`#34343a`) | Borders and dividers |
| `--ink` / `-muted` / `-subtle` / `-tertiary` | `#f7f8f8` / `#d0d6e0` / `#8a8f98` / `#62666d` | Text ladder |
| `--accent` (`-hover`, `-pressed`) | `#5e6ad2` (`#828fff`, `#5e69d1`) | Primary action, focus, links |
| `--success` | `#27a644` | Completed and certified |

Spacing is a 4px base (4, 8, 12, 16, 24, 32, 48). Radii: 4, 6, 8 (buttons and inputs), 12 (cards), pill (badges only, never CTAs). Type: Inter 400/500/600 and JetBrains Mono, bundled locally (no network fonts).

## Extensions beyond the Linear file

The source file does not define these, so they are explicit here and kept restrained: `--warning`, `--danger` and their tints for trust states, light-mode values, form validation styling, the navigation rail, the command palette, schema-form styling, and cost chips.

## Components (`src/kit`)

`Button`, `Card`, `StatusBadge`, `Stat`, `EmptyState`, `CostChip`, `EpistemicBanner`, `ReceiptChip`, `Spinner`, `Kbd`. Open `/kit` in the running app for the visual reference.
