# FormaMech Workbench (React)

Project-centred browser app over the FormaMech capability API. Every harness capability is reachable through a form generated from its JSON Schema; purpose-built pages replace generated forms where it matters.

```bash
pip install -e ".[workbench]"
npm --prefix frontend/workbench ci
npm --prefix frontend/workbench run build     # writes src/formamech/_workbench_assets
formamech workbench --workspace ./study       # prints a URL with a one-time session token
```

Development with hot reload: run `formamech workbench --no-auth --no-open` and, in another shell, `npm --prefix frontend/workbench run dev` (Vite proxies `/api` to port 8765).

- API: `src/piginot/workbench_api/` (FastAPI). Binds to loopback, requires a session token, confines paths to the project, runs long capabilities as serial background jobs.
- Page ownership of every capability: `src/piginot/workbench_api/pages.py`. A test fails when a registered capability has no page.
- Endpoint contract: `src/api/endpoints.ts` is checked against the server's OpenAPI document by `tests/workbench_api/test_frontend_contract.py`.
- Design language: `DESIGN.md`.

## Replay of the bracket study

`src/replay` is a second page, without a server: it replays the saved rubber bracket study
(`docs/assets/validation/part_answers_replay.json`) with the Workbench's viewer and cards.
`npm run dev:replay` serves it and `npm run build:replay` writes it as one file,
`dist-replay/index.html`, which `.github/workflows/pages.yml` publishes to GitHub Pages.
