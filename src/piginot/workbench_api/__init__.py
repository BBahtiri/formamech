"""HTTP API layer for the FormaMech Workbench (React app).

The modules here are framework-free except :mod:`piginot.workbench_api.app`,
which needs the optional ``workbench`` extra (FastAPI and uvicorn). Every
endpoint calls the same harness capabilities the CLI and MCP server use, so
the browser, agents and scripts see identical behaviour.
"""
