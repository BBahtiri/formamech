"""FormaMech 2.0 Sensitivity MCP Oracle & Stateless Streamable HTTP Transport (W1.2)."""

from piginot.mcp.brep_sensitivity import (
    BREP_SENSITIVITY_SCHEMA,
    BRepSensitivityReport,
    FaceSensitivityRecord,
    compute_3d_face_sensitivities,
)
from piginot.mcp.http_transport import (
    FormaMechMcpHttpServer,
    create_mcp_http_server,
    serve_mcp_http,
)
from piginot.mcp.oracle_profile import (
    ORACLE_TOOL_NAMES,
    build_oracle_tool_specs,
)

__all__ = (
    "BREP_SENSITIVITY_SCHEMA",
    "ORACLE_TOOL_NAMES",
    "BRepSensitivityReport",
    "FaceSensitivityRecord",
    "FormaMechMcpHttpServer",
    "build_oracle_tool_specs",
    "compute_3d_face_sensitivities",
    "create_mcp_http_server",
    "serve_mcp_http",
)
