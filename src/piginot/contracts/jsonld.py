"""The one domain FormaMech's own JSON-LD terms live under.

The Credibility Passport, the project lineage and the PLM dossier each have
their own vocabulary below it (``<domain><name>/v1``), so a tool that loads them
together sees one publisher. The domain is part of the hashed documents: changing
it changes the hash of every new passport and dossier.
"""

from __future__ import annotations

from typing import Final

FORMAMECH_LD_DOMAIN: Final = "https://formamech.dev/schemas/"

__all__ = ("FORMAMECH_LD_DOMAIN",)
