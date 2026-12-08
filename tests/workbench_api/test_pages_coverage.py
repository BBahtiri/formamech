"""Every registered harness capability must belong to a Workbench page."""

from __future__ import annotations

from piginot.harness.catalog import build_default_registry
from piginot.workbench_api.pages import PAGES, page_catalog, page_for


def test_every_capability_has_a_page() -> None:
    page_ids = {pid for pid, _, _ in PAGES}
    unmapped = []
    for cap in build_default_registry().list_capabilities():
        page = page_for(str(cap["name"]))
        if page is None or page not in page_ids:
            unmapped.append(cap["name"])
    assert not unmapped, (
        "capabilities without a Workbench page (add them to "
        f"piginot/workbench_api/pages.py): {unmapped}"
    )


def test_page_catalog_is_ordered_and_unique() -> None:
    ids = [p["id"] for p in page_catalog()]
    assert len(ids) == len(set(ids))
    assert ids[0] == "geometry"
