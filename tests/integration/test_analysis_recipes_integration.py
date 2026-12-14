"""The SQLite provenance recipe of ``test_analysis_recipes`` against an installed *httk-store*."""

import importlib.util
import json
from pathlib import Path

import httk.store  # noqa: F401  (the store recipe imports it)
import pytest
from test_analysis_recipes import _command, _csv


def test_real_sqlite_reopen(tmp_path: Path) -> None:
    if importlib.util.find_spec("sqlalchemy") is None:
        pytest.skip("optional httk-store[db] is not installed")
    source = tmp_path / "scan.csv"
    _csv(source, ("volume_angstrom3", "energy_eV"), [(v, 0.01 * (v - 10) ** 2) for v in (8, 9, 10, 11, 12, 13)])
    summary = tmp_path / "fit.json"
    _command("volume_scan.py", source, summary)
    stored = json.loads(_command("store_analysis.py", summary, tmp_path / "analysis.sqlite").stdout)
    assert stored["record_id"] and stored["run_id"] and len(stored["file_ids"]) == 1
    fit = json.loads(summary.read_text(encoding="utf-8"))["result"]
    # Keyed by binding field name; the example verifies each record after reopening the store.
    assert sorted(stored["properties"]) == [
        "bulk_modulus",
        "bulk_modulus_derivative",
        "equilibrium_energy",
        "equilibrium_volume",
        "rmse",  # a TotalEnergyRmseRecord statistic of total_energy
    ]
    assert stored["properties"]["bulk_modulus"] == fit["bulk_modulus"]
    assert stored["properties"]["rmse"] == fit["rmse"]
    # Typed records are served: the example filters on one and finds its stored record.
    assert stored["filter"]["query"] == "_httk_equilibrium_volume IS KNOWN"
    assert len(stored["filter"]["matched_ids"]) == 1
    linked = json.loads(
        _command(
            "store_analysis.py",
            summary,
            tmp_path / "analysis.sqlite",
            "--source-id",
            "workspace:job",
            "--upstream-run-id",
            stored["run_id"],
        ).stdout
    )
    reformatted = tmp_path / "fit_pretty.json"
    reformatted.write_text(json.dumps(json.loads(summary.read_text(encoding="utf-8")), indent=2), encoding="utf-8")
    again = json.loads(_command("store_analysis.py", reformatted, tmp_path / "analysis.sqlite").stdout)
    assert again["run_id"] == stored["run_id"]
    assert linked["record_id"] == stored["record_id"]
    assert linked["run_id"] != stored["run_id"]
