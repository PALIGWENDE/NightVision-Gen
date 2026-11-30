import json

from nightvision.data.exdark import load_image_metadata
from nightvision.reporting import (
    LOL_COLUMNS,
    breakdown_table,
    build_markdown,
    comparison_table,
    load_reports,
    utility_table,
)


def _exdark(method, m, r, lighting=None):
    report = {
        "method": method,
        "dataset": "ExDark-subset",
        "summary": {"mAP@0.5": m, "recall@0.5": r, "seconds": 0.1},
    }
    if lighting:
        report["per_lighting"] = lighting
    return report


def test_comparison_table_bolds_best():
    reports = [
        {"method": "clahe", "dataset": "LOL-test", "summary": {"psnr": 18.0, "lpips": 0.3}},
        {"method": "model_c", "dataset": "LOL-test", "summary": {"psnr": 22.5, "lpips": 0.2}},
    ]
    table = comparison_table(reports, LOL_COLUMNS)
    assert "**22.50**" in table
    assert "**0.200**" in table
    assert "–" in table  # ssim absent


def test_utility_table_deltas():
    reports = [_exdark("sombre", 0.40, 0.50), _exdark("model_c", 0.45, 0.48)]
    table = utility_table(reports)
    assert "+0.050" in table and "-0.020" in table


def test_utility_table_without_reference():
    assert "Pas de rapport" in utility_table([_exdark("gamma", 0.1, 0.1)])


def test_breakdown_table():
    reports = [
        _exdark("sombre", 0.4, 0.5, {"Low": {"mAP@0.5": 0.2, "recall@0.5": 0.3, "n": 10}}),
        _exdark("model_c", 0.5, 0.5, {"Low": {"mAP@0.5": 0.3, "recall@0.5": 0.4, "n": 10}}),
    ]
    table = breakdown_table(reports, "per_lighting")
    assert "| Low | 10 | 0.200 | 0.300 |" in table
    assert "Pas de métadonnées" in breakdown_table(reports, "per_scene")


def test_load_and_build(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps(_exdark("sombre", 0.4, 0.5)), encoding="utf-8")
    markdown = build_markdown(load_reports(tmp_path))
    assert "# Résultats NightVision Gen" in markdown
    assert "Aucun rapport LOL" in markdown


def test_load_image_metadata(tmp_path):
    path = tmp_path / "imageclasslist.txt"
    path.write_text(
        "Name | Class | Light | In/Out | Train/Val/Test\n"
        "2015_00001.png 1 2 1 1\n"
        "2015_00002.png 1 10 2 3\n",
        encoding="utf-8",
    )
    meta = load_image_metadata(path)
    assert meta["2015_00001.png"].lighting == "Ambient"
    assert not meta["2015_00001.png"].outdoor
    assert meta["2015_00002.png"].lighting == "Twilight"
    assert meta["2015_00002.png"].outdoor and meta["2015_00002.png"].split == 3
