import json

import pytest

from nightvision.cli.confidence import differences_table, intervals_table, load_scores
from nightvision.evaluation.bootstrap import paired_difference, scene_bootstrap


def test_constant_values_give_zero_width_interval():
    values = {f"i{k}": 2.0 for k in range(6)}
    scenes = {f"i{k}": k // 2 for k in range(6)}
    interval = scene_bootstrap(values, scenes, n_resamples=200)
    assert interval.mean == interval.low == interval.high == 2.0


def test_interval_contains_mean_and_is_reproducible():
    values = {f"i{k}": float(k) for k in range(20)}
    scenes = {f"i{k}": k // 4 for k in range(20)}
    first = scene_bootstrap(values, scenes, seed=1)
    assert first.low <= first.mean <= first.high
    assert first == scene_bootstrap(values, scenes, seed=1)


def test_scene_bootstrap_is_wider_than_image_bootstrap():
    # Deux scènes très différentes, dix images identiques dans chacune.
    values = {f"a{k}": 0.0 for k in range(10)} | {f"b{k}": 10.0 for k in range(10)}
    by_scene = {k: (0 if k.startswith("a") else 1) for k in values}
    by_image = {k: i for i, k in enumerate(values)}
    assert (
        scene_bootstrap(values, by_scene).high - scene_bootstrap(values, by_scene).low
        > scene_bootstrap(values, by_image).high - scene_bootstrap(values, by_image).low
    )


def test_invalid_inputs():
    with pytest.raises(ValueError):
        scene_bootstrap({}, {})
    with pytest.raises(ValueError):
        scene_bootstrap({"a": 1.0}, {"a": 0}, confidence=1.0)


def test_paired_difference_detects_constant_gap():
    scenes = {f"i{k}": k for k in range(10)}
    first = {f"i{k}": float(k) + 1.0 for k in range(10)}
    second = {f"i{k}": float(k) for k in range(10)}
    diff = paired_difference(first, second, scenes)
    assert diff.mean == pytest.approx(1.0) and diff.low == pytest.approx(1.0)


def test_tables_from_reports(tmp_path):
    for method, offset in (("ref", 1.0), ("autre", 0.0)):
        rows = [{"image": f"i{k}", "psnr": 10 + k + offset, "ssim": 0.5} for k in range(6)]
        (tmp_path / f"LOL-test_{method}.json").write_text(json.dumps({"per_image": rows}))
    scores = load_scores(tmp_path)
    scenes = {f"i{k}": k // 2 for k in range(6)}
    assert set(scores) == {"ref", "autre"}
    assert "| ref |" in intervals_table(scores, scenes)
    table = differences_table(scores, scenes, "ref")
    assert "1,00 [1,00 ; 1,00] *" in table  # écart PSNR constant : significatif
    assert "–" in table  # pas de LPIPS dans ces rapports
