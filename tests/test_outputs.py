"""Recompute committed result files from the committed per-image / per-cell tables.

check_numbers compares the documents with outputs/*.json only, so an edited JSON would pass
it. These tests tie the JSON to the CSVs. Not covered, because their per-image input is not
committed: the Tier A image-level models (mixed and clustered OLS). The power grid is not
re-simulated either (too slow for CI).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from ssd.agreement import agreement
from ssd.models import cv_compare, ols_clustered

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def _json(name):
    return json.loads((OUT / name).read_text())


def test_agreement_json_follows_the_per_image_table():
    d, ag = pd.read_csv(OUT / "agreement_images.csv"), _json("agreement.json")
    assert ag["n_images"] == len(d)
    for k in ("gvi", "svi", "building_share"):
        for name, a, b in (("gs_vs_m2f", f"{k}_m2f", f"gs_{k}"), ("gs_vs_segf", f"{k}_segf", f"gs_{k}")):
            assert agreement(d[a], d[b]) == pytest.approx(ag[k][name], abs=1e-4)


def _island():
    im = pd.read_csv(OUT / "island_images.csv", dtype={"kv_id": str})
    cells = pd.read_csv(OUT / "island_cells.csv")
    df = im.merge(cells.drop(columns=["gvi", "svi", "building_share", "PLN_AREA_N", "yr"]), on="cell")
    df["yr"] = pd.to_datetime(df.shotDate).dt.year - 2020
    return df, cells


def test_island_slopes_follow_the_per_image_table():
    df, _ = _island()
    isl = _json("island_models.json")
    ns = pd.read_csv(ROOT / "data/derived/island_non_street.csv", dtype={"kv_id": str})
    raw = pd.read_csv(ROOT / "data/derived/kv_islandwide_sample.csv", dtype={"kv_id": str})
    raw = raw[raw.kv_id.isin(df.kv_id)]
    dup = set(raw.kv_id[raw.duplicated(["shotDate", "lat", "lon"])])
    assert (len(df), len(dup), int(df.kv_id.isin(ns.kv_id).sum())) == \
        (isl["n_images"], isl["n_reuploads"], isl["n_non_street"])
    clean = df[~df.kv_id.isin(dup) & ~df.kv_id.isin(ns.kv_id)]
    assert len(clean) == isl["n_images_clean"]
    full = "log_gfa + hdb_coverage + park_share + res_share + road_share_lu + yr"
    for y in ("gvi", "svi", "building_share"):
        for spec, data, rhs in (("density_only", df, "log_gfa"), ("adjusted", df, full),
                                ("adjusted_reserve", df, full + " + reserve_share"), ("adjusted_clean", clean, full)):
            got, want = ols_clustered(data, f"{y} ~ {rhs}", "block"), isl["image_level"][y][spec]
            for part in ("params", "ci_low", "ci_high"):
                assert got[part]["log_gfa"] == pytest.approx(want[part]["log_gfa"], abs=2e-4), (y, spec, part)


@pytest.mark.parametrize("tier", ["window", "island"])
def test_cell_level_results_follow_the_cell_table(tier):
    if tier == "window":
        cells, ys = pd.read_csv(OUT / "window_cells.csv"), ("green_view_index", "sky_view_index", "building_share")
        view = ["walk", "kv", "side", "major_road"]
        ctrl, first = ["park_share", "res_share", *view], "green_view_index ~ log_gfa + " + " + ".join(view)
    else:
        cells, ys = _island()[1], ("gvi", "svi", "building_share")
        ctrl, first = ["park_share", "res_share", "road_share_lu", "yr"], "gvi ~ log_gfa"
    res, dens = _json(f"{tier}_models.json"), ["log_gfa", "hdb_coverage"]
    for y in ys:
        got = cv_compare(cells, y, {"density": dens, "controls": ctrl, "density+controls": dens + ctrl}, "block")
        for k, v in got.items():
            assert v["cv_r2_mean"] == pytest.approx(res["cv"][y][k]["cv_r2_mean"], abs=1e-3), (y, k)
    assert np.corrcoef(cells.log_gfa, cells.park_share)[0, 1] == pytest.approx(res["corr_density_park"], abs=1e-3)
    resid = smf.ols(first, data=cells).fit().resid
    hi = cells.gfa_intensity >= cells.gfa_intensity.quantile(0.75)
    soft = hi & (resid > 0)
    if tier == "island":
        soft &= cells.svi >= cells.svi[hi].median()
    assert (int(soft.sum()), int(hi.sum())) == (res["softened"]["n_candidates"], res["softened"]["n_high_density"])


def test_committed_tables_hold_no_contributor_names():
    for f in [*OUT.glob("*.csv"), *(ROOT / "data/derived").glob("*.csv")]:
        head = f.read_text(encoding="utf-8")
        assert "username" not in head and "fullName" not in head, f.name
