from pathlib import Path

from patchfm.data.download import DandisetSpec, dandi_url, download_command, load_config

SPEC = DandisetSpec(id="000008", version="0.211014.0809")


def test_dandi_url_whole_dandiset():
    assert dandi_url(SPEC) == "DANDI:000008/0.211014.0809"


def test_dandi_url_folder_and_asset():
    assert dandi_url(SPEC, "sub-x/") == "dandi://DANDI/000008@0.211014.0809/sub-x/"
    assert dandi_url(SPEC, "/sub-x/a.nwb") == "dandi://DANDI/000008@0.211014.0809/sub-x/a.nwb"


def test_download_command_pins_version_and_preserves_tree_for_paths():
    full = download_command(SPEC, Path("out"), jobs=4)
    assert full[-1] == "DANDI:000008/0.211014.0809"
    assert ["-e", "skip"] == full[full.index("-e"):full.index("-e") + 2]
    assert ["-J", "4"] == full[full.index("-J"):full.index("-J") + 2]
    assert "--preserve-tree" not in full
    part = download_command(SPEC, Path("out"), path="sub-x/")
    assert "--preserve-tree" in part


def test_config_ids_are_six_digit_strings(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("dandisets:\n  - {id: 8, version: 0.1}\n")
    (spec,) = load_config(cfg)
    assert spec.id == "000008" and spec.version == "0.1"


def test_repo_config_loads():
    specs = load_config()
    assert [s.id for s in specs][:3] == ["000008", "001776", "000020"]
    assert len({s.id for s in specs}) == len(specs)
    assert all(s.version and s.pilot_path for s in specs)
