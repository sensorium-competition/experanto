import json

import pytest

from experanto import dataloaders
from experanto.datasets import ChunkDataset


class _KeyOnlyDataset:
    """Stands in for ChunkDataset and only resolves the session's data key."""

    def __init__(self, root_folder, **kwargs):
        self.data_key = ChunkDataset.get_data_key_from_root_folder(self, root_folder)

    def __len__(self):
        return 1


class _PassThroughLoader:
    def __init__(self, dataset, **kwargs):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)


@pytest.fixture
def key_only_loaders(monkeypatch):
    monkeypatch.setattr(dataloaders, "ChunkDataset", _KeyOnlyDataset)
    monkeypatch.setattr(dataloaders, "MultiEpochsDataLoader", _PassThroughLoader)


def _make_session(path, meta=None):
    path.mkdir(parents=True)
    if meta is not None:
        (path / "meta.json").write_text(json.dumps(meta))
    return str(path)


CONFIG = {"dataset": {}, "dataloader": {}}


def test_multisession_keys_come_from_meta(tmp_path, key_only_loaders):
    paths = [
        _make_session(tmp_path / "mouse_a", {"data_key": "29513-3-5"}),
        _make_session(
            tmp_path / "mouse_b",
            {"scan_key": {"animal_id": 26872, "session": 17, "scan_idx": 20}},
        ),
        _make_session(tmp_path / "dynamic_lab" / "session_c", {"data_key": "c"}),
    ]

    loader = dataloaders.get_multisession_dataloader(paths, configs=CONFIG)

    assert list(loader.loaders) == ["29513-3-5", "26872-17-20", "c"]


def test_multisession_gaze_path_without_datasets_folder(tmp_path, key_only_loaders):
    path = _make_session(tmp_path / "recordings" / "m1_gaze", {})

    loader = dataloaders.get_multisession_dataloader([path], configs=CONFIG)

    assert list(loader.loaders) == ["m1_gaze"]


def test_multisession_keys_match_concat_dataloader(tmp_path, key_only_loaders):
    paths = [
        _make_session(tmp_path / "a", {"data_key": "key-a"}),
        _make_session(tmp_path / "b"),
    ]

    loader = dataloaders.get_multisession_dataloader(paths, configs=CONFIG)

    assert list(loader.loaders) == [_KeyOnlyDataset(p).data_key for p in paths]


def test_multisession_duplicate_keys_raise(tmp_path, key_only_loaders):
    paths = [
        _make_session(tmp_path / "x" / "session", {}),
        _make_session(tmp_path / "y" / "session", {}),
    ]

    with pytest.raises(ValueError, match="'session'"):
        dataloaders.get_multisession_dataloader(paths, configs=CONFIG)
