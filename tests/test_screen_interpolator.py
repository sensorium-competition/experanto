from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from experanto.datasets import ChunkDataset
from experanto.interpolators import Interpolator, ScreenInterpolator

from .create_screen_data import SCREEN_ROOT, create_screen_data


def test_last_frame_uses_recorded_end_time():
    # The last image stays on screen longer than the usual half-second.
    with create_screen_data(duration=2, fps=2, metadata={"end_time": 2.25}):
        screen = Interpolator.create(str(SCREEN_ROOT))
        times = np.array([-0.1, 1.5, 1.75, 2.1, 2.25, 2.26])
        frames, valid = screen.interpolate(times, return_valid=True)

        np.testing.assert_array_equal(valid, [1, 2, 3, 4])
        last_frame = np.load(SCREEN_ROOT / "data" / "00003.npy")
        np.testing.assert_array_equal(frames, np.stack([last_frame] * 4))
        assert screen.end_time == 2.25


@pytest.mark.parametrize("end_time", [1.0, np.inf, np.nan])
def test_invalid_screen_end_time(end_time):
    with create_screen_data(duration=2, fps=2, metadata={"end_time": end_time}):
        with pytest.raises(ValueError, match="end_time"):
            ScreenInterpolator(str(SCREEN_ROOT))


def test_last_frame_uses_median_interval_without_end_time():
    with create_screen_data(duration=2, fps=2, metadata={"frame_rate": 2}):
        # The median interval is 0.25 s despite a long gap before the last frame.
        np.save(SCREEN_ROOT / "timestamps.npy", [0.0, 0.25, 0.5, 1.5])
        with pytest.warns(UserWarning, match="end_time.*median"):
            screen = ScreenInterpolator(str(SCREEN_ROOT))

        assert screen.end_time == 1.75
        _, valid = screen.interpolate(np.array([1.6, 1.8]), return_valid=True)
        np.testing.assert_array_equal(valid, [0])


def test_screen_without_metadata_file():
    with create_screen_data(duration=2, fps=2):
        (SCREEN_ROOT / "meta.yml").unlink()
        with pytest.warns(UserWarning, match="end_time.*median"):
            screen = ScreenInterpolator(str(SCREEN_ROOT))
        assert screen.end_time == 2.0


@pytest.mark.parametrize(
    "metadata, expected_end",
    [({"frame_rate": 2}, 0.5), ({"frame_rate": 0}, 0.0), ({}, 0.0)],
)
def test_single_frame_without_end_time(metadata, expected_end):
    with create_screen_data(duration=0.5, fps=2, metadata=metadata):
        with pytest.warns(UserWarning, match="end_time"):
            screen = ScreenInterpolator(str(SCREEN_ROOT))
        assert screen.end_time == expected_end


def test_chunk_dataset_includes_last_frame(tmp_path):
    (tmp_path / "meta.json").write_text('{"data_key": "screen_test"}')
    config = OmegaConf.create(
        {
            "screen": {
                "sampling_rate": 4,
                "chunk_size": 2,
                "sample_stride": 1,
                "offset": 0,
                "valid_condition": {"tier": "train"},
                "include_blanks": False,
                "transforms": {},
                "interpolation": {
                    "_target_": "experanto.interpolators.ScreenInterpolator"
                },
            }
        }
    )
    with create_screen_data(duration=2, fps=2, screen_root=tmp_path / "screen"):
        dataset = ChunkDataset(
            str(tmp_path),
            modality_config=config,
            normalize_timestamps=False,
            safe_interval_threshold=0.0,
        )
        np.testing.assert_array_equal(dataset._end_times, [0.5, 1.0, 1.5, 2.0])
        # Eight samples at 4 Hz yield seven overlapping two-sample windows.
        np.testing.assert_array_equal(
            dataset.get_full_valid_sample_times(), np.arange(7) / 4
        )
        np.testing.assert_array_equal(dataset[-1]["timestamps"]["screen"], [1.5, 1.75])


@pytest.mark.parametrize("duration", [10, 20])
@pytest.mark.parametrize("fps", [10.0, 30])
@pytest.mark.parametrize("image_frame_count", [10, 100])
@pytest.mark.parametrize("num_videos", [1, 10])
def test_nearest_neighbor_interpolation(duration, fps, image_frame_count, num_videos):

    with create_screen_data(
        duration=duration,
        frame_shape=(32, 32),
        fps=fps,
        image_frame_count=image_frame_count,
        num_videos=num_videos,
    ) as timestamps:

        interp_obj = Interpolator.create("tests/screen_data")
        assert isinstance(interp_obj, ScreenInterpolator), "Expected ScreenInterpolator"

        delta_t = 1.0 / fps
        times = timestamps + 0.4 * delta_t

        root = Path("tests/screen_data")
        data_dir = root / "data"

        npy_files = [
            f
            for f in sorted(root.glob("*.npy")) + sorted(data_dir.glob("*.npy"))
            if f.name != "timestamps.npy"
        ]

        frames = []

        for fpath in npy_files:
            arr = np.load(fpath)
            if arr.ndim == 3:
                for i in range(arr.shape[0]):
                    frames.append(arr[i])
            elif arr.ndim == 2:
                frames.append(arr)
            else:
                raise ValueError(f"Unexpected array shape {arr.shape} in {fpath}")

        raw_array = np.stack(frames)

        expected_indices = np.round((times - timestamps[0]) * fps).astype(int)
        expected_frames = raw_array[expected_indices]

        interp, valid = interp_obj.interpolate(times=times, return_valid=True)

        assert times.shape == valid.shape, "All interpolated frames should be valid"
        assert np.allclose(
            interp, expected_frames, atol=1e-5
        ), "Nearest neighbor interpolation mismatch"


def test_nearest_neighbor_interpolation_return_valid_false():
    with create_screen_data(
        duration=10,
        frame_shape=(32, 32),
        fps=10.0,
        image_frame_count=10,
        num_videos=1,
    ) as timestamps:
        interp_obj = Interpolator.create("tests/screen_data")
        assert isinstance(interp_obj, ScreenInterpolator), "Expected ScreenInterpolator"

        delta_t = 1.0 / 10.0
        times = timestamps + 0.4 * delta_t

        result = interp_obj.interpolate(times=times, return_valid=False)
        assert isinstance(result, np.ndarray), "Expected np.ndarray, not a tuple"

        interp, _ = interp_obj.interpolate(times=times, return_valid=True)
        assert np.array_equal(
            result, interp
        ), "Data from return_valid=False should match data from return_valid=True"


def test_nearest_neighbor_interpolation_default_return_valid():
    with create_screen_data(
        duration=10,
        frame_shape=(32, 32),
        fps=10.0,
        image_frame_count=10,
        num_videos=1,
    ) as timestamps:
        interp_obj = Interpolator.create("tests/screen_data")
        assert isinstance(interp_obj, ScreenInterpolator), "Expected ScreenInterpolator"

        delta_t = 1.0 / 10.0
        times = timestamps + 0.4 * delta_t

        result = interp_obj.interpolate(times=times)
        assert isinstance(result, np.ndarray), "Expected np.ndarray, not a tuple"

        interp, _ = interp_obj.interpolate(times=times, return_valid=True)
        assert np.array_equal(
            result, interp
        ), "Data from default (no return_valid) should match data from return_valid=True"
