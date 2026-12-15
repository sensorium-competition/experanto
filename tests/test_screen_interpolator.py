import pickle
import subprocess
import sys

import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from experanto.interpolators import (
    LUMA_WEIGHTS,
    BlankTrial,
    ImageTrial,
    Interpolator,
    ScreenInterpolator,
    VideoTrial,
)

from .create_screen_data import SCREEN_ROOT, create_screen_data

# (frame_shape of the stored data, number_channels requested from the interpolator)
CHANNEL_CONFIGS = [
    pytest.param((32, 48), 1, id="gray-1ch"),
    pytest.param((32, 48), 3, id="gray-3ch"),
    pytest.param((32, 48, 3), 3, id="rgb-3ch"),
    pytest.param((32, 48, 3), 1, id="rgb-1ch"),
]

# Mean absolute error (grey levels, 0-255) tolerated per frame for lossy storage.
# Measured on the generated test data: correct decoding <= ~9 (RGB through
# yuv420p chroma subsampling; grey ~3), reversed channels >= ~25, H/W flips
# >= ~48, off-by-one frames >= ~55. 15 sits between correct and the closest
# failure mode.
LOSSY_MAX_MAE = 15.0


def _to_tchw(frames: np.ndarray, number_channels: int) -> np.ndarray:
    """uint8 source frames (T, H, W) or (T, H, W, 3) -> float32 (T, C, H, W)."""
    x = frames.astype(np.float32)
    if x.ndim == 3:
        return np.repeat(x[:, np.newaxis], number_channels, axis=1)
    if number_channels == 1:  # RGB -> luma, same formula as the interpolator
        return (x @ LUMA_WEIGHTS)[:, np.newaxis]
    return x.transpose(0, 3, 1, 2)


@pytest.mark.parametrize("duration", [10])
@pytest.mark.parametrize("fps", [10.0, 30.0])
@pytest.mark.parametrize("image_frame_count", [10, 100])
@pytest.mark.parametrize("num_videos", [1, 10])
@pytest.mark.parametrize("storage", ["npy", "lossless", "lossy"])
@pytest.mark.parametrize("frame_shape, number_channels", CHANNEL_CONFIGS)
@pytest.mark.parametrize("cache", [True, False])
def test_nearest_neighbor_interpolation(
    duration,
    fps,
    image_frame_count,
    num_videos,
    storage,
    frame_shape,
    number_channels,
    cache,
):
    with create_screen_data(
        duration=duration,
        frame_shape=frame_shape,
        fps=fps,
        image_frame_count=image_frame_count,
        num_videos=num_videos,
        storage=storage,
    ) as (timestamps, frames):
        interp_obj = Interpolator.create(
            SCREEN_ROOT, cache_data=cache, number_channels=number_channels
        )
        assert isinstance(interp_obj, ScreenInterpolator), "Expected ScreenInterpolator"

        # Every query lies 0.4 frames after the onset of frame i, so frame i is expected.
        times = timestamps[:-1] + 0.4 / fps
        expected = _to_tchw(frames[: len(times)], number_channels)

        interp, valid = interp_obj.interpolate(times=times, return_valid=True)

        # `valid` holds the indices of the valid query times
        assert np.array_equal(
            valid, np.arange(len(times))
        ), "All query times lie within the recording"
        assert (
            interp.shape == expected.shape
        ), f"Expected shape {expected.shape}, got {interp.shape}"

        if storage in ("npy", "lossless"):
            np.testing.assert_array_equal(
                interp, expected, err_msg=f"Exact mismatch for storage={storage}"
            )
        else:
            mae_per_frame = np.abs(interp - expected).mean(axis=(1, 2, 3))
            worst = int(mae_per_frame.argmax())
            assert mae_per_frame[worst] < LOSSY_MAX_MAE, (
                f"Frame {worst}: MAE {mae_per_frame[worst]:.2f} >= {LOSSY_MAX_MAE} "
                f"(wrong frame, wrong channel order, or excessive compression error)"
            )


def test_nearest_neighbor_interpolation_return_valid_false():
    with create_screen_data(
        duration=10,
        fps=10.0,
        image_frame_count=10,
        num_videos=1,
    ) as (timestamps, _):
        interp_obj = Interpolator.create(SCREEN_ROOT)
        assert isinstance(interp_obj, ScreenInterpolator), "Expected ScreenInterpolator"

        times = timestamps[:-1] + 0.4 / 10.0

        result = interp_obj.interpolate(times=times, return_valid=False)
        assert isinstance(result, np.ndarray), "Expected np.ndarray, not a tuple"

        interp, _ = interp_obj.interpolate(times=times, return_valid=True)
        assert np.array_equal(
            result, interp
        ), "Data from return_valid=False should match data from return_valid=True"


def test_nearest_neighbor_interpolation_default_return_valid():
    with create_screen_data(
        duration=10,
        fps=10.0,
        image_frame_count=10,
        num_videos=1,
    ) as (timestamps, _):
        interp_obj = Interpolator.create(SCREEN_ROOT)
        assert isinstance(interp_obj, ScreenInterpolator), "Expected ScreenInterpolator"

        times = timestamps[:-1] + 0.4 / 10.0

        result = interp_obj.interpolate(times=times)
        assert isinstance(result, np.ndarray), "Expected np.ndarray, not a tuple"

        interp, _ = interp_obj.interpolate(times=times, return_valid=True)
        assert np.array_equal(
            result, interp
        ), "Data from default (no return_valid) should match data from return_valid=True"


# Target (H, W) with a different aspect ratio than the 32x48 test frames, so a
# swapped H/W in the resize call changes the output shape.
RESCALE_SIZE = [16, 40]


@pytest.mark.parametrize("storage", ["npy", "lossless"])
@pytest.mark.parametrize("frame_shape, number_channels", CHANNEL_CONFIGS)
def test_rescale(storage, frame_shape, number_channels):
    with create_screen_data(
        duration=10,
        frame_shape=frame_shape,
        fps=10.0,
        image_frame_count=10,
        num_videos=2,
        storage=storage,
    ) as (timestamps, frames):
        interp_obj = Interpolator.create(
            SCREEN_ROOT,
            number_channels=number_channels,
            rescale=True,
            rescale_size=RESCALE_SIZE,
        )
        times = timestamps[:-1] + 0.4 / 10.0
        interp = interp_obj.interpolate(times=times)

        h, w = RESCALE_SIZE
        reference = np.stack(
            [
                cv2.resize(f.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
                for f in frames[: len(times)]
            ]
        )
        expected = _to_tchw(reference, number_channels)

        assert interp.shape == (len(times), number_channels, h, w)
        np.testing.assert_allclose(interp, expected, atol=1e-4)


@pytest.mark.parametrize("rescale", [False, True])
def test_normalize_init(rescale):
    with create_screen_data(
        duration=10, fps=10.0, image_frame_count=10, num_videos=1
    ) as (_, frames):
        mean = frames.mean(axis=0).astype(np.float32)  # (H, W)
        std = frames.std(axis=0).astype(np.float32)
        np.save(SCREEN_ROOT / "meta" / "means.npy", mean)
        np.save(SCREEN_ROOT / "meta" / "stds.npy", std)

        interp_obj = Interpolator.create(
            SCREEN_ROOT,
            normalize=True,
            rescale=rescale,
            rescale_size=RESCALE_SIZE if rescale else None,
        )
        assert isinstance(interp_obj, ScreenInterpolator)

        expected_size = tuple(RESCALE_SIZE) if rescale else mean.shape
        assert interp_obj.mean.shape == expected_size
        assert interp_obj.std.shape == expected_size
        if rescale:
            h, w = RESCALE_SIZE
            np.testing.assert_allclose(
                interp_obj.mean,
                cv2.resize(mean, (w, h), interpolation=cv2.INTER_AREA),
                atol=1e-4,
            )


# --- format_data and get_frames -------------------------------------------------

format_data = ScreenInterpolator.format_data


@pytest.mark.parametrize(
    "shape, number_channels, expected_shape",
    [
        ((5, 8, 12), 1, (5, 8, 12, 1)),
        ((5, 8, 12), 3, (5, 8, 12, 3)),
        ((5, 8, 12, 3), 3, (5, 8, 12, 3)),
        ((5, 8, 12, 4), 3, (5, 8, 12, 3)),
        # The former shape heuristic took a last dim <= 4 as channels:
        ((1, 8, 3), 1, (1, 8, 3, 1)),  # e.g. a blank trial with W == 3
    ],
)
def test_format_data_layout(shape, number_channels, expected_shape):
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    assert format_data(data, number_channels).shape == expected_shape


def test_format_data_is_deterministic():
    data = np.random.default_rng(0).integers(0, 256, (4, 8, 12, 3), dtype=np.uint8)
    np.testing.assert_array_equal(format_data(data, 1), format_data(data, 1))


def test_format_data_stacked_gray_is_exact():
    gray = np.random.default_rng(0).integers(0, 256, (4, 8, 12), dtype=np.uint8)
    stacked = np.repeat(gray[..., np.newaxis], 3, axis=-1)
    out = format_data(stacked, 1)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out[..., 0], gray)


def test_format_data_rgb_to_luma():
    rgb = np.random.default_rng(0).integers(0, 256, (4, 8, 12, 3), dtype=np.uint8)
    out = format_data(rgb, 1)
    assert out.dtype == np.float32  # no truncation back to uint8
    reference = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in rgb])
    # cv2 rounds to uint8 (0.5) and uses 14-bit fixed-point coefficients
    # (<= 3 * 0.5 / 2**14 * 255 ~ 0.023)
    np.testing.assert_allclose(out[..., 0], reference, atol=0.55)


def test_format_data_rgba():
    rgba = np.random.default_rng(0).integers(0, 256, (2, 8, 12, 4), dtype=np.uint8)
    np.testing.assert_array_equal(format_data(rgba, 3), rgba[..., :3])
    np.testing.assert_allclose(
        format_data(rgba, 1)[..., 0], rgba[..., :3].astype(np.float32) @ LUMA_WEIGHTS
    )


@pytest.mark.parametrize(
    "shape, number_channels",
    [
        ((2, 8, 12, 3), 2),  # 3 -> 2 channels
        ((2, 8, 12, 2), 3),  # 2 -> 3 channels
        ((2, 8, 12, 4), 2),  # 4 -> 2 channels
        ((8, 12), 1),  # no time axis
        ((1, 2, 8, 12, 3), 3),  # too many dimensions
    ],
)
def test_format_data_invalid(shape, number_channels):
    with pytest.raises(ValueError):
        format_data(np.zeros(shape, dtype=np.float32), number_channels)


@pytest.mark.parametrize(
    "trial_cls, stored_shape",
    [
        (ImageTrial, (8, 12)),
        (ImageTrial, (8, 12, 3)),
        (ImageTrial, (8, 3)),  # W == 3, misread as channels by the old heuristic
        (VideoTrial, (6, 8, 12)),
        (VideoTrial, (6, 8, 12, 3)),
    ],
)
def test_get_frames(tmp_path, trial_cls, stored_shape):
    data = np.arange(np.prod(stored_shape), dtype=np.float32).reshape(stored_shape)
    path = tmp_path / "trial.npy"
    np.save(path, data)
    is_video = trial_cls is VideoTrial
    meta = {
        "modality": "video" if is_video else "image",
        "image_size": list(stored_shape[1:3] if is_video else stored_shape[:2]),
        "first_frame_idx": 0,
        "num_frames": stored_shape[0] if is_video else 1,
    }
    trial = trial_cls(path, meta)
    frame_indices = np.array([0, 2, 2, 5]) if is_video else np.zeros(3, dtype=int)

    frames = trial.get_frames(frame_indices)

    single = data[np.newaxis] if not is_video else data
    np.testing.assert_array_equal(frames, single[frame_indices])


def test_get_frames_blank_trial():
    trial = BlankTrial(
        "unused", {"image_size": [8, 3], "first_frame_idx": 0, "interleave_value": 7}
    )
    frames = trial.get_frames(np.zeros(4, dtype=int))
    assert frames.shape == (4, 8, 3)
    assert (frames == 7).all()


# --- torchcodec is optional ----------------------------------------------------


def test_import_does_not_load_torchcodec():
    code = (
        "import sys, experanto, experanto.interpolators, experanto.datasets, "
        "experanto.dataloaders; "
        "assert 'torchcodec' not in sys.modules, 'torchcodec imported eagerly'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.fixture
def without_torchcodec(monkeypatch):
    """Make `import torchcodec...` fail as if it were not installed."""
    for name in list(sys.modules):
        if name == "torchcodec" or name.startswith("torchcodec."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "torchcodec", None)
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", None)


def test_npy_screen_data_without_torchcodec(without_torchcodec):
    with create_screen_data(storage="npy") as (timestamps, frames):
        interp = Interpolator.create(SCREEN_ROOT).interpolate(timestamps[:-1] + 0.04)
        np.testing.assert_array_equal(interp, _to_tchw(frames[:-1], 1))


def test_encoded_video_without_torchcodec_raises(without_torchcodec):
    with create_screen_data(storage="lossless") as _:
        with pytest.raises(ImportError, match=r"experanto\[video\]"):
            Interpolator.create(SCREEN_ROOT)


# --- video decoding in DataLoader workers ----------------------------------------


class _RandomWindows(Dataset):
    """Random windows of consecutive frames; module-level so spawn can pickle it."""

    def __init__(self, interp, timestamps, fps, window=8, n_items=48):
        self.interp, self.timestamps, self.fps, self.window = (
            interp,
            timestamps,
            fps,
            window,
        )
        rng = np.random.default_rng(0)
        self.starts = rng.integers(0, len(timestamps) - window, n_items)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, k):
        idx = np.arange(self.starts[k], self.starts[k] + self.window)
        frames = self.interp.interpolate(self.timestamps[idx] + 0.4 / self.fps)
        return torch.from_numpy(frames), torch.from_numpy(idx)


@pytest.mark.parametrize("context", ["fork", "spawn", "forkserver"])
def test_video_decoding_in_dataloader_workers(context):
    """Workers must not share decoders (shared file offsets corrupt reads, and
    pickled decoders are unusable); every frame must match the source exactly."""
    fps = 30.0
    with create_screen_data(
        duration=300 / fps,
        frame_shape=(64, 96, 3),
        fps=fps,
        image_frame_count=0,
        num_videos=4,
        storage="lossless",
    ) as (timestamps, frames):
        interp = Interpolator.create(SCREEN_ROOT, number_channels=3)
        # Decode in the parent first, so it holds open decoders when workers start
        interp.interpolate(timestamps[::7] + 0.4 / fps)

        loader = DataLoader(
            _RandomWindows(interp, timestamps, fps),
            batch_size=4,
            num_workers=2,
            multiprocessing_context=context,
        )
        for batch, idx in loader:
            expected = _to_tchw(frames[idx.numpy().ravel()], 3).reshape(batch.shape)
            np.testing.assert_array_equal(batch.numpy(), expected)


def test_decoder_pool_drops_decoders_when_pickled():
    with create_screen_data(storage="lossless") as (timestamps, frames):
        interp = Interpolator.create(SCREEN_ROOT)
        times = timestamps[:-1] + 0.04
        expected = interp.interpolate(times)
        assert interp._decoder_pool._decoders, "decoders are created on first use"

        clone = pickle.loads(pickle.dumps(interp))

        assert not clone._decoder_pool._decoders
        np.testing.assert_array_equal(clone.interpolate(times), expected)


def test_decoder_pool_replaces_decoders_inherited_through_fork():
    with create_screen_data(storage="lossless"):
        pool = Interpolator.create(SCREEN_ROOT)._decoder_pool
        path = SCREEN_ROOT / "data" / "00010.mp4"
        parent_decoder = pool.get(path)
        assert pool.get(path) is parent_decoder  # cached within a process

        pool._pid = -1  # as seen from a forked child
        assert pool.get(path) is not parent_decoder
