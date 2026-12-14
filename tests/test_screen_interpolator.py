import subprocess
import sys

import cv2
import numpy as np
import pytest

from experanto.interpolators import LUMA_WEIGHTS, Interpolator, ScreenInterpolator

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


# --- format_data -------------------------------------------------------------

format_data = ScreenInterpolator.format_data


@pytest.mark.parametrize(
    "shape, has_time_axis, number_channels, expected_shape",
    [
        ((8, 12), False, 1, (1, 8, 12, 1)),
        ((8, 12), False, 3, (1, 8, 12, 3)),
        ((8, 12, 3), False, 3, (1, 8, 12, 3)),
        ((8, 12, 4), False, 3, (1, 8, 12, 3)),
        ((5, 8, 12), True, 1, (5, 8, 12, 1)),
        ((5, 8, 12, 3), True, 3, (5, 8, 12, 3)),
        ((1, 8, 12), True, 3, (1, 8, 12, 3)),  # blank/invalid trial layout
        # Layouts the former shape heuristic misread (last dim <= 4 or equal
        # to number_channels was taken as channels):
        ((1, 8, 3), True, 1, (1, 8, 3, 1)),  # blank trial with W == 3
        ((8, 3), False, 3, (1, 8, 3, 3)),  # image with W == number_channels
    ],
)
def test_format_data_layout(shape, has_time_axis, number_channels, expected_shape):
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    assert format_data(data, has_time_axis, number_channels).shape == expected_shape


def test_format_data_is_deterministic():
    data = np.random.default_rng(0).integers(0, 256, (4, 8, 12, 3), dtype=np.uint8)
    a = format_data(data, True, 1)
    b = format_data(data, True, 1)
    np.testing.assert_array_equal(a, b)


def test_format_data_stacked_gray_is_exact():
    gray = np.random.default_rng(0).integers(0, 256, (4, 8, 12), dtype=np.uint8)
    stacked = np.repeat(gray[..., np.newaxis], 3, axis=-1)
    out = format_data(stacked, True, 1)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out[..., 0], gray)


def test_format_data_rgb_to_luma():
    rgb = np.random.default_rng(0).integers(0, 256, (4, 8, 12, 3), dtype=np.uint8)
    out = format_data(rgb, True, 1)
    assert out.dtype == np.float32  # no truncation back to uint8
    reference = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in rgb])
    # cv2 rounds to uint8 (0.5) and uses 14-bit fixed-point coefficients
    # (<= 3 * 0.5 / 2**14 * 255 ~ 0.023)
    np.testing.assert_allclose(out[..., 0], reference, atol=0.55)


def test_format_data_rgba():
    rng = np.random.default_rng(0)
    rgba = rng.integers(0, 256, (8, 12, 4), dtype=np.uint8)
    np.testing.assert_array_equal(format_data(rgba, False, 3)[0], rgba[..., :3])
    np.testing.assert_allclose(
        format_data(rgba, False, 1)[0, ..., 0],
        rgba[..., :3].astype(np.float32) @ LUMA_WEIGHTS,
    )


@pytest.mark.parametrize(
    "shape, has_time_axis, number_channels",
    [
        ((8, 12, 3), False, 2),  # 3 -> 2 channels
        ((8, 12, 2), False, 3),  # 2 -> 3 channels
        ((8, 12, 4), False, 2),  # 4 -> 2 channels
        ((5, 8, 12, 3), False, 3),  # 4-D data from a single-frame trial
        ((8, 12), True, 1),  # 2-D data from a trial with a time axis
    ],
)
def test_format_data_invalid(shape, has_time_axis, number_channels):
    with pytest.raises(ValueError):
        format_data(np.zeros(shape, dtype=np.float32), has_time_axis, number_channels)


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
