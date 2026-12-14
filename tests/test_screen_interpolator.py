import numpy as np
import pytest

from experanto.interpolators import Interpolator, ScreenInterpolator

from .create_screen_data import SCREEN_ROOT, create_screen_data

# (frame_shape of the stored data, number_channels requested from the interpolator)
CHANNEL_CONFIGS = [
    pytest.param((32, 48), 1, id="gray-1ch"),
    pytest.param((32, 48), 3, id="gray-3ch"),
    pytest.param((32, 48, 3), 3, id="rgb-3ch"),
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
