import numpy as np
import pytest

from experanto.interpolators import (
    Interpolator,
    PhaseShiftedSequenceInterpolator,
    SequenceInterpolator,
)

from .create_sequence_data import SEQUENCE_ROOT, sequence_data_and_interpolator

DEFAULT_SEQUENCE_LENGTH = 10


@pytest.mark.parametrize("n_signals", [0, 1, 10, 50])
@pytest.mark.parametrize("sampling_rate", [3.0, 10.0, 100.0])
@pytest.mark.parametrize("use_mem_mapped", [False, True])
def test_previous_neighbor_interpolation(n_signals, sampling_rate, use_mem_mapped):
    with sequence_data_and_interpolator(
        data_kwargs={
            "n_signals": n_signals,
            "use_mem_mapped": use_mem_mapped,
            "t_end": 5.0,
            "sampling_rate": sampling_rate,
        }
    ) as (timestamps, data, _, seq_interp):
        assert isinstance(
            seq_interp, SequenceInterpolator
        ), "Interpolation object is not a SequenceInterpolator"
        assert not isinstance(
            seq_interp, PhaseShiftedSequenceInterpolator
        ), "Interpolation object is a PhaseShiftedSequenceInterpolator"

        times = timestamps[:DEFAULT_SEQUENCE_LENGTH] + 1e-9
        interp, valid = seq_interp.interpolate(
            times=times, return_valid=True
        )  # Add a small epsilon to avoid floating point errors
        assert times.shape == valid.shape, "All samples should be valid"
        assert (
            interp == data[:DEFAULT_SEQUENCE_LENGTH]
        ).all(), "Previous neighbor interpolation does not match expected data"
        assert valid.shape == (
            DEFAULT_SEQUENCE_LENGTH,
        ), f"Expected valid.shape == ({DEFAULT_SEQUENCE_LENGTH},), got {valid.shape}"
        assert interp.shape == (
            DEFAULT_SEQUENCE_LENGTH,
            n_signals,
        ), f"Expected interp.shape == ({DEFAULT_SEQUENCE_LENGTH}, {n_signals}), got {interp.shape}"


@pytest.mark.parametrize("n_signals", [0, 1, 10, 50])
@pytest.mark.parametrize("keep_nans", [False, True])
def test_previous_neighbor_interpolation_handles_nans(n_signals, keep_nans):
    with sequence_data_and_interpolator(
        data_kwargs={
            "n_signals": n_signals,
            "use_mem_mapped": True,
            "t_end": 5.0,
            "sampling_rate": 10.0,
            "contain_nans": True,
        },
        interp_kwargs={"keep_nans": keep_nans},
    ) as (timestamps, data, _, seq_interp):
        assert isinstance(
            seq_interp, SequenceInterpolator
        ), "Interpolation object is not a SequenceInterpolator"

        times = timestamps[:DEFAULT_SEQUENCE_LENGTH] + 1e-9
        interp, valid = seq_interp.interpolate(
            times=times, return_valid=True
        )  # Add a small epsilon to avoid floating point errors
        assert times.shape == valid.shape, "All samples should be valid"
        assert np.array_equal(
            interp, data[:DEFAULT_SEQUENCE_LENGTH], equal_nan=True
        ), "Previous neighbor interpolation does not match expected data"
        assert valid.shape == (
            DEFAULT_SEQUENCE_LENGTH,
        ), f"Expected valid.shape == ({DEFAULT_SEQUENCE_LENGTH},), got {valid.shape}"
        assert interp.shape == (
            DEFAULT_SEQUENCE_LENGTH,
            n_signals,
        ), f"Expected interp.shape == ({DEFAULT_SEQUENCE_LENGTH}, {n_signals}), got {interp.shape}"


@pytest.mark.parametrize("n_signals", [0, 1, 10, 50])
@pytest.mark.parametrize("sampling_rate", [3.0, 10.0, 100.0])
def test_previous_neighbor_interpolation_with_inbetween_times(n_signals, sampling_rate):
    with sequence_data_and_interpolator(
        data_kwargs={
            "n_signals": n_signals,
            "use_mem_mapped": True,
            "t_end": 5.0,
            "sampling_rate": sampling_rate,
        }
    ) as (timestamps, data, _, seq_interp):
        assert isinstance(
            seq_interp, SequenceInterpolator
        ), "Interpolation object is not a SequenceInterpolator"

        delta_t = 1.0 / sampling_rate

        # timestamps multiplied by 0.8 should be floored to the same timestamp
        times = timestamps[:DEFAULT_SEQUENCE_LENGTH] + 0.8 * delta_t
        interp, valid = seq_interp.interpolate(times=times, return_valid=True)
        assert times.shape == valid.shape, "All samples should be valid"
        assert (
            interp == data[:DEFAULT_SEQUENCE_LENGTH]
        ).all(), "Previous neighbor interpolation does not match expected data"

        # timestamps multiplied by 1.2 should be floored to the next timestamp
        times = timestamps[:DEFAULT_SEQUENCE_LENGTH] + 1.2 * delta_t
        interp, valid = seq_interp.interpolate(times=times, return_valid=True)
        assert times.shape == valid.shape, "All samples should be valid"
        assert (
            interp == data[1 : DEFAULT_SEQUENCE_LENGTH + 1]
        ).all(), "Previous neighbor interpolation does not match expected data"


@pytest.mark.parametrize("n_signals", [0, 1, 10, 50])
@pytest.mark.parametrize("sampling_rate", [3.0, 10.0, 100.0])
@pytest.mark.parametrize("use_mem_mapped", [False, True])
def test_previous_neighbor_interpolation_with_phase_shifts(
    n_signals, sampling_rate, use_mem_mapped
):
    with sequence_data_and_interpolator(
        data_kwargs={
            "n_signals": n_signals,
            "use_mem_mapped": use_mem_mapped,
            "t_end": 5.0,
            "sampling_rate": sampling_rate,
            "shifts_per_signal": True,
        }
    ) as (timestamps, data, shift, seq_interp):
        assert isinstance(
            seq_interp, PhaseShiftedSequenceInterpolator
        ), "Interpolation object is not a PhaseShiftedSequenceInterpolator"

        delta_t = 1.0 / sampling_rate
        times = (
            timestamps[1 : DEFAULT_SEQUENCE_LENGTH + 1] + 1e-9
        )  # Add a small epsilon to avoid floating point errors
        interp, valid = seq_interp.interpolate(times=times, return_valid=True)
        assert times.shape == valid.shape, "All samples should be valid"
        assert (
            interp == data[0:DEFAULT_SEQUENCE_LENGTH]
        ).all(), "Previous neighbor interpolation does not match expected data"
        assert valid.shape == (
            DEFAULT_SEQUENCE_LENGTH,
        ), f"Expected valid.shape == ({DEFAULT_SEQUENCE_LENGTH},), got {valid.shape}"
        assert interp.shape == (
            DEFAULT_SEQUENCE_LENGTH,
            n_signals,
        ), f"Expected interp.shape == ({DEFAULT_SEQUENCE_LENGTH}, {n_signals}), got {interp.shape}"

        # Test phase shifts
        for i in range(data.shape[1]):
            for dt in np.linspace(0, 0.99) * delta_t:
                shifted_times = times + shift[i] + dt

                interp, valid = seq_interp.interpolate(
                    times=shifted_times, return_valid=True
                )
                assert (
                    interp[:, i] == data[1 : DEFAULT_SEQUENCE_LENGTH + 1, i]
                ).all(), f"Data at {dt} does not match original data (use_mem_mapped={use_mem_mapped}, sampling_rate={sampling_rate}, shifts_per_signal={True})"

            for dt in np.linspace(1.0, 1.99) * delta_t:
                shifted_times = times + shift[i] + dt

                interp, valid = seq_interp.interpolate(
                    times=shifted_times, return_valid=True
                )
                assert (
                    interp[:, i] == data[2 : DEFAULT_SEQUENCE_LENGTH + 2, i]
                ).all(), f"Data at {dt} does not match original data (use_mem_mapped={use_mem_mapped}, sampling_rate={sampling_rate}, shifts_per_signal={True})"


@pytest.mark.parametrize("n_signals", [0, 1, 10, 50])
@pytest.mark.parametrize("keep_nans", [False, True])
def test_previous_neighbor_interpolation_with_phase_shifts_handles_nans(
    n_signals, keep_nans
):
    with sequence_data_and_interpolator(
        data_kwargs={
            "n_signals": n_signals,
            "use_mem_mapped": True,
            "t_end": 5.0,
            "sampling_rate": 10.0,
            "shifts_per_signal": True,
            "contain_nans": True,
        },
        interp_kwargs={"keep_nans": keep_nans},
    ) as (timestamps, data, _, seq_interp):
        assert isinstance(
            seq_interp, PhaseShiftedSequenceInterpolator
        ), "Interpolation object is not a PhaseShiftedSequenceInterpolator"

        times = (
            timestamps[1 : DEFAULT_SEQUENCE_LENGTH + 1] + 1e-9
        )  # Add a small epsilon to avoid floating point errors
        interp, valid = seq_interp.interpolate(times=times, return_valid=True)
        assert times.shape == valid.shape, "All samples should be valid"
        assert np.array_equal(
            interp, data[0:DEFAULT_SEQUENCE_LENGTH], equal_nan=True
        ), "Previous neighbor interpolation does not match expected data"
        assert valid.shape == (
            DEFAULT_SEQUENCE_LENGTH,
        ), f"Expected valid.shape == ({DEFAULT_SEQUENCE_LENGTH},), got {valid.shape}"
        assert interp.shape == (
            DEFAULT_SEQUENCE_LENGTH,
            n_signals,
        ), f"Expected interp.shape == ({DEFAULT_SEQUENCE_LENGTH}, {n_signals}), got {interp.shape}"


@pytest.mark.parametrize("n_signals", [0, 1, 10, 50])
@pytest.mark.parametrize("sampling_rate", [3.0, 10.0, 100.0])
@pytest.mark.parametrize("use_mem_mapped", [False, True])
@pytest.mark.parametrize("contain_nans", [False, True])
@pytest.mark.parametrize("keep_nans", [False, True])
@pytest.mark.parametrize("start_time", [0.0, 15.0])
def test_linear_interpolation(
    n_signals, sampling_rate, use_mem_mapped, contain_nans, keep_nans, start_time
):
    with sequence_data_and_interpolator(
        data_kwargs={
            "n_signals": n_signals,
            "use_mem_mapped": use_mem_mapped,
            "start_time": start_time,
            "t_end": start_time + 5.0,
            "sampling_rate": sampling_rate,
            "contain_nans": contain_nans,
        },
        interp_kwargs={"keep_nans": keep_nans},
    ) as (timestamps, data, _, seq_interp):
        assert isinstance(
            seq_interp, SequenceInterpolator
        ), "Not a SequenceInterpolator"
        seq_interp.interpolation_mode = "linear"

        delta_t = 1.0 / sampling_rate
        idx = list(range(1, DEFAULT_SEQUENCE_LENGTH + 1))
        times = timestamps[idx] + 0.5 * delta_t

        t1, t2 = (
            timestamps[idx][:, np.newaxis],
            timestamps[[id + 1 for id in idx]][:, np.newaxis],
        )
        y1, y2 = data[idx], data[[id + 1 for id in idx]]
        expected = y1 + ((times[:, np.newaxis] - t1) / (t2 - t1)) * (y2 - y1)
        if not keep_nans:
            np.copyto(expected, np.nanmean(expected, axis=0), where=np.isnan(expected))
        interp, valid = seq_interp.interpolate(times=times, return_valid=True)

        assert times.shape == valid.shape, "All samples should be valid"
        assert np.allclose(
            interp, expected, atol=1e-6, equal_nan=True
        ), "Linear interpolation does not match expected data"
        assert valid.shape == (
            DEFAULT_SEQUENCE_LENGTH,
        ), f"Expected valid.shape == ({DEFAULT_SEQUENCE_LENGTH},), got {valid.shape}"
        assert interp.shape == (
            DEFAULT_SEQUENCE_LENGTH,
            n_signals,
        ), f"Expected interp.shape == ({DEFAULT_SEQUENCE_LENGTH}, {n_signals}), got {interp.shape}"
        if not keep_nans:
            assert (
                np.isnan(interp).sum() == 0
            ), "Interpolated data should not contain NaNs"


@pytest.mark.parametrize("n_signals", [0, 1, 10, 50])
@pytest.mark.parametrize("sampling_rate", [3.0, 10.0, 100.0])
@pytest.mark.parametrize("use_mem_mapped", [False, True])
@pytest.mark.parametrize("keep_nans", [False, True])
@pytest.mark.parametrize("start_time", [0.0, 15.0])
def test_linear_interpolation_with_phase_shifts(
    n_signals, sampling_rate, use_mem_mapped, keep_nans, start_time
):
    with sequence_data_and_interpolator(
        data_kwargs={
            "n_signals": n_signals,
            "use_mem_mapped": use_mem_mapped,
            "start_time": start_time,
            "t_end": start_time + 5.0,
            "sampling_rate": sampling_rate,
            "shifts_per_signal": True,
        },
        interp_kwargs={"keep_nans": keep_nans},
    ) as (timestamps, data, shift, seq_interp):
        assert isinstance(
            seq_interp, PhaseShiftedSequenceInterpolator
        ), "Not a PhaseShiftedSequenceInterpolator"
        seq_interp.interpolation_mode = "linear"

        delta_t = 1.0 / sampling_rate
        idx = slice(1, DEFAULT_SEQUENCE_LENGTH + 1)
        times = timestamps[idx] + 0.5 * delta_t

        for sig_idx in range(data.shape[1]):
            shift_offset = shift[sig_idx]
            shifted_times = times + shift_offset

            expected = np.zeros(len(shifted_times))
            for i in range(len(shifted_times)):
                t = shifted_times[i]

                shifted_timestamps = timestamps + shift_offset
                left_idx = np.searchsorted(shifted_timestamps, t, side="right") - 1
                right_idx = left_idx + 1

                if left_idx < 0 or right_idx >= len(timestamps):
                    continue

                t1, t2 = shifted_timestamps[left_idx], shifted_timestamps[right_idx]
                y1, y2 = data[left_idx, sig_idx], data[right_idx, sig_idx]

                expected[i] = y1 + ((t - t1) / (t2 - t1)) * (y2 - y1)
            if not keep_nans:
                np.copyto(
                    expected, np.nanmean(expected, axis=0), where=np.isnan(expected)
                )

            interp, valid = seq_interp.interpolate(
                times=shifted_times, return_valid=True
            )

            valid_indices = np.where(valid)[0]
            if len(valid_indices) > 0:
                assert np.allclose(
                    interp[valid_indices, sig_idx], expected[valid_indices], atol=1e-6
                ), f"Linear interpolation mismatch for signal {sig_idx}"
            if not keep_nans:
                assert (
                    np.isnan(interp).sum() == 0
                ), "Interpolated data should not contain NaNs"


@pytest.mark.filterwarnings(
    "ignore:Interpolation returns empty array, no valid times queried.:UserWarning"
)
@pytest.mark.parametrize("interpolation_mode", ["previous_neighbor", "linear"])
@pytest.mark.parametrize("end_time", [0.05, 1.0, 5.0, 12.0])
@pytest.mark.parametrize("keep_nans", [False, True])
def test_interpolation_for_invalid_times(interpolation_mode, end_time, keep_nans):
    n_signals = 10
    with sequence_data_and_interpolator(
        data_kwargs={
            "n_signals": n_signals,
            "use_mem_mapped": True,
            "t_end": end_time,
            "sampling_rate": 10.0,
        },
        interp_kwargs={"keep_nans": keep_nans},
    ) as (_, _, _, seq_interp):
        assert isinstance(
            seq_interp, SequenceInterpolator
        ), "Interpolation object is not a SequenceInterpolator"
        seq_interp.interpolation_mode = interpolation_mode

        times = np.array([-5.0, -0.1, 0.1, 4.9, 5.0, 5.1, 10.0])
        interp, valid = seq_interp.interpolate(times=times, return_valid=True)
        expected_valid = (
            np.where((times >= 0.0) & (times <= end_time))[0]
            if interpolation_mode == "previous_neighbor"
            else np.where((times >= 0.0) & (times < end_time))[0]
        )
        assert (
            expected_valid == valid
        ).all(), "Valid times does not match expected values"
        expected_nr_valid = len(valid)
        assert interp.shape == (
            expected_nr_valid,
            n_signals,
        ), f"Expected interp.shape == ({expected_nr_valid}, {n_signals}), got {interp.shape}"


@pytest.mark.filterwarnings(
    "ignore:Interpolation returns empty array, no valid times queried.:UserWarning"
)
@pytest.mark.parametrize("interpolation_mode", ["previous_neighbor", "linear"])
@pytest.mark.parametrize("end_time", [0.05, 1.0, 5.0, 12.0])
@pytest.mark.parametrize("keep_nans", [False, True])
def test_interpolation_with_phase_shifts_for_invalid_times(
    interpolation_mode, end_time, keep_nans
):
    n_signals = 10
    with sequence_data_and_interpolator(
        data_kwargs={
            "n_signals": n_signals,
            "use_mem_mapped": True,
            "t_end": end_time,
            "sampling_rate": 10.0,
            "shifts_per_signal": True,
        },
        interp_kwargs={"keep_nans": keep_nans},
    ) as (_, _, phase_shifts, seq_interp):
        assert isinstance(
            seq_interp, PhaseShiftedSequenceInterpolator
        ), "Interpolation object is not a PhaseShiftedSequenceInterpolator"
        seq_interp.interpolation_mode = interpolation_mode

        times = np.array([-5.0, -0.1, 0.1, 4.9, 4.9999999, 5.0, 5.0000001, 5.1, 10.0])
        interp, valid = seq_interp.interpolate(times=times, return_valid=True)
        assert (
            np.where(
                (times >= np.min(phase_shifts))
                & (times <= end_time + np.max(phase_shifts))
            )[0]
            == valid
        ).all(), "Valid times does not match expected values"
        expected_nr_valid = len(valid)
        assert interp.shape == (
            expected_nr_valid,
            n_signals,
        ), f"Expected interp.shape == ({expected_nr_valid}, {n_signals}), got {interp.shape}"


@pytest.mark.parametrize("interpolation_mode", ["previous_neighbor", "linear"])
@pytest.mark.parametrize("phase_shifts", [True, False])
def test_interpolation_for_empty_times(interpolation_mode, phase_shifts):
    with sequence_data_and_interpolator(
        data_kwargs={
            "n_signals": 10,
            "use_mem_mapped": True,
            "t_end": 5.0,
            "sampling_rate": 10.0,
            "shifts_per_signal": phase_shifts,
        }
    ) as (_, _, _, seq_interp):
        assert isinstance(
            seq_interp, SequenceInterpolator
        ), "Interpolation object is not a SequenceInterpolator"
        seq_interp.interpolation_mode = interpolation_mode

        with pytest.warns(
            UserWarning,
            match="Interpolation returns empty array, no valid times queried.",
        ):
            interp, valid = seq_interp.interpolate(
                times=np.array([]), return_valid=True
            )
        assert interp.shape[0] == 0, "No data expected"
        assert valid.shape[0] == 0, "No data expected"


def test_previous_neighbor_interpolation_return_valid_false():
    with sequence_data_and_interpolator(
        data_kwargs={
            "n_signals": 10,
            "use_mem_mapped": False,
            "t_end": 5.0,
            "sampling_rate": 10.0,
        }
    ) as (timestamps, data, _, seq_interp):
        times = timestamps[:DEFAULT_SEQUENCE_LENGTH] + 1e-9

        result = seq_interp.interpolate(times=times, return_valid=False)
        assert isinstance(result, np.ndarray), "Expected np.ndarray, not a tuple"
        assert result.shape == (
            DEFAULT_SEQUENCE_LENGTH,
            10,
        ), f"Expected shape ({DEFAULT_SEQUENCE_LENGTH}, 10), got {result.shape}"

        interp, _ = seq_interp.interpolate(times=times, return_valid=True)
        assert np.array_equal(
            result, interp
        ), "Data from return_valid=False should match data from return_valid=True"


def test_previous_neighbor_interpolation_default_return_valid():
    with sequence_data_and_interpolator(
        data_kwargs={
            "n_signals": 10,
            "use_mem_mapped": False,
            "t_end": 5.0,
            "sampling_rate": 10.0,
        }
    ) as (timestamps, data, _, seq_interp):
        times = timestamps[:DEFAULT_SEQUENCE_LENGTH] + 1e-9

        result = seq_interp.interpolate(times=times)
        assert isinstance(result, np.ndarray), "Expected np.ndarray, not a tuple"
        assert result.shape == (
            DEFAULT_SEQUENCE_LENGTH,
            10,
        ), f"Expected shape ({DEFAULT_SEQUENCE_LENGTH}, 10), got {result.shape}"

        interp, _ = seq_interp.interpolate(times=times, return_valid=True)
        assert np.array_equal(
            result, interp
        ), "Data from default (no return_valid) should match data from return_valid=True"


def test_linear_interpolation_return_valid_false():
    with sequence_data_and_interpolator(
        data_kwargs={
            "n_signals": 10,
            "use_mem_mapped": False,
            "t_end": 5.0,
            "sampling_rate": 10.0,
        }
    ) as (timestamps, data, _, seq_interp):
        seq_interp.interpolation_mode = "linear"

        delta_t = 1.0 / 10.0
        times = timestamps[1 : DEFAULT_SEQUENCE_LENGTH + 1] + 0.5 * delta_t

        result = seq_interp.interpolate(times=times, return_valid=False)
        assert isinstance(result, np.ndarray), "Expected np.ndarray, not a tuple"
        assert result.shape == (
            DEFAULT_SEQUENCE_LENGTH,
            10,
        ), f"Expected shape ({DEFAULT_SEQUENCE_LENGTH}, 10), got {result.shape}"

        interp, _ = seq_interp.interpolate(times=times, return_valid=True)
        assert np.allclose(
            result, interp, equal_nan=True
        ), "Data from return_valid=False should match data from return_valid=True"


def test_linear_interpolation_default_return_valid():
    with sequence_data_and_interpolator(
        data_kwargs={
            "n_signals": 10,
            "use_mem_mapped": False,
            "t_end": 5.0,
            "sampling_rate": 10.0,
        }
    ) as (timestamps, data, _, seq_interp):
        seq_interp.interpolation_mode = "linear"

        delta_t = 1.0 / 10.0
        times = timestamps[1 : DEFAULT_SEQUENCE_LENGTH + 1] + 0.5 * delta_t

        result = seq_interp.interpolate(times=times)
        assert isinstance(result, np.ndarray), "Expected np.ndarray, not a tuple"
        assert result.shape == (
            DEFAULT_SEQUENCE_LENGTH,
            10,
        ), f"Expected shape ({DEFAULT_SEQUENCE_LENGTH}, 10), got {result.shape}"

        interp, _ = seq_interp.interpolate(times=times, return_valid=True)
        assert np.allclose(
            result, interp, equal_nan=True
        ), "Data from default (no return_valid) should match data from return_valid=True"


def test_interpolation_mode_not_implemented():
    with sequence_data_and_interpolator() as (_, _, _, seq_interp):
        seq_interp.interpolation_mode = "unsupported_mode"
        with pytest.raises(NotImplementedError):
            seq_interp.interpolate(np.array([0.0, 1.0, 2.0]), return_valid=True)


if __name__ == "__main__":
    pytest.main([__file__])


@pytest.mark.parametrize("shifts_per_signal", [False, True])
def test_nearest_neighbor_is_a_deprecated_name_for_previous_neighbor(
    shifts_per_signal,
):
    with sequence_data_and_interpolator(
        data_kwargs={"n_signals": 5, "shifts_per_signal": shifts_per_signal},
        interp_kwargs={"interpolation_mode": "previous_neighbor"},
    ) as (timestamps, _, _, previous):
        with pytest.warns(FutureWarning, match="returns the previous sample"):
            nearest = Interpolator.create(
                str(SEQUENCE_ROOT), interpolation_mode="nearest_neighbor"
            )
        assert nearest.interpolation_mode == "previous_neighbor"
        # 0.6 samples after each sample, the previous and the nearest sample differ.
        times = timestamps[:DEFAULT_SEQUENCE_LENGTH] + 0.6 * previous.time_delta
        np.testing.assert_array_equal(
            nearest.interpolate(times=times, return_valid=False),
            previous.interpolate(times=times, return_valid=False),
        )


def test_previous_neighbor_is_the_default():
    with sequence_data_and_interpolator() as (timestamps, data, _, seq_interp):
        assert seq_interp.interpolation_mode == "previous_neighbor"
        times = timestamps[:DEFAULT_SEQUENCE_LENGTH] + 0.6 * seq_interp.time_delta
        np.testing.assert_array_equal(
            seq_interp.interpolate(times=times, return_valid=False),
            data[:DEFAULT_SEQUENCE_LENGTH],
        )
