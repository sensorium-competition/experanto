import numpy as np
import pytest

from experanto.health import health_check
from experanto.interpolators import EventInterpolator, Interpolator, SpikeInterpolator

from .create_events_data import (
    EVENTS_ROOT,
    create_events_data,
    events_data_and_interpolator,
)
from .create_spikes_data import spikes_data_and_interpolator


def expected_counts(gt_events, starts, ends):
    return np.array(
        [
            [np.sum((ev >= s) & (ev < e)) for ev in gt_events]
            for s, e in zip(starts, ends, strict=True)
        ],
        dtype=np.float64,
    )


def test_factory_returns_event_interpolator():
    with events_data_and_interpolator() as (_, interp):
        assert type(interp) is EventInterpolator
        assert interp.n_signals == 3
        assert interp.channel_names is None


def test_spikes_modality_is_an_event_interpolator():
    with spikes_data_and_interpolator(data_kwargs={"n_neurons": 4}) as (gt, interp):
        assert isinstance(interp, SpikeInterpolator)
        assert isinstance(interp, EventInterpolator)
        assert interp.spikes is interp.events
        assert interp.indices is interp.offsets
        assert interp.indices[-1] == sum(len(s) for s in gt)


@pytest.mark.parametrize("align", ["center", "left", "right"])
def test_counts_match_ground_truth(align):
    window = 0.4
    with events_data_and_interpolator(
        data_kwargs={"duration": 20.0, "n_channels": 4},
        interp_kwargs={"interpolation_window": window, "interpolation_align": align},
    ) as (gt, interp):
        times = np.sort(np.random.default_rng(1).uniform(1.0, 19.0, 50))
        counts = interp.interpolate(times)
        offset = {"center": -window / 2, "left": 0.0, "right": -window}[align]
        np.testing.assert_array_equal(
            counts, expected_counts(gt, times + offset, times + offset + window)
        )


def test_binary_output():
    window = 0.5
    with events_data_and_interpolator(
        data_kwargs={"duration": 20.0, "rate": 1.0},
        interp_kwargs={
            "interpolation_window": window,
            "interpolation_align": "left",
            "output": "binary",
        },
    ) as (gt, interp):
        times = np.arange(0.0, 19.5, 0.05)
        out = interp.interpolate(times)
        expected = (expected_counts(gt, times, times + window) > 0).astype(np.float64)
        np.testing.assert_array_equal(out, expected)
        assert set(np.unique(out)) <= {0.0, 1.0}


def test_binary_output_rejects_smoothing():
    with create_events_data():
        with pytest.raises(ValueError, match="smoothing_sigma"):
            Interpolator.create(str(EVENTS_ROOT), output="binary", smoothing_sigma=1.0)


def test_unknown_output_raises():
    with create_events_data():
        with pytest.raises(ValueError, match="Unknown output"):
            Interpolator.create(str(EVENTS_ROOT), output="rate")


def test_empty_channel_counts_zero():
    with events_data_and_interpolator(
        data_kwargs={"n_channels": 3, "empty_channels": (1,)}
    ) as (_, interp):
        counts = interp.interpolate(np.linspace(1.0, 99.0, 30))
        assert np.all(counts[:, 1] == 0)
        assert interp.events_between(0.0, 100.0, [1])[0].size == 0


def test_events_between_by_index_and_name():
    names = ["prex", "inh", "postx"]
    with events_data_and_interpolator(data_kwargs={"channel_names": names}) as (
        gt,
        interp,
    ):
        assert interp.channel_names == names
        start, end = 12.3, 45.6
        expected = [ev[(ev >= start) & (ev < end)] for ev in gt]

        for got, exp in zip(interp.events_between(start, end), expected, strict=True):
            np.testing.assert_array_equal(got, exp)

        got = interp.events_between(start, end, ["postx", 0])
        np.testing.assert_array_equal(got[0], expected[2])
        np.testing.assert_array_equal(got[1], expected[0])


def test_events_between_is_half_open():
    with events_data_and_interpolator(data_kwargs={"n_channels": 1}) as (gt, interp):
        t = gt[0][10]
        assert t in interp.events_between(t, t + 1.0)[0]
        assert t not in interp.events_between(t - 1.0, t)[0]


def test_unknown_channel_name_raises():
    with events_data_and_interpolator(
        data_kwargs={"channel_names": ["a", "b", "c"]}
    ) as (_, interp):
        with pytest.raises(KeyError, match="Unknown channel"):
            interp.events_between(0.0, 1.0, ["d"])
        with pytest.raises(IndexError):
            interp.events_between(0.0, 1.0, [3])


def test_channel_name_without_names_raises():
    with events_data_and_interpolator() as (_, interp):
        with pytest.raises(ValueError, match="no channel_names"):
            interp.events_between(0.0, 1.0, ["prex"])


@pytest.mark.parametrize(
    "overrides, error, match",
    [
        ({"channel_names": ["a", "b"]}, ValueError, "2 names for 3 channels"),
        ({"channel_names": ["a", "a", "b"]}, ValueError, "unique"),
        ({"n_signals": 5}, ValueError, "Mismatch"),
        ({"channel_offsets": [1, 2, 3, 4]}, ValueError, "starts at 0"),
        ({"channel_offsets": [0, 600, 500, 1500]}, ValueError, "non-decreasing"),
        ({"channel_offsets": [0, 500, 1000, 1499]}, ValueError, "ends at"),
    ],
)
def test_malformed_meta_raises(overrides, error, match):
    with create_events_data(meta_overrides=overrides):
        with pytest.raises(error, match=match):
            Interpolator.create(str(EVENTS_ROOT))


def test_events_folder_with_spike_indices_raises():
    """An events folder must use channel_offsets, not the spikes modality's key."""
    with create_events_data(
        meta_overrides={"channel_offsets": None, "spike_indices": [0, 500, 1000, 1500]}
    ):
        with pytest.raises(KeyError, match="channel_offsets"):
            Interpolator.create(str(EVENTS_ROOT))


@pytest.mark.parametrize("cache_data", [False, True])
def test_memmap_loading(cache_data):
    with events_data_and_interpolator(
        data_kwargs={"use_mem_mapped": True}, interp_kwargs={"cache_data": cache_data}
    ) as (gt, interp):
        assert isinstance(interp.events, np.memmap) is not cache_data
        np.testing.assert_array_equal(np.asarray(interp.events), np.concatenate(gt))


def test_invalid_times_are_dropped():
    with events_data_and_interpolator(data_kwargs={"duration": 10.0}) as (_, interp):
        times = np.array([-1.0, 0.5, 5.0, 11.0])
        counts, valid = interp.interpolate(times, return_valid=True)
        assert counts.shape == (2, 3)
        np.testing.assert_array_equal(times[valid], [0.5, 5.0])


@pytest.mark.parametrize("align, counted", [("left", True), ("right", False)])
def test_interpolate_windows_are_half_open(align, counted):
    """An event at the queried time opens a left window and closes a right one."""
    with events_data_and_interpolator(
        data_kwargs={"n_channels": 1},
        interp_kwargs={"interpolation_window": 1e-6, "interpolation_align": align},
    ) as (gt, interp):
        t = gt[0][100]
        assert interp.interpolate(np.array([t]))[0, 0] == float(counted)


def test_smoothing_on_events():
    from scipy.ndimage import gaussian_filter1d

    times = np.arange(1.0, 99.0, 0.1)
    with events_data_and_interpolator(
        interp_kwargs={"interpolation_window": 0.1, "smoothing_sigma": 2.0}
    ) as (_, smoothed):
        out = smoothed.interpolate(times)
    with events_data_and_interpolator(interp_kwargs={"interpolation_window": 0.1}) as (
        _,
        raw,
    ):
        expected = gaussian_filter1d(raw.interpolate(times), sigma=2.0, axis=0)
    np.testing.assert_allclose(out, expected)


def test_memmap_interpolate_matches_ground_truth():
    with events_data_and_interpolator(
        data_kwargs={"use_mem_mapped": True},
        interp_kwargs={"interpolation_window": 0.5, "interpolation_align": "left"},
    ) as (gt, interp):
        assert isinstance(interp.events, np.memmap)
        times = np.linspace(1.0, 98.0, 40)
        np.testing.assert_array_equal(
            interp.interpolate(times), expected_counts(gt, times, times + 0.5)
        )


@pytest.mark.parametrize("use_mem_mapped", [False, True])
def test_folder_without_events_loads(use_mem_mapped):
    with events_data_and_interpolator(
        data_kwargs={
            "n_channels": 2,
            "empty_channels": (0, 1),
            "use_mem_mapped": use_mem_mapped,
        }
    ) as (_, interp):
        assert interp.events.size == 0
        assert np.all(interp.interpolate(np.array([1.0, 2.0])) == 0)


@pytest.mark.parametrize("use_mem_mapped", [False, True])
@pytest.mark.parametrize("change", [1, -1])
def test_stored_length_mismatch_raises(use_mem_mapped, change):
    def modify(flat):
        return np.append(flat, 1.0) if change > 0 else flat[:-1]

    with create_events_data(use_mem_mapped=use_mem_mapped, modify_stored=modify):
        with pytest.raises(ValueError, match="ends at"):
            Interpolator.create(str(EVENTS_ROOT))


def test_health_check_finds_unsorted_channel():
    def swap_in_channel_one(flat):
        flat[[510, 511]] = flat[[511, 510]]
        return flat

    with create_events_data(modify_stored=swap_in_channel_one):
        Interpolator.create(str(EVENTS_ROOT)).close()  # loading does not scan
        (problem,) = health_check(EVENTS_ROOT)
        assert "channel 1" in problem and "not sorted" in problem


def test_non_integer_offsets_raise():
    with create_events_data(meta_overrides={"channel_offsets": [0, 500.5, 1000, 1500]}):
        with pytest.raises(ValueError, match="integers"):
            Interpolator.create(str(EVENTS_ROOT))


def test_channel_arguments_are_type_checked():
    with events_data_and_interpolator(
        data_kwargs={"channel_names": ["prex", "inh", "postx"]}
    ) as (_, interp):
        with pytest.raises(TypeError, match="single string"):
            interp.events_between(0.0, 1.0, "inh")
        for bad in (1.7, True):
            with pytest.raises(TypeError):
                interp.events_between(0.0, 1.0, [bad])
        assert len(interp.events_between(0.0, 1.0, [np.int64(2)])) == 1


def test_close_releases_memmap():
    with create_events_data(use_mem_mapped=True):
        interp = Interpolator.create(str(EVENTS_ROOT))
        interp.close()
        assert not hasattr(interp, "events")


def test_spikes_folder_with_channel_offsets_raises():
    """A spikes folder must keep spike_indices; channel_offsets is the events key."""
    with create_events_data(meta_overrides={"modality": "spikes"}):
        with pytest.raises(KeyError, match="spike_indices"):
            Interpolator.create(str(EVENTS_ROOT))


def test_spikes_stays_lenient_on_names_and_extra_events(tmp_path):
    """Spike folders that loaded before this change still load, with a warning."""
    import yaml

    spikes = np.sort(np.random.default_rng(0).uniform(0, 10, 20))
    np.save(tmp_path / "spikes.npy", np.append(spikes, [99.0, 98.0]))
    meta = {
        "modality": "spikes",
        "start_time": 0.0,
        "end_time": 10.0,
        "spike_indices": [0, 12, 20],
        "channel_names": ["u1", "u1"],
    }
    (tmp_path / "meta.yml").write_text(yaml.safe_dump(meta))
    with pytest.warns(UserWarning) as record:
        interp = Interpolator.create(str(tmp_path))
    assert len(record) == 2
    assert interp.channel_names is None
    assert interp.indices[-1] == 20  # the extra events are never read


@pytest.mark.parametrize("use_mem_mapped", [False, True])
def test_nan_in_channel_raises(use_mem_mapped):
    def put_nan(flat):
        flat[505] = np.nan
        return flat

    with create_events_data(use_mem_mapped=use_mem_mapped, modify_stored=put_nan):
        (problem,) = health_check(EVENTS_ROOT)
        assert "channel 1" in problem and "NaN" in problem


def test_health_check_reads_memmap_without_cache():
    def swap(flat):
        flat[[510, 511]] = flat[[511, 510]]
        return flat

    with events_data_and_interpolator(
        data_kwargs={"use_mem_mapped": True, "modify_stored": swap}
    ) as (_, interp):
        assert isinstance(interp.events, np.memmap)
        assert len(interp.health_check()) == 1


def test_yaml_boolean_channel_names_raise(tmp_path):
    """Unquoted on/off become booleans in YAML and must not turn into 'True'."""
    (tmp_path / "meta.yml").write_text(
        "modality: events\nstart_time: 0.0\nend_time: 10.0\n"
        "channel_offsets: [0, 1, 2]\nchannel_names: [on, off]\n"
    )
    np.save(tmp_path / "events.npy", np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="Quote"):
        Interpolator.create(str(tmp_path))


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"channel_names": "abc"}, "must be a list"),
        ({"channel_offsets": [0, 500, None, 1500]}, "list of integers"),
        ({"channel_offsets": [0, "500", 1000, 1500]}, "list of integers"),
    ],
)
def test_malformed_meta_gives_clear_message(overrides, match):
    with create_events_data(meta_overrides=overrides):
        with pytest.raises(ValueError, match=match):
            Interpolator.create(str(EVENTS_ROOT))


def test_spikes_warn_where_earlier_versions_loaded(tmp_path):
    """Unsorted spikes and offsets that skip leading spikes loaded before."""
    import yaml

    spikes = np.array([9.0, 1.0, 3.0, 4.0, 2.0])  # neuron 1 unsorted
    np.save(tmp_path / "spikes.npy", spikes)
    meta = {
        "modality": "spikes",
        "start_time": 0.0,
        "end_time": 10.0,
        "spike_indices": [1, 3, 5],  # skips the first spike
    }
    (tmp_path / "meta.yml").write_text(yaml.safe_dump(meta))
    with pytest.warns(UserWarning) as record:
        interp = Interpolator.create(str(tmp_path))
    assert "starts at 0" in " ".join(str(w.message) for w in record)
    assert "not sorted" in interp.health_check()[0]
    assert interp.n_signals == 2


def test_spikes_keep_loading_like_earlier_versions(tmp_path):
    """A short spikes.npy and decreasing offsets warn, and no spike is dropped."""
    import yaml

    np.save(tmp_path / "spikes.npy", np.arange(10.0))
    meta = {
        "modality": "spikes",
        "start_time": 0.0,
        "end_time": 20.0,
        "spike_indices": [0, 8, 6, 12],  # decreasing, and past the end
    }
    (tmp_path / "meta.yml").write_text(yaml.safe_dump(meta))
    with pytest.warns(UserWarning) as record:
        interp = Interpolator.create(
            str(tmp_path), interpolation_window=100.0, interpolation_align="left"
        )
    messages = " ".join(str(w.message) for w in record)
    assert "non-decreasing" in messages and "holds 10 events" in messages
    assert len(interp.spikes) == 10
    # neuron 0 keeps all 8 spikes, neuron 1 is empty, neuron 2 is cut at 10
    np.testing.assert_array_equal(interp.interpolate(np.array([0.0]))[0], [8, 0, 4])


def test_spike_attributes_stay_assignable():
    with spikes_data_and_interpolator(data_kwargs={"n_neurons": 2}) as (_, interp):
        interp.spikes = np.asarray(interp.spikes)
        assert interp.events is interp.spikes
        interp.indices = interp.indices.copy()
        assert interp.offsets is interp.indices


def test_negative_offsets_raise_for_events():
    with create_events_data(meta_overrides={"channel_offsets": [0, -5, 1000, 1500]}):
        with pytest.raises(ValueError, match="list of integers"):
            Interpolator.create(str(EVENTS_ROOT))


def test_integer_channel_names_become_strings():
    with events_data_and_interpolator(
        data_kwargs={"channel_names": [101, 102, 205]}
    ) as (gt, interp):
        assert interp.channel_names == ["101", "102", "205"]
        assert len(interp.events_between(0.0, 100.0, ["205"])[0]) == len(gt[2])


def test_two_dimensional_events_file_raises():
    def as_column(flat):
        return flat[:, None]

    with create_events_data(modify_stored=as_column):
        with pytest.raises(ValueError, match="1-D"):
            Interpolator.create(str(EVENTS_ROOT))


def test_memmap_with_trailing_bytes_raises():
    with create_events_data(use_mem_mapped=True):
        with open(EVENTS_ROOT / "events.mem", "ab") as f:
            f.write(b"xx")
        with pytest.raises(ValueError, match="not a multiple"):
            Interpolator.create(str(EVENTS_ROOT))


def test_alignment_changed_after_init_raises():
    with events_data_and_interpolator() as (_, interp):
        interp.interpolation_align = "centre"
        with pytest.raises(ValueError, match="Unknown alignment"):
            interp.interpolate(np.array([1.0]))


def test_health_check_on_a_session_folder(tmp_path):
    """Problems name their folder, broken folders are reported, and folders
    without a built-in interpolator are skipped."""
    import shutil

    import yaml

    with create_events_data():
        shutil.copytree(EVENTS_ROOT, tmp_path / "good_events")
    with create_events_data(meta_overrides={"n_signals": 7}):
        shutil.copytree(EVENTS_ROOT, tmp_path / "broken_events")
    (tmp_path / "odor_trials").mkdir()
    (tmp_path / "odor_trials" / "meta.yml").write_text(
        yaml.safe_dump({"modality": "odor"})
    )
    (tmp_path / "notes").mkdir()

    (problem,) = health_check(tmp_path)
    assert "broken_events" in problem and "cannot be loaded" in problem
    assert health_check(tmp_path / "good_events") == []


def test_spike_warnings_point_at_the_caller(tmp_path):
    import yaml

    np.save(tmp_path / "spikes.npy", np.arange(5.0))
    meta = {
        "modality": "spikes",
        "start_time": 0.0,
        "end_time": 10.0,
        "spike_indices": [0, 3],
    }  # two extra spikes
    (tmp_path / "meta.yml").write_text(yaml.safe_dump(meta))
    with pytest.warns(UserWarning, match="holds 5 events") as record:
        Interpolator.create(str(tmp_path))
    assert record[0].filename == __file__


def test_experanto_exports_health_check():
    import experanto

    assert experanto.health_check is health_check


def test_flat_events_between_matches_the_list_form():
    names = ["prex", "inh", "postx"]
    with events_data_and_interpolator(
        data_kwargs={"channel_names": names, "empty_channels": (1,)}
    ) as (gt, interp):
        start, end = 12.3, 45.6
        expected = interp.events_between(start, end)
        interp.events_format = "flat"
        times, offsets = interp.events_between(start, end)
        assert times.dtype == np.float64 and offsets.dtype == np.int64
        np.testing.assert_array_equal(
            offsets, np.cumsum([0] + [len(e) for e in expected])
        )
        for i, exp in enumerate(expected):
            np.testing.assert_array_equal(times[offsets[i] : offsets[i + 1]], exp)

        # A subset of channels, in the order given.
        times, offsets = interp.events_between(start, end, ["postx", 0])
        np.testing.assert_array_equal(times[offsets[0] : offsets[1]], expected[2])
        np.testing.assert_array_equal(times[offsets[1] : offsets[2]], expected[0])

        # Half-open, as the list form.
        t = gt[0][10]
        times, offsets = interp.events_between(t, t + 1.0, [0])
        assert t in times
        times, offsets = interp.events_between(t - 1.0, t, [0])
        assert t not in times


def test_flat_events_between_with_no_events_in_range():
    with events_data_and_interpolator(data_kwargs={"n_channels": 2}) as (_, interp):
        interp.events_format = "flat"
        times, offsets = interp.events_between(1e6, 1e6 + 1.0)
        assert times.size == 0
        np.testing.assert_array_equal(offsets, [0, 0, 0])


def test_events_format_is_checked(tmp_path):
    with events_data_and_interpolator() as (_, interp):
        root = interp.root_folder
        with pytest.raises(ValueError, match="events_format"):
            EventInterpolator(str(root), events_format="ragged")
        assert (
            EventInterpolator(str(root), events_format="flat").events_format == "flat"
        )
