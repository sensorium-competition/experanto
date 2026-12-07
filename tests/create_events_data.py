import shutil
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np
import yaml

from experanto.interpolators import Interpolator

EVENTS_ROOT = Path("tests/events_data")


@contextmanager
def create_events_data(
    duration=100.0,
    n_channels=3,
    rate=5.0,
    channel_names=None,
    use_mem_mapped=False,
    empty_channels=(),
    meta_overrides=None,
    modify_stored=None,
    seed=0,
):
    """
    Context manager that writes a temporary ``events`` modality folder.

    Parameters
    ----------
    channel_names : list of str, optional
        Written to meta.yml as ``channel_names`` if given.
    empty_channels : iterable of int
        Channels that get no events.
    meta_overrides : dict, optional
        Entries added to (or, with value None, removed from) meta.yml, for
        testing malformed metadata.
    modify_stored : callable, optional
        Applied to the flat event array before it is written, for testing
        malformed data files. The ground truth stays unmodified.

    Yields
    ------
    list[np.ndarray]
        The sorted event times of each channel, the ground truth.
    """
    rng = np.random.default_rng(seed)
    try:
        EVENTS_ROOT.mkdir(parents=True, exist_ok=True)

        events = []
        offsets = [0]
        for channel in range(n_channels):
            n_events = 0 if channel in empty_channels else int(duration * rate)
            events.append(np.sort(rng.uniform(0, duration, n_events)))
            offsets.append(offsets[-1] + n_events)
        flat = np.concatenate(events).astype(np.float64)
        if modify_stored is not None:
            flat = modify_stored(flat.copy())

        if use_mem_mapped and flat.size == 0:
            (EVENTS_ROOT / "events.mem").touch()  # np.memmap cannot create empty files
        elif use_mem_mapped:
            fp = np.memmap(
                EVENTS_ROOT / "events.mem", dtype="float64", mode="w+", shape=flat.shape
            )
            fp[:] = flat[:]
            fp.flush()
            del fp
        else:
            np.save(EVENTS_ROOT / "events.npy", flat)

        meta = {
            "modality": "events",
            "n_signals": n_channels,
            "channel_offsets": offsets,
            "start_time": 0.0,
            "end_time": duration,
        }
        if channel_names is not None:
            meta["channel_names"] = list(channel_names)
        if use_mem_mapped:
            meta["is_mem_mapped"] = True
            meta["dtype"] = "float64"
        for key, value in (meta_overrides or {}).items():
            if value is None:
                meta.pop(key, None)
            else:
                meta[key] = value

        with open(EVENTS_ROOT / "meta.yml", "w") as f:
            yaml.safe_dump(meta, f)

        yield events

    finally:
        if EVENTS_ROOT.exists():
            shutil.rmtree(EVENTS_ROOT)


@contextmanager
def events_data_and_interpolator(data_kwargs=None, interp_kwargs=None):
    """Yield the ground-truth events and an interpolator created from meta.yml."""
    data_kwargs = data_kwargs or {}
    interp_kwargs = interp_kwargs or {}

    with create_events_data(**data_kwargs) as gt_events:
        with closing(Interpolator.create(str(EVENTS_ROOT), **interp_kwargs)) as interp:
            yield gt_events, interp
