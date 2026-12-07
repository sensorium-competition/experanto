"""Check an experanto session or modality folder once, after writing it."""

from __future__ import annotations

import warnings
from pathlib import Path

import yaml

from .interpolators import Interpolator

# Modalities that Interpolator.create can load
BUILTIN_MODALITIES = ("sequence", "screen", "time_interval", "spikes", "events")


def health_check(folder: str | Path) -> list[str]:
    """Load every modality folder and run its slow checks.

    Loading checks what is cheap, such as the metadata and the file sizes. A
    health check also runs the checks that need a pass over all data, for
    example that event and spike times are sorted within each channel. Run it
    once after writing or copying a dataset, not on every load.

    Parameters
    ----------
    folder : str or pathlib.Path
        A session folder whose subfolders hold one modality each, or a single
        modality folder containing ``meta.yml``.

    Returns
    -------
    list of str
        One message per problem, each naming its folder. Empty if the folder
        is healthy. Errors and warnings raised while loading are reported as
        problems. Folders whose modality has no built-in interpolator are
        skipped.
    """
    folder = Path(folder)
    if (folder / "meta.yml").exists():
        modality_folders = [folder]
    else:
        modality_folders = sorted(
            d for d in folder.iterdir() if (d / "meta.yml").exists()
        )

    problems = []
    for modality_folder in modality_folders:
        with open(modality_folder / "meta.yml") as f:
            modality = (yaml.safe_load(f) or {}).get("modality")
        if modality not in BUILTIN_MODALITIES:
            continue
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                interpolator = Interpolator.create(str(modality_folder))
            except Exception as error:  # report every way loading can fail
                problems.append(f"{modality_folder}: cannot be loaded: {error}")
                continue
            try:
                problems.extend(interpolator.health_check())
            finally:
                interpolator.close()
        for w in caught:
            message = str(w.message)
            if str(modality_folder) not in message:
                message = f"{modality_folder}: {message}"
            problems.append(message)
    return problems
