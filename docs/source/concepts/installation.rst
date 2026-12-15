Installation
============

**Experanto** requires Python 3.10+.

The package works on top of `jupyter/datascience-notebooks`, but the minimum requirements are:

- ``numpy``
- ``pandas``
- ``torch``

to install the package, clone it into a local repository and run::

    pip install -e /path/to/folder/experanto

Encoded video
-------------

Screen data stored as encoded video (``.mp4``, ``.avi``, ``.mov``) is decoded
with `torchcodec <https://github.com/pytorch/torchcodec>`_, an optional
dependency::

    pip install -e "/path/to/folder/experanto[video]"

torchcodec needs a system FFmpeg (major versions 4 to 8 for the pinned
torchcodec 0.9), e.g. ``conda install -c conda-forge "ffmpeg<9"`` or the
package of your Linux distribution. torchcodec does not declare which PyTorch
it needs; the ``video`` extra pins a version that matches Experanto's PyTorch
pin. ``.npy`` data and images (``.png``, ``.jpg``) do not need torchcodec.
