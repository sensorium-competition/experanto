.. _generating_sample_data:

Experanto data format
======================

The **Experanto** data format is designed to handle individual experiments, each of which can include multiple modalities.
Currently, supported modalities include:

- **Screen** (e.g., visual stimuli presentation)
- **Responses** (e.g., recorded subject neural responses)
- **Behaviors** (e.g., treadmill movement, eye tracking data)

Each modality has its own dedicated folder containing the relevant data and metadata.

File structure
--------------
A typical experiment follows this structured hierarchy:

.. code-block:: text

    experiment/
      ├── screen/
      │   ├── data/
      │   │   ├── 00000.npy
      │   │   ├── 00001.mp4
      │   │   ├── ...
      │   ├── meta/
      │   │   ├── 00000.yml
      │   │   ├── 00001.yml
      │   │   ├── ...
      │   │   ├── means.npy
      │   │   ├── stds.npy
      │   ├── meta.yml
      │   ├── timestamps.npy
      ├── responses/
      │   ├── data.mem
      │   ├── meta.yml
      │   ├── meta/
      │   │   ├── means.npy
      │   │   ├── stds.npy
      ├── behaviors/ (similar structure to responses)

Screen data
-----------

``screen/meta.yml`` describes the modality as a whole:

.. code-block:: yaml

    modality: screen
    frame_rate: 60.0           # display refresh rate
    use_stimuli_names: false   # optional, see stimulus_name below
    number_channels: 1         # optional, channels of the output frames

``timestamps.npy`` holds one time stamp per displayed frame. Every trial (one
stimulus presentation) is described by ``meta/<key>.yml``, or by its entry in
``combined_meta.json``:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Meaning
   * - ``modality``
     - ``image``, ``video``, ``blank`` or ``invalid``
   * - ``first_frame_idx``
     - Index of the trial's first frame in ``timestamps.npy``
   * - ``num_frames``
     - Number of frames of a video trial (images and blanks have one)
   * - ``image_size``
     - ``[H, W]`` of the stored frames
   * - ``file_format``
     - ``.npy`` (default), ``.png``, ``.jpg``, ``.mp4``, ``.avi`` or ``.mov``
   * - ``encoded``
     - ``true`` for images and videos stored in an image or video format,
       ``false`` or absent for ``.npy``
   * - ``stimulus_name``
     - Data file name without extension, used if ``use_stimuli_names`` is set,
       so that trials showing the same stimulus share one file. Otherwise the
       file is ``data/<key><file_format>``.
   * - ``interleave_value``
     - Grey value of ``blank`` and ``invalid`` trials

Stored data:

- ``.npy``: images ``(H, W)`` or ``(H, W, C)``, videos ``(T, H, W)`` or
  ``(T, H, W, C)``.
- ``.png``/``.jpg``: read with OpenCV as RGB.
- ``.mp4``/``.avi``/``.mov``: decoded to RGB with torchcodec (see
  :doc:`installation`); any codec FFmpeg can decode. Tested with H.264
  (``yuv420p``, ``yuv444p`` and lossless RGB). Chroma subsampling
  (``yuv420p``) costs noticeable accuracy for colour stimuli; use ``yuv444p``
  or a lossless setting if colour fidelity matters.

:class:`~experanto.interpolators.ScreenInterpolator` returns frames of shape
``(n_valid, C, H, W)`` as ``float32``, with values as stored (``0`` to ``255``
for encoded data). ``C`` is ``number_channels``: single-channel data is
repeated, RGB(A) data is converted to luma (ITU-R BT.601) for
``number_channels: 1``, and an alpha channel is dropped for
``number_channels: 3``. Other combinations raise an error.

All trials must have the same frame size unless ``rescale`` and
``rescale_size`` are set in the interpolation options (as in the default
configuration), e.g. when blanks are stored at screen resolution and movies at
stimulus resolution.

Decoding video in DataLoader workers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Video decoders are opened lazily, once per process and file, so
``DataLoader(num_workers > 0)`` works with any multiprocessing start method.
Use ``persistent_workers=True`` to keep the decoders open across epochs.
Decoding on the GPU (interpolation option ``device: cuda``) is meant for the
main process (``num_workers=0``), since every worker would need its own CUDA
context.

Generating sample data
----------------------
A sample dataset for testing can be generated using the **allen_exporter** library, which provides neurological experiment data on mice in the **Experanto** format.

The `allen_exporter <https://github.com/sensorium-competition/allen-exporter>`_ repository contains tools to generate datasets that include all the modalities mentioned above.

For more details, visit the repository and follow the installation and usage instructions.


