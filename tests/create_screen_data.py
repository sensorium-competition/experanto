import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import yaml

SCREEN_ROOT = Path("tests/screen_data")

STORAGE_MODES = ("npy", "lossless", "lossy")


@contextmanager
def create_screen_data(
    duration=10.0,
    frame_shape=(32, 48),
    fps=10.0,
    image_frame_count=10,
    num_videos=1,
    storage="npy",
    seed=0,
):
    """Create a screen-modality folder and yield ``(timestamps, frames)``.

    ``frames`` is the uint8 ground truth for every global frame index, shape
    ``(n_frames, H, W)`` for grayscale or ``(n_frames, H, W, 3)`` for RGB, so
    tests can compare interpolator output against the source rather than
    against a second decode of the same file.

    The first ``image_frame_count`` frames are stored as single-image trials,
    the rest are split over ``num_videos`` video trials.

    storage:
        "npy"      -- float32 .npy arrays (uint8 values), exact.
        "lossless" -- PNG images and lossless RGB H.264 (libx264rgb, qp 0) .mp4,
                      decoded output must match the source exactly.
        "lossy"    -- JPEG images and H.264 yuv420p .mp4, output must match the
                      source within a compression tolerance.
    """
    if storage not in STORAGE_MODES:
        raise ValueError(f"storage must be one of {STORAGE_MODES}, got {storage}")
    encoded = storage != "npy"

    try:
        data_dir = SCREEN_ROOT / "data"
        meta_dir = SCREEN_ROOT / "meta"
        data_dir.mkdir(parents=True, exist_ok=True)
        meta_dir.mkdir(parents=True, exist_ok=True)

        n_frames = int(np.floor(duration * fps))
        timestamps = np.linspace(0.0, duration, n_frames, endpoint=False)
        np.save(SCREEN_ROOT / "timestamps.npy", timestamps)

        frames = make_frames(n_frames, frame_shape, np.random.default_rng(seed))
        image_size = list(frame_shape[:2])

        # Image trials
        n_images = min(image_frame_count, n_frames)
        for i in range(n_images):
            if storage == "npy":
                file_ext = ".npy"
                np.save(data_dir / f"{i:05d}.npy", frames[i].astype(np.float32))
            else:
                file_ext = ".png" if storage == "lossless" else ".jpg"
                _save_image(frames[i], data_dir / f"{i:05d}{file_ext}")

            _write_meta(
                meta_dir / f"{i:05d}.yml",
                {
                    "first_frame_idx": i,
                    "image_size": image_size,
                    "modality": "image",
                    "tier": "train",
                    "file_format": file_ext,
                    "encoded": encoded,
                },
            )

        # Video trials for the remaining frames
        video_frames = frames[n_images:]
        if len(video_frames) > 0:
            frames_per_vid = int(np.ceil(len(video_frames) / num_videos))
            for vid_idx in range(num_videos):
                start = vid_idx * frames_per_vid
                end = min(start + frames_per_vid, len(video_frames))
                chunk = video_frames[start:end]
                if len(chunk) == 0:
                    continue

                file_idx = n_images + vid_idx
                if storage == "npy":
                    file_ext = ".npy"
                    np.save(data_dir / f"{file_idx:05d}.npy", chunk.astype(np.float32))
                else:
                    file_ext = ".mp4"
                    _save_video(
                        chunk,
                        data_dir / f"{file_idx:05d}.mp4",
                        fps,
                        lossless=storage == "lossless",
                    )

                _write_meta(
                    meta_dir / f"{file_idx:05d}.yml",
                    {
                        "first_frame_idx": n_images + start,
                        "num_frames": len(chunk),
                        "image_size": image_size,
                        "modality": "video",
                        "tier": "train",
                        "file_format": file_ext,
                        "encoded": encoded,
                        "fps": fps,
                    },
                )

        _write_meta(
            SCREEN_ROOT / "meta.yml",
            {"modality": "screen", "frame_rate": fps, "encoded": encoded},
        )

        yield timestamps, frames
    finally:
        shutil.rmtree(SCREEN_ROOT, ignore_errors=True)


def make_frames(n_frames, frame_shape, rng):
    """Deterministic uint8 frames: each frame (and channel) is an independent
    smooth random pattern, so neighbouring frames and channels are clearly
    distinguishable but still compress well."""
    h, w = frame_shape[:2]
    c = frame_shape[2] if len(frame_shape) == 3 else 1
    coarse = rng.uniform(0, 255, size=(n_frames, 4, 6, c)).astype(np.float32)
    frames = np.stack(
        [
            cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC).reshape(h, w, c)
            for f in coarse
        ]
    )
    frames = np.clip(np.round(frames), 0, 255).astype(np.uint8)
    return frames if c > 1 else frames[..., 0]


def _write_meta(path, meta):
    with open(path, "w") as f:
        yaml.safe_dump(meta, f)


def _save_image(frame, path):
    # cv2 expects BGR for colour images
    img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if frame.ndim == 3 else frame
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if path.suffix == ".jpg" else []
    if not cv2.imwrite(str(path), img, params):
        raise RuntimeError(f"Failed to write image {path}")


def _save_video(frames, path, fps, lossless):
    """Encode uint8 frames (T, H, W) or (T, H, W, 3), RGB, with the ffmpeg CLI."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg CLI is required to generate encoded test videos")
    if frames.ndim == 3:  # grayscale -> stacked RGB
        frames = np.repeat(frames[..., np.newaxis], 3, axis=-1)
    t, h, w, _ = frames.shape

    if lossless:
        codec = ["-c:v", "libx264rgb", "-qp", "0"]
    else:
        codec = ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"]

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-",
        *codec,
        str(path),
    ]  # fmt: skip
    subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), check=True)
