<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/source/_static/logo/experanto-logo-dark.svg">
    <img alt="experanto" src="docs/source/_static/logo/experanto-logo-light.svg" width="420">
  </picture>
</p>

<p align="center">
  <b>Load neuroscience experiments and sample every recording at the same time points.</b>
</p>

<p align="center">
  <a href="https://experanto.readthedocs.io/"><img alt="Docs" src="https://readthedocs.org/projects/experanto/badge/?version=latest"></a>
  <img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-14202b">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-ff1493"></a>
</p>

Experanto is a Python package for interpolating recordings and stimuli in neuroscience experiments. It loads single or multiple experiments and builds efficient dataloaders for machine learning.

> [!IMPORTANT]
> If you're interested in contributing or looking for a **Google Summer of Code** project, we discuss ideas and planned features in this [ideas thread](https://github.com/sensorium-competition/experanto/discussions/101). Please share your thoughts there before opening a PR.

## Features

- Load and query multi-modal data (neural responses, eye tracking, treadmill, visual stimuli) through a single `Experiment` class.
- Interpolate any modality at arbitrary time points, with linear or nearest-neighbor interpolation.
- Combine recording sessions into a single dataloader.
- Configure sampling rates, normalization, transforms and filtering in YAML.
- Train with native PyTorch `Dataset` and `DataLoader` implementations.

## Installation

```bash
git clone https://github.com/sensorium-competition/experanto.git
cd experanto
pip install -e .
```

### Note

To replicate the `generate_sample` example, use the following command (see [allen_exporter](https://github.com/sensorium-competition/allen-exporter)):

```bash
pip install -e /path/to/allen_exporter
```

To replicate the `sensorium_example` (see [sensorium_2023](https://github.com/ecker-lab/sensorium_2023)), install neuralpredictors (see [neuralpredictors](https://github.com/sinzlab/neuralpredictors)) as well:

```bash
pip install -e /path/to/neuralpredictors
pip install -e /path/to/sensorium_2023
```

## Quick Start

### Loading an Experiment

```python
from experanto.experiment import Experiment

# Load a single experiment
exp = Experiment("/path/to/experiment")

# Query data at specific time points
import numpy as np
times = np.linspace(0, 10, 100)  # 100 time points over 10 seconds

# Get interpolated data from all devices
data = exp.interpolate(times)

# Or from a specific device
responses = exp.interpolate(times, device="responses")
```

### Configuration

Experanto uses YAML configuration files. See `configs/default.yaml` for all options:

```yaml
dataset:
  modality_config:
    responses:
      sampling_rate: 8
      chunk_size: 16
      transforms:
        normalization: "standardize"
    screen:
      sampling_rate: 30
      chunk_size: 60
      transforms:
        normalization: "normalize"

dataloader:
  batch_size: 16
  num_workers: 2
```

## Documentation

Full documentation is available at [Read the Docs](https://experanto.readthedocs.io/).

- [Installation Guide](https://experanto.readthedocs.io/en/latest/concepts/installation.html)
- [Getting Started](https://experanto.readthedocs.io/en/latest/concepts/getting_started.html)
- [API Reference](https://experanto.readthedocs.io/en/latest/api.html)
- [Configuration Options](https://experanto.readthedocs.io/en/latest/concepts/demo_configs.html)

## Contributing

Contributions are welcome! Please read our [Contributing Guide](CONTRIBUTING.md) and open an issue or submit a pull request on [GitHub](https://github.com/sensorium-competition/experanto).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
