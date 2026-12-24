"""Generate an independent phase archive from resolved Hydra inputs."""

from pathlib import Path

import hydra
import jax
from deep_isochron.experiment import build_reference, save_reference
from omegaconf import DictConfig


@hydra.main(
    version_base=None, config_path="../configs", config_name="generate_reference"
)
def main(cfg: DictConfig) -> None:
    """Print the verified content-addressed path."""
    jax.config.update("jax_enable_x64", True)
    print(save_reference(build_reference(cfg.reference), Path(cfg.directory)))


if __name__ == "__main__":
    main()
