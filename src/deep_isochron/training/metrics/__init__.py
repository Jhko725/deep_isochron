"""The validation metrics: their contract, the metric families as classes, and the
pure functions they call (roadmap C3, ADR-0009).

- ``base`` holds the contract: ``AbstractMetric`` and its two kinds,
  ``AbstractBatchMetric`` and ``AbstractModelMetric``.
- ``batch`` holds the metrics accumulated over the validation batches
  (``PredictionError``, ``LatentExtent``, ``PhaseAmplitudeAgreement``,
  ``BijectionGrid``) with the functions that they wrap.
- ``model`` holds the metrics read from the model alone (``NormalFormPhysics``,
  ``AutoencoderPhysics``, ``FixedPoint``).
- ``phases`` holds ``align_phases``, the explicit form of the phase comparison shared
  with the plots, and the circular standard deviation.

``Evaluator`` in ``training/evaluation.py`` runs a list of these metrics over the
validation data.
"""

from .base import (
    AbstractBatchMetric as AbstractBatchMetric,
    AbstractMetric as AbstractMetric,
    AbstractModelMetric as AbstractModelMetric,
)
from .batch import (
    BijectionGrid as BijectionGrid,
    bounding_box_grid as bounding_box_grid,
    latent_extent as latent_extent,
    LatentExtent as LatentExtent,
    PhaseAmplitudeAgreement as PhaseAmplitudeAgreement,
    prediction_errors as prediction_errors,
    prediction_sums as prediction_sums,
    PredictionError as PredictionError,
)
from .model import (
    AutoencoderPhysics as AutoencoderPhysics,
    FixedPoint as FixedPoint,
    NormalFormPhysics as NormalFormPhysics,
)
from .phases import (
    align_phases as align_phases,
    circular_std as circular_std,
    circular_std_from_resultant as circular_std_from_resultant,
    PhaseAlignment as PhaseAlignment,
)
