"""Analysis of planar limit-cycle systems (roadmap Phase E, ADR-0012).

``analysis.ode`` computes the reference objects of an oscillator from its vector
field: the limit cycle, its Floquet multipliers, and later the asymptotic phase and
isochrons. ``analysis.data`` estimates what it can from sampled, possibly noisy
trajectories: the cycle, the settling time, the winding direction. ``Cycle``
(``cycle.py``) is the closed curve both halves can produce; since the replanning of
2026-10-15 (ADR-0012 amendment) the ODE half comes first and starts from
``CrossSection``, ``PoincareMap`` and ``LimitCycle``, with ``Cycle`` one object among
several rather than the organizing one. ``analysis.model`` holds the analyses of a
trained model against a reference: ``phase_offset`` aligns the model's phase with a
cycle's.
"""

from .cycle import Cycle as Cycle
from .errors import NotConvergedError as NotConvergedError
from .model import (
    align_phase as align_phase,
    Deformation as Deformation,
    deformation as deformation,
    fit_phase_alignment as fit_phase_alignment,
    phase_offset as phase_offset,
    phase_sense as phase_sense,
    PhaseAlignment as PhaseAlignment,
)
