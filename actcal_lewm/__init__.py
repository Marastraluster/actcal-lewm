"""ActCal-LeWM: Test-Time Action-Interface Calibration for Frozen LeWorldModel."""

from .perturbations import (
    PerturbationSpec,
    apply_action_shift,
    apply_visual_shift,
    make_domain_shift_matrix,
)

__all__ = [
    "PerturbationSpec",
    "apply_action_shift",
    "apply_visual_shift",
    "make_domain_shift_matrix",
]

try:
    from .interface import (
        ActionInterfaceResidual,
        require_frozen,
        scoring_only,
        tensor_hashes,
    )
    from .calibration import (
        CalibrationConfig,
        OnlineInterfaceCalibrator,
    )

    __all__ += [
        "ActionInterfaceResidual",
        "CalibrationConfig",
        "OnlineInterfaceCalibrator",
        "require_frozen",
        "scoring_only",
        "tensor_hashes",
    ]
except ModuleNotFoundError as exc:  # pragma: no cover
    if exc.name != "torch":
        raise

__version__ = "1.0.0"
