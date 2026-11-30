"""Explicit placeholder for the intentionally excluded tactile subsystem."""


class TactileNotImplementedError(NotImplementedError):
    """Raised when a migrated environment requests TacEx/UIPC tactile data."""


class TactileManager:
    def __init__(self, *_args, **_kwargs):
        raise TactileNotImplementedError(
            "Tactile sensors are intentionally excluded from the NewtonBench migration."
        )
