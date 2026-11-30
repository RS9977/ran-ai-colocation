"""Exceptions with CLI exit codes. No third-party imports."""


class SlotguardError(Exception):
    exit_code = 1


class BlockingCheckFailed(SlotguardError):
    """A check that must pass before measuring failed (probe, calibration, memory)."""

    exit_code = 2


class CalibrationInfeasible(BlockingCheckFailed):
    exit_code = 2


class GpuUnavailable(SlotguardError, RuntimeError):
    exit_code = 3


class BadInput(SlotguardError, ValueError):
    """Malformed run directory, block file or JSON file."""

    exit_code = 4
