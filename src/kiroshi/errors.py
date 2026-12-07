"""Exceptions raised by kiroshi."""


class KiroshiError(Exception):
    """Base class for every kiroshi error."""


class InvalidMachineError(KiroshiError):
    """A machine's structure is inconsistent (unknown, unreachable or dead-end states, shadowed guards)."""


class NoTransitionError(KiroshiError):
    """No transition holds from a non-final state."""


class StepLimitError(KiroshiError):
    """A machine ran more steps than its limit, usually a cycle without exit."""


class MergeConflictError(KiroshiError):
    """Two parallel branches wrote the same field or key."""


class MissingParamsError(KiroshiError):
    """A step whose parameters have no defaults was called before `configure`."""
