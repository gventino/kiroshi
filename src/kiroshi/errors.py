"""Exceptions raised by kiroshi."""

from __future__ import annotations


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


class StepError(KiroshiError):
    """A step failed; says where (`path`), with what input, and chains the original exception.

    Errors that kiroshi raises itself (invalid machines, merge conflicts, ...) are not wrapped.
    """

    def __init__(self, message: str, path: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.path = path

    def __reduce__(self) -> tuple[type[StepError], tuple[str, tuple[str, ...]]]:
        # only the message and the path cross process boundaries (the input frame can be large)
        return (StepError, (str(self), self.path))


class BackendUnavailableError(KiroshiError):
    """An array backend was asked for but cannot run here (library not installed, or no device)."""


class HostFallbackWarning(UserWarning):
    """An operation has no implementation on the frame's backend, so it ran on the CPU with two copies."""


class WiringError(KiroshiError):
    """A step reads a field that no earlier step writes (found by `ko.check` before running)."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("\n".join(["pipeline wiring problems:", *(f"  - {problem}" for problem in problems)]))
        self.problems = problems
