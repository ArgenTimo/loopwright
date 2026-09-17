"""Error hierarchy shared across packages. Exit codes per ARCHITECTURE §15."""

from __future__ import annotations


class LoopwrightError(Exception):
    exit_code = 1


class ValidationFailure(LoopwrightError):
    exit_code = 2


class CheckFailure(LoopwrightError):
    exit_code = 3


class QuotaExceeded(LoopwrightError):
    """Usage limit / rate limit hit (LLM or YouTube)."""

    exit_code = 4

    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class LoopClosureError(LoopwrightError):
    """A periodic quantity would not complete an integer number of cycles per loop (I2)."""


class JobCancelled(LoopwrightError):
    """Raised inside a stage when the job's cancel token is set (ARCHITECTURE §21.4)."""


# ---------------------------------------------------------------- external integrations (M3+)
class CredentialInvalid(LoopwrightError):
    """A credential was missing or rejected (401/403). Never retried."""


class RateLimited(QuotaExceeded):
    """HTTP 429 from an external API; ``retry_after`` in seconds when the server said so."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message, retry_after_s=retry_after)
        self.retry_after = retry_after


class UpstreamError(LoopwrightError):
    """The remote service failed (5xx / timeouts) after the retry budget was spent."""


class ContractError(LoopwrightError):
    """A response did not match the shape the integration expects."""
