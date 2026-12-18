import logging
from contextlib import contextmanager
from time import perf_counter


logger = logging.getLogger("agentsphere.timing")


@contextmanager
def measure_stage(*, stage, run_id, attempt):
    """
    Log the elapsed time of one generation stage.

    Logs the stage name, run ID, attempt number, outcome, and duration.
    It does not log message content or model output.
    """

    started = perf_counter()
    outcome = "success"

    try:
        yield

    except Exception:
        outcome = "error"
        raise

    finally:
        duration_ms = (perf_counter() - started) * 1000

        logger.info(
            "generation_stage run_id=%s attempt=%s "
            "stage=%s outcome=%s duration_ms=%.2f",
            run_id,
            attempt,
            stage,
            outcome,
            duration_ms,
        )