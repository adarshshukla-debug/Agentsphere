from django.db import transaction
from django.utils import timezone

from chat.models import GenerationRun


def mark_run_failed(*, run_id, attempt, error_code):
    """
    Mark the matching active generation attempt as failed.

    Returns:
        True if the run was updated.
        False if the run no longer exists or no longer matches the
        expected processing attempt.
    """

    finished_at = timezone.now()

    with transaction.atomic():
        run = (
            GenerationRun.objects.select_for_update()
            .filter(
                id=run_id,
                status=GenerationRun.Status.PROCESSING,
                attempts=attempt,
            )
            .first()
        )

        if run is None:
            return False

        elapsed_seconds = (
            finished_at - run.started_at
        ).total_seconds()

        run.status = GenerationRun.Status.FAILED
        run.error_code = error_code
        run.finished_at = finished_at
        run.duration_ms = max(
            0,
            int(elapsed_seconds * 1000),
        )

        run.save(
            update_fields=[
                "status",
                "error_code",
                "finished_at",
                "duration_ms",
                "updated_at",
            ]
        )

    return True