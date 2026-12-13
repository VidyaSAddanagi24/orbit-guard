
from datetime import datetime, timezone


def create_event(
    object_name,
    event_type,
    message,
    severity="INFO"
):
    return {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "object": object_name,
        "event_type": event_type,
        "severity": severity,
        "message": message
    }
