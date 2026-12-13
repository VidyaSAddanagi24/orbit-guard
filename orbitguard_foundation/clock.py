
from datetime import datetime, timedelta, timezone


class SimulationClock:

    def __init__(self, start_time=None, step_seconds=10):
        self.start_time = start_time or datetime.now(timezone.utc)
        self.elapsed_seconds = 0
        self.step_seconds = step_seconds
        self.running = False

    def start(self):
        self.running = True

    def stop(self):
        self.running = False

    def reset(self):
        self.elapsed_seconds = 0
        self.running = False

    def tick(self):
        if self.running:
            self.elapsed_seconds += self.step_seconds

    @property
    def current_time(self):
        return self.start_time + timedelta(
            seconds=self.elapsed_seconds
        )

    def formatted_time(self):
        return self.current_time.strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
