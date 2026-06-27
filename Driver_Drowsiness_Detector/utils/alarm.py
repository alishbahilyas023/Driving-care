import winsound
import threading
import config


class Alarm:
    def __init__(self):
        self.is_playing = False
        self.alarm_count = 0

    def play_alarm(self):
        if self.is_playing:
            return

        self.is_playing = True
        self.alarm_count += 1

        def _play():
            for _ in range(3):
                winsound.Beep(config.ALARM_FREQUENCY, config.ALARM_DURATION)
                import time
                time.sleep(0.15)
            self.is_playing = False

        thread = threading.Thread(target=_play, daemon=True)
        thread.start()

    def stop(self):
        self.is_playing = False
