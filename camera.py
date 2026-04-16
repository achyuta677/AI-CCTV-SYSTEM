import cv2
import threading

class RTSPCamera:
    def __init__(self, url):
        self.url = url
        self.cap = None
        self.frame = None
        self.lock = threading.Lock()
        self.running = True

        self.start()

    def start(self):
        self.cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        threading.Thread(target=self.update, daemon=True).start()

    def update(self):
        while self.running:
            if self.cap is None:
                continue

            for _ in range(2):
                self.cap.grab()

            ret, frame = self.cap.read()

            if ret:
                with self.lock:
                    self.frame = frame

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return True, self.frame.copy()

    def restart(self, new_url):
        print("🔄 Switching camera...")

        self.running = False

        if self.cap:
            self.cap.release()

        self.url = new_url
        self.running = True
        self.start()