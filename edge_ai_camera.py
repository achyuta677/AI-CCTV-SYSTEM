import cv2
import numpy as np
import tensorflow as tf
import time
import paho.mqtt.publish as publish
import threading

# ---------------- CONFIG ----------------
RTSP_URL = "rtsp://zafir:Csm_12345@192.168.40.69:554/Streaming/Channels/1"

MODEL_PATH = "detect.tflite"
LABEL_PATH = "labelmap.txt"

MQTT_BROKER = "192.168.10.223"
MQTT_TOPIC = "edge/intrusion"

CONF_THRESHOLD = 0.35
ALERT_COOLDOWN = 5

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ---------------- GLOBALS ----------------
drawing = False
ZONE = None
start_point = None
last_alert_time = 0

latest_frame = None
frame_lock = threading.Lock()
running = True


# ---------------- RTSP THREAD CLASS ----------------
class RTSPCapture:
    def __init__(self, url):
        self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.ret, self.frame = self.cap.read()
        self.lock = threading.Lock()

        t = threading.Thread(target=self.update, daemon=True)
        t.start()

    def update(self):
        global running
        while running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.ret = ret
                    self.frame = frame

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return self.ret, self.frame.copy()


# ---------------- DRAW ZONE ----------------
def draw_zone(event, x, y, flags, param):
    global drawing, start_point, ZONE

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_point = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        ZONE = (start_point[0], start_point[1], x, y)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        ZONE = (start_point[0], start_point[1], x, y)
        print("✅ Zone set:", ZONE)


# ---------------- LOAD MODEL ----------------
with open(LABEL_PATH, 'r') as f:
    labels = [line.strip() for line in f.readlines()]

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

height = input_details[0]['shape'][1]
width = input_details[0]['shape'][2]


# ---------------- START CAMERA THREAD ----------------
cap = RTSPCapture(RTSP_URL)

cv2.namedWindow("Intrusion System")
cv2.setMouseCallback("Intrusion System", draw_zone)

print("🚀 System Running with Threaded RTSP...")


frame_count = 0

# ---------------- MAIN LOOP ----------------
while True:

    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
    imH, imW, _ = frame.shape

    intrusion = False

    # Draw zone
    if ZONE:
        x1, y1, x2, y2 = ZONE
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

    # ---------------- FRAME SKIP (SPEED BOOST) ----------------
    frame_count += 1
    if frame_count % 2 != 0:
        cv2.imshow("Intrusion System", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            running = False
            break
        continue

    # ---------------- PREPROCESS ----------------
    small = cv2.resize(frame, (width, height))
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    input_data = np.expand_dims(rgb, axis=0).astype(np.uint8)

    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()

    boxes = interpreter.get_tensor(output_details[0]['index'])[0]
    classes = interpreter.get_tensor(output_details[1]['index'])[0]
    scores = interpreter.get_tensor(output_details[2]['index'])[0]

    # ---------------- DETECTIONS ----------------
    for i in range(len(scores)):
        if scores[i] < CONF_THRESHOLD:
            continue

        class_id = int(classes[i]) + 1
        if class_id >= len(labels):
            continue

        if labels[class_id].lower() != "person":
            continue

        ymin = int(boxes[i][0] * imH)
        xmin = int(boxes[i][1] * imW)
        ymax = int(boxes[i][2] * imH)
        xmax = int(boxes[i][3] * imW)

        cx = (xmin + xmax) // 2
        cy = (ymin + ymax) // 2

        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

        # ---------------- INTRUSION CHECK ----------------
        if ZONE:
            x1, y1, x2, y2 = ZONE

            if x1 < cx < x2 and y1 < cy < y2:
                intrusion = True
                cv2.putText(frame, "🚨 INTRUSION",
                            (xmin, ymin - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255), 2)

    # ---------------- ALERT SYSTEM ----------------
    if intrusion and (time.time() - last_alert_time > ALERT_COOLDOWN):
        print("🚨 ALERT TRIGGERED!")

        try:
            publish.single(MQTT_TOPIC,
                           "Intrusion detected!",
                           hostname=MQTT_BROKER)
        except:
            print("MQTT failed")

        cv2.imwrite(f"intrusion_{int(time.time())}.jpg", frame)

        last_alert_time = time.time()

    # ---------------- DISPLAY ----------------
    cv2.imshow("Intrusion System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        running = False
        break


# ---------------- CLEANUP ----------------
cap.cap.release()
cv2.destroyAllWindows()