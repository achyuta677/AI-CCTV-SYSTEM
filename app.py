from flask import Flask, render_template, Response, jsonify, request
import cv2
import threading
import numpy as np

import config
from camera import RTSPCamera
from detector import Detector

app = Flask(__name__)

camera = RTSPCamera(config.RTSP_URL)
detector = Detector(config.MODEL_PATH, config.LABEL_PATH)

frame_lock = threading.Lock()
latest_frame = None

ZONE_MASK = None
intrusion_flag = False


def process():
    global latest_frame, intrusion_flag

    while True:
        ret, frame = camera.read()
        if not ret:
            continue

        frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
        detections = detector.detect(frame)

        intrusion_flag = False

        if ZONE_MASK is not None:
            overlay = frame.copy()
            overlay[ZONE_MASK == 255] = (255, 0, 0)
            frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)

        for d in detections:
            x1, y1, x2, y2 = d["box"]
            cx1, cy1 = d["center"]
            cx2, cy2 = d["bottom"]

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

            inside = False

            if ZONE_MASK is not None:
                if 0 <= cx1 < 640 and 0 <= cy1 < 480:
                    if ZONE_MASK[cy1, cx1] == 255:
                        inside = True

                if 0 <= cx2 < 640 and 0 <= cy2 < 480:
                    if ZONE_MASK[cy2, cx2] == 255:
                        inside = True

            if inside:
                intrusion_flag = True
                cv2.putText(frame, "INTRUSION", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

        with frame_lock:
            latest_frame = frame.copy()


def gen():
    while True:
        with frame_lock:
            if latest_frame is None:
                continue
            frame = latest_frame.copy()

        _, buffer = cv2.imencode('.jpg', frame)

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(gen(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/status')
def status():
    return jsonify({"intrusion": intrusion_flag})


@app.route('/set_zone', methods=['POST'])
def set_zone():
    global ZONE_MASK

    pts = np.array([[p["x"], p["y"]] for p in request.json["points"]], np.int32)

    mask = np.zeros((480, 640), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)

    ZONE_MASK = mask

    return {"status": "ok"}


@app.route('/clear_zone', methods=['POST'])
def clear_zone():
    global ZONE_MASK
    ZONE_MASK = None
    return {"status": "cleared"}


# 🔥 RTSP CHANGE API
@app.route('/set_rtsp', methods=['POST'])
def set_rtsp():
    global camera

    url = request.json.get("rtsp")

    if not url:
        return {"status": "error"}

    camera.restart(url)

    return {"status": "ok"}


if __name__ == "__main__":
    threading.Thread(target=process, daemon=True).start()
    app.run(host="0.0.0.0", port=5000)