"""Run the bundled OpenCV age-range and binary-label classifiers locally."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2

MODELS = Path(__file__).resolve().parent
CHANNEL_MEANS = (78.4263377603, 87.7689143744, 114.895847746)
AGE_BUCKETS = ("(0-2)", "(4-6)", "(8-12)", "(15-20)", "(25-32)", "(38-43)", "(48-53)", "(60-100)")
GENDER_LABELS = ("Male", "Female")


def clip_box(coordinates, width, height):
    x1, y1, x2, y2 = (
        int(value * scale) for value, scale in zip(coordinates, (width, height, width, height))
    )
    x1, x2 = (min(width, max(0, value)) for value in (x1, x2))
    y1, y2 = (min(height, max(0, value)) for value in (y1, y2))
    return (x1, y1, x2, y2) if x1 < x2 and y1 < y2 else None


class Classifier:
    def __init__(self):
        self.face = cv2.dnn.readNet(str(MODELS / "opencv_face_detector_uint8.pb"),
                                    str(MODELS / "opencv_face_detector.pbtxt"))
        self.age = cv2.dnn.readNet(str(MODELS / "age_net.caffemodel"),
                                   str(MODELS / "age_deploy.prototxt"))
        self.gender = cv2.dnn.readNet(str(MODELS / "gender_net.caffemodel"),
                                      str(MODELS / "gender_deploy.prototxt"))
        for model in (self.face, self.age, self.gender):
            model.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            model.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def predict(self, frame, threshold):
        height, width = frame.shape[:2]
        self.face.setInput(cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104, 117, 123), swapRB=True))
        results = []
        for detection in self.face.forward()[0, 0]:
            confidence = float(detection[2])
            if confidence < threshold:
                continue
            box = clip_box(detection[3:7], width, height)
            if box is None:
                continue
            x1, y1, x2, y2 = box
            roi = frame[max(0, y1 - 20):min(height, y2 + 20), max(0, x1 - 20):min(width, x2 + 20)]
            blob = cv2.dnn.blobFromImage(roi, 1.0, (227, 227), CHANNEL_MEANS)
            self.age.setInput(blob)
            self.gender.setInput(blob)
            results.append({
                "box": box,
                "face_score": round(confidence, 4),
                "age_bucket": AGE_BUCKETS[self.age.forward()[0].argmax()],
                "model_gender_label": GENDER_LABELS[self.gender.forward()[0].argmax()],
            })
        return results


def draw(frame, results):
    for result in results:
        x1, y1, x2, y2 = result["box"]
        cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 0), 2)
        label = f"{result['model_gender_label']}, {result['age_bucket']}"
        cv2.putText(frame, label, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 255, 255), 2, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Path to a still image. Omit for webcam mode.")
    parser.add_argument("--json", action="store_true", help="Print image predictions and CPU inference time.")
    parser.add_argument("--output", type=Path, help="Write an annotated image without opening a window.")
    parser.add_argument("--threshold", type=float, default=0.7, help="Minimum face detection score.")
    args = parser.parse_args()

    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be greater than zero and at most one")
    if args.image is None and (args.json or args.output):
        parser.error("--json and --output require --image")

    try:
        if args.image is not None:
            if args.output and args.output.resolve() == args.image.resolve():
                parser.error("--output must be different from the input image")
            frame = cv2.imread(str(args.image))
            if frame is None:
                parser.error(f"Could not read image: {args.image}")
            model = Classifier()
            started = perf_counter()
            results = model.predict(frame, args.threshold)
            elapsed_ms = (perf_counter() - started) * 1000
            if args.json:
                print(json.dumps({"faces": results, "inference_ms": round(elapsed_ms, 2)}))
            if args.output or not args.json:
                draw(frame, results)
                if args.output:
                    if not cv2.imwrite(str(args.output), frame):
                        parser.error(f"Could not write image: {args.output}")
                else:
                    cv2.imshow("Age and gender model outputs", frame)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
            return

        model = Classifier()
        camera = cv2.VideoCapture(0)
        try:
            if not camera.isOpened():
                parser.error("Could not open the default camera")
            while True:
                ok, frame = camera.read()
                if not ok:
                    parser.error("Could not read a frame from the camera")
                draw(frame, model.predict(frame, args.threshold))
                cv2.imshow("Age and gender model outputs (Q or Esc to quit)", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
        finally:
            camera.release()
            cv2.destroyAllWindows()
    except cv2.error as error:
        parser.exit(1, f"OpenCV could not complete the request: {error}\n")


if __name__ == "__main__":
    main()
