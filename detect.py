import cv2
import argparse

def detect_faces(face_net, image, confidence_threshold=0.7):
    img_copy = image.copy()
    h, w = img_copy.shape[:2]

    blob = cv2.dnn.blobFromImage(
        img_copy,
        1.0,
        (300, 300),
        (104, 117, 123),
        True,
        False
    )

    face_net.setInput(blob)
    detections = face_net.forward()

    boxes = []

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > confidence_threshold:
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)

            boxes.append((x1, y1, x2, y2))
            cv2.rectangle(
                img_copy,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                max(1, h // 150)
            )

    return img_copy, boxes


parser = argparse.ArgumentParser()
parser.add_argument("--image")
args = parser.parse_args()

FACE_PROTO = "opencv_face_detector.pbtxt"
FACE_MODEL = "opencv_face_detector_uint8.pb"

AGE_PROTO = "age_deploy.prototxt"
AGE_MODEL = "age_net.caffemodel"

GENDER_PROTO = "gender_deploy.prototxt"
GENDER_MODEL = "gender_net.caffemodel"

CHANNEL_MEANS = (78.4263377603, 87.7689143744, 114.895847746)

AGE_BUCKETS = [
    "(0-2)", "(4-6)", "(8-12)", "(15-20)",
    "(25-32)", "(38-43)", "(48-53)", "(60-100)"
]

GENDER_LABELS = ["Male", "Female"]

face_net = cv2.dnn.readNet(FACE_MODEL, FACE_PROTO)
age_net = cv2.dnn.readNet(AGE_MODEL, AGE_PROTO)
gender_net = cv2.dnn.readNet(GENDER_MODEL, GENDER_PROTO)

video = cv2.VideoCapture(args.image if args.image else 0)
PADDING = 20

while cv2.waitKey(1) < 0:
    has_frame, frame = video.read()
    if not has_frame:
        break

    output_img, face_boxes = detect_faces(face_net, frame)

    for (x1, y1, x2, y2) in face_boxes:
        face_roi = frame[
            max(0, y1 - PADDING):min(y2 + PADDING, frame.shape[0] - 1),
            max(0, x1 - PADDING):min(x2 + PADDING, frame.shape[1] - 1)
        ]

        blob = cv2.dnn.blobFromImage(
            face_roi,
            1.0,
            (227, 227),
            CHANNEL_MEANS,
            False
        )

        gender_net.setInput(blob)
        gender = GENDER_LABELS[gender_net.forward()[0].argmax()]

        age_net.setInput(blob)
        age = AGE_BUCKETS[age_net.forward()[0].argmax()]

        label = f"{gender}, {age}"

        cv2.putText(
            output_img,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

    cv2.imshow("Age and Gender Detection", output_img)
    cv2.waitKey(0)
    break

video.release()
cv2.destroyAllWindows()
