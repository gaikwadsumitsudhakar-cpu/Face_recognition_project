"""Face detection (YuNet) and recognition (SFace).

python face_app.py                       # webcam
python face_app.py --source group.jpg    # image
python face_app.py --source clip.mp4     # video
"""
import argparse
from pathlib import Path

import cv2

DETECT_MODEL = "face_detection_yunet_2023mar.onnx"
RECOG_MODEL = "face_recognition_sface_2021dec.onnx"
THRESHOLD = 0.363  # cosine similarity needed to accept a name
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}


def load_models():
    for path in (DETECT_MODEL, RECOG_MODEL):
        if not Path(path).is_file():
            raise SystemExit(f"Model file missing: {path} (see README.md)")
    detector = cv2.FaceDetectorYN.create(DETECT_MODEL, "", (320, 320), 0.8)
    recognizer = cv2.FaceRecognizerSF.create(RECOG_MODEL, "")
    return detector, recognizer


def shrink(img, max_side=1280):
    """Make very large pictures smaller."""
    scale = max_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img


def detect(detector, img):
    h, w = img.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(img)
    return [] if faces is None else faces


def embed(recognizer, img, face):
    aligned = recognizer.alignCrop(img, face)
    return recognizer.feature(aligned).copy()


def load_known(detector, recognizer, folder="known"):
    """Read known/<person name>/<photos> into a list of (name, embedding)."""
    known = []
    for path in sorted(Path(folder).glob("*/*")):
        if path.suffix.lower() not in IMAGE_TYPES:
            continue
        img = cv2.imread(str(path))
        if img is None:
            print("Cannot read", path)
            continue
        img = shrink(img, 640)
        faces = detect(detector, img)
        if len(faces) != 1:
            print(f"Skipped {path}: need exactly 1 face, found {len(faces)}")
            continue
        known.append((path.parent.name, embed(recognizer, img, faces[0])))
    print(f"Loaded {len(known)} known face photo(s)")
    return known


def identify(recognizer, feature, known):
    best_name, best_score = "Unknown", THRESHOLD
    for name, known_feature in known:
        score = recognizer.match(
            feature, known_feature, cv2.FaceRecognizerSF_FR_COSINE)
        if score > best_score:
            best_name, best_score = name, score
    return best_name


def annotate(img, detector, recognizer, known):
    """Draw a box and a name on every face."""
    faces = detect(detector, img)
    # Take all embeddings before drawing, so drawings do not affect them
    names = [identify(recognizer, embed(recognizer, img, f), known)
             for f in faces]
    for face, name in zip(faces, names):
        x, y, w, h = face[:4].astype(int)
        color = (0, 0, 255) if name == "Unknown" else (0, 255, 0)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        cv2.putText(img, name, (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0",
                        help="camera number, image file or video file")
    source = parser.parse_args().source

    detector, recognizer = load_models()
    known = load_known(detector, recognizer)

    # Single image
    if Path(source).suffix.lower() in IMAGE_TYPES:
        img = cv2.imread(source)
        if img is None:
            raise SystemExit(f"Cannot read image: {source}")
        result = annotate(shrink(img), detector, recognizer, known)
        cv2.imwrite("result.jpg", result)
        print("Saved result.jpg")
        cv2.imshow("Result - press any key", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    # Webcam or video file
    video = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not video.isOpened():
        raise SystemExit(f"Cannot open: {source}")
    while True:
        ok, frame = video.read()
        if not ok:
            break
        frame = annotate(shrink(frame), detector, recognizer, known)
        cv2.imshow("Press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    video.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
