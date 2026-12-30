from pathlib import Path
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "data" / "models" / "pose_landmarker_full.task"

# Indeksy punktów anatomicznych w 33-punktowym modelu BlazePose
SIDE_LANDMARKS = {
    "left": {
        "shoulder": 11,
        "elbow": 13,
        "wrist": 15,
        "hip": 23,
        "knee": 25,
        "ankle": 27,
    },
    "right": {
        "shoulder": 12,
        "elbow": 14,
        "wrist": 16,
        "hip": 24,
        "knee": 26,
        "ankle": 28,
    },
}


def ensure_model_downloaded() -> Path:
    """Pobiera plik modelu MediaPipe PoseLandmarker, jeśli jeszcze go nie ma."""
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Pobieranie modelu MediaPipe do {MODEL_PATH}...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model pobrany.")
    return MODEL_PATH


def calculate_angle(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> float:
    """Oblicza kąt (0-180°) w stawie b utworzony przez punkty a-b-c."""
    a_arr = np.array(a, dtype=np.float64)
    b_arr = np.array(b, dtype=np.float64)
    c_arr = np.array(c, dtype=np.float64)

    radians = np.arctan2(c_arr[1] - b_arr[1], c_arr[0] - b_arr[0]) - np.arctan2(
        a_arr[1] - b_arr[1], a_arr[0] - b_arr[0]
    )
    angle = float(np.abs(radians * 180.0 / np.pi))
    if angle > 180.0:
        angle = 360.0 - angle
    return round(angle, 2)


def extract_pushup_angles(video_path: str | Path) -> dict:
    """Wyciąga szeregi czasowe kątów dla pompek z pliku wideo."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Nie znaleziono pliku wideo: {video_path}")

    model_path = ensure_model_downloaded()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Nie udało się otworzyć pliku wideo: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    raw_frames: list[tuple[int, list]] = []
    side_visibility = {"left": 0.0, "right": 0.0}
    frame_index = 0
    last_timestamp_ms = -1

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Monotoniczny znacznik czasu wymagany przez tryb VIDEO
            timestamp_ms = int(round((frame_index * 1000.0) / fps))
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms
            frame_index += 1

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if not result.pose_landmarks:
                continue

            landmarks = result.pose_landmarks[0]
            raw_frames.append((timestamp_ms, landmarks))

            for side, idx_map in SIDE_LANDMARKS.items():
                side_visibility[side] += sum(
                    landmarks[idx].visibility for idx in idx_map.values()
                )

    cap.release()

    if not raw_frames:
        raise ValueError("MediaPipe nie wykryło sylwetki na żadnej klatce nagrania.")

    chosen_side = "left" if side_visibility["left"] >= side_visibility["right"] else "right"
    idx = SIDE_LANDMARKS[chosen_side]

    timestamps_ms: list[int] = []
    angles: dict[str, list[float]] = {
        "elbow": [],     # bark -> łokieć -> nadgarstek (głębokość pompki)
        "hip": [],       # bark -> biodro -> kolano (linia tułowia / zapadanie bioder)
        "shoulder": [],  # łokieć -> bark -> biodro (praca ramion)
        "knee": [],      # biodro -> kolano -> kostka (wyprost nóg)
    }

    for ts_ms, landmarks in raw_frames:
        def pt(landmark_index: int) -> tuple[float, float]:
            lm = landmarks[landmark_index]
            return (lm.x * width, lm.y * height)

        shoulder = pt(idx["shoulder"])
        elbow = pt(idx["elbow"])
        wrist = pt(idx["wrist"])
        hip = pt(idx["hip"])
        knee = pt(idx["knee"])
        ankle = pt(idx["ankle"])

        timestamps_ms.append(ts_ms)
        angles["elbow"].append(calculate_angle(shoulder, elbow, wrist))
        angles["hip"].append(calculate_angle(shoulder, hip, knee))
        angles["shoulder"].append(calculate_angle(elbow, shoulder, hip))
        angles["knee"].append(calculate_angle(hip, knee, ankle))

    return {
        "source_file": video_path.name,
        "exercise": "pushup",
        "fps": round(float(fps), 2),
        "resolution": {"width": width, "height": height},
        "frames_total": frame_index,
        "frames_detected": len(timestamps_ms),
        "detected_side": chosen_side,
        "timestamps_ms": timestamps_ms,
        "angles": angles,
    }
