import json
from pathlib import Path

import numpy as np
from fastdtw import fastdtw
from scipy.signal import find_peaks, savgol_filter

BASE_DIR = Path(__file__).resolve().parents[2]
TEMPLATES_DIR = BASE_DIR / "data" / "templates"


def smooth_series(values: list[float], window: int = 9, polyorder: int = 2) -> np.ndarray:
    """Wygładza szum pojedynczych klatek z MediaPipe filtrem Savitzky'ego-Golaya."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n < 5:
        return arr
    win = min(window, n if n % 2 == 1 else n - 1)
    if win <= polyorder:
        return arr
    return savgol_filter(arr, window_length=win, polyorder=polyorder)


def resample_curve(values: list[float] | np.ndarray, num_points: int = 50) -> list[float]:
    """Przeskalowuje krzywą do stałej liczby punktów (do wykresu DTW we Flutterze)."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return []
    if len(arr) == 1:
        return [round(float(arr[0]), 2)] * num_points
    old_x = np.linspace(0.0, 1.0, len(arr))
    new_x = np.linspace(0.0, 1.0, num_points)
    resampled = np.interp(new_x, old_x, arr)
    return [round(float(v), 2) for v in resampled]


def segment_pushup_reps(extracted_data: dict) -> list[dict]:
    """
    Automatycznie wykrywa i wycina pojedyncze powtórzenia pompek z całego nagrania.
    Odcina momenty ustawiania się przed kamerą i wstawania po serii.
    """
    fps = float(extracted_data.get("fps", 30.0))
    timestamps_ms = extracted_data["timestamps_ms"]
    angles = extracted_data["angles"]

    elbow_s = smooth_series(angles["elbow"])
    hip_s = smooth_series(angles["hip"])
    knee_s = smooth_series(angles["knee"])
    n = len(elbow_s)

    if n < 10:
        return []

    min_valley_dist = max(5, int(fps * 0.6))
    valleys, _ = find_peaks(-elbow_s, prominence=20.0, distance=min_valley_dist)
    peaks, _ = find_peaks(elbow_s, prominence=10.0, distance=max(3, int(fps * 0.3)))

    reps: list[dict] = []

    for i, v in enumerate(valleys):
        v = int(v)
        # Ignoruj zbyt płytkie zgięcia (np. poprawianie rąk)
        if elbow_s[v] > 135.0:
            continue

        left_bound = int(valleys[i - 1]) if i > 0 else 0
        right_bound = int(valleys[i + 1]) if i < len(valleys) - 1 else n - 1

        left_peaks = [int(p) for p in peaks if left_bound < p < v and (elbow_s[p] - elbow_s[v]) >= 25.0]
        start_idx = left_peaks[-1] if left_peaks else int(left_bound + np.argmax(elbow_s[left_bound : v + 1]))

        right_peaks = [int(p) for p in peaks if v < p < right_bound and (elbow_s[p] - elbow_s[v]) >= 25.0]
        end_idx = right_peaks[0] if right_peaks else int(v + np.argmax(elbow_s[v : right_bound + 1]))

        # Przytnij płaskie pauzy na górze przed startem i po końcu powtórzenia
        start_peak_val = elbow_s[start_idx]
        while start_idx < v - 2 and elbow_s[start_idx + 1] >= start_peak_val - 5.0:
            start_idx += 1

        end_peak_val = elbow_s[end_idx]
        while end_idx > v + 2 and elbow_s[end_idx - 1] >= end_peak_val - 5.0:
            end_idx -= 1

        duration_ms = timestamps_ms[end_idx] - timestamps_ms[start_idx]
        rom = max(float(elbow_s[start_idx]), float(elbow_s[end_idx])) - float(elbow_s[v])
        if duration_ms < 400 or rom < 25.0:
            continue

        sl = slice(start_idx, end_idx + 1)
        reps.append(
            {
                "rep_number": len(reps) + 1,
                "start_ms": int(timestamps_ms[start_idx]),
                "end_ms": int(timestamps_ms[end_idx]),
                "duration_ms": int(duration_ms),
                "min_elbow": round(float(np.min(elbow_s[sl])), 2),
                "max_elbow": round(float(np.max(elbow_s[sl])), 2),
                "min_hip": round(float(np.min(hip_s[sl])), 2),
                "min_knee": round(float(np.min(knee_s[sl])), 2),
                "angles": {
                    "elbow": [round(float(x), 2) for x in elbow_s[sl]],
                    "hip": [round(float(x), 2) for x in hip_s[sl]],
                    "knee": [round(float(x), 2) for x in knee_s[sl]],
                },
            }
        )

    return reps


def _euclidean_vec(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def load_template_reps(exercise: str = "pushup") -> list[dict]:
    template_path = TEMPLATES_DIR / f"{exercise}_template.json"
    if not template_path.exists():
        raise FileNotFoundError(f"Brak pliku wzorca: {template_path}. Uruchom najpierw build_templates.py")
    with template_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    reps = data.get("template_reps", [])
    if not reps:
        raise ValueError("Plik wzorca nie zawiera wyciętych powtórzeń (template_reps).")
    return reps


def analyze_pushup(user_extracted_data: dict, template_reps: list[dict] | None = None) -> dict:
    """Porównuje każde powtórzenie użytkownika ze wzorcem (Multivariate DTW + reguły)."""
    if template_reps is None:
        template_reps = load_template_reps("pushup")

    user_reps = segment_pushup_reps(user_extracted_data)
    if not user_reps:
        return {
            "exercise": "pushup",
            "reps_detected": 0,
            "overall_score": 0,
            "summary": "Nie wykryto żadnego pełnego powtórzenia pompek na nagraniu.",
            "feedback": [],
            "reps": [],
            "chart": {"template_elbow": [], "user_elbow": []},
        }

    # Referencyjne macierze cech [elbow, hip]
    ref_sequences = [
        np.column_stack([r["angles"]["elbow"], r["angles"]["hip"]])
        for r in template_reps
    ]
    ref_mean_min_elbow = float(np.mean([r["min_elbow"] for r in template_reps]))

    rep_results = []
    all_feedback = []
    best_ref_idx_for_chart = 0

    for rep in user_reps:
        user_seq = np.column_stack([rep["angles"]["elbow"], rep["angles"]["hip"]])

        # Wielowzorcowość: dopasowanie do najbliższego powtórzenia ze wzorca
        best_norm_dist = float("inf")
        best_ref_idx = 0
        for idx_ref, ref_seq in enumerate(ref_sequences):
            dist, path = fastdtw(user_seq, ref_seq, dist=_euclidean_vec)
            norm_dist = dist / max(len(path), 1)
            if norm_dist < best_norm_dist:
                best_norm_dist = norm_dist
                best_ref_idx = idx_ref

        best_ref_idx_for_chart = best_ref_idx

        # Przeliczenie średniego odchylenia kątowego (w stopniach) na wynik 0-100%
        # Progi do późniejszej kalibracji eksperymentalnej w części badawczej pracy
        rep_score = int(round(max(0.0, min(100.0, 100.0 - max(0.0, best_norm_dist - 5.0) * 2.5))))

        rep_issues = []
        time_sec = round(rep["start_ms"] / 1000.0, 1)

        # Reguła 1: Głębokość zejścia (względem wzorca + progu bezwzględnego)
        if rep["min_elbow"] > max(100.0, ref_mean_min_elbow + 20.0):
            rep_issues.append(
                {
                    "type": "warning",
                    "timestamp_sec": time_sec,
                    "title": f"Powtórzenie {rep['rep_number']}: Za płytkie zejście",
                    "details": f"Minimalny kąt łokcia wyniósł {rep['min_elbow']}° (zejdź niżej).",
                }
            )

        # Reguła 2: Stabilizacja bioder (zapadanie się odcinka lędźwiowego)
        if rep["min_hip"] < 155.0:
            rep_issues.append(
                {
                    "type": "warning",
                    "timestamp_sec": time_sec,
                    "title": f"Powtórzenie {rep['rep_number']}: Opadające biodra",
                    "details": f"Kąt w biodrze spadł do {rep['min_hip']}° — mocniej zepnij brzuch.",
                }
            )

        # Reguła 3: Pełny wyprost na górze
        if rep["max_elbow"] < 150.0:
            rep_issues.append(
                {
                    "type": "warning",
                    "timestamp_sec": time_sec,
                    "title": f"Powtórzenie {rep['rep_number']}: Brak pełnego wyprostu",
                    "details": f"Maksymalny kąt łokcia to {rep['max_elbow']}° (doprostuj ramiona na górze).",
                }
            )

        all_feedback.extend(rep_issues)
        rep_results.append(
            {
                "rep_number": rep["rep_number"],
                "start_ms": rep["start_ms"],
                "end_ms": rep["end_ms"],
                "score": rep_score,
                "dtw_avg_error_deg": round(best_norm_dist, 2),
                "min_elbow": rep["min_elbow"],
                "min_hip": rep["min_hip"],
                "issues": rep_issues,
            }
        )

    overall_score = int(round(float(np.mean([r["score"] for r in rep_results]))))

    if not all_feedback:
        all_feedback.append(
            {
                "type": "ok",
                "timestamp_sec": 0.0,
                "title": "Technika poprawna",
                "details": "Głębokość i stabilizacja tułowia mieszczą się w normie wzorca.",
            }
        )

    # Krzywe (50 pkt) do wykresu DTW w aplikacji (dla środkowego / reprezentatywnego powtórzenia)
    mid_rep = user_reps[len(user_reps) // 2]
    chart_template = resample_curve(template_reps[best_ref_idx_for_chart]["angles"]["elbow"], 50)
    chart_user = resample_curve(mid_rep["angles"]["elbow"], 50)

    return {
        "exercise": "pushup",
        "reps_detected": len(rep_results),
        "overall_score": overall_score,
        "summary": "Bardzo dobra forma" if overall_score >= 80 else "Wymaga korekty techniki",
        "feedback": all_feedback,
        "reps": rep_results,
        "chart": {
            "template_elbow": chart_template,
            "user_elbow": chart_user,
        },
    }
