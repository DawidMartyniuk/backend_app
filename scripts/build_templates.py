import json
import sys
from pathlib import Path

# Dodanie katalogu backend/ do ścieżki importów
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.services.pose_extractor import extract_pushup_angles

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


def build_pushup_template() -> None:
    ref_dir = BASE_DIR / "data" / "reference_videos" / "pushup"
    out_path = BASE_DIR / "data" / "templates" / "pushup_template.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    videos = sorted(
        p for p in ref_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise FileNotFoundError(f"Brak plików wideo w {ref_dir}")

    references = []
    for video_path in videos:
        print(f"\nPrzetwarzanie: {video_path.name}...")
        data = extract_pushup_angles(video_path)
        references.append(data)

        elbow = data["angles"]["elbow"]
        hip = data["angles"]["hip"]
        knee = data["angles"]["knee"]

        print(f"  Wykryta strona: {data['detected_side']}")
        print(f"  Klatki z sylwetką: {data['frames_detected']} / {data['frames_total']} ({data['fps']} FPS)")
        print(f"  Kąt łokcia (elbow): min={min(elbow)}°, max={max(elbow)}°")
        print(f"  Kąt biodra (hip):   min={min(hip)}°, max={max(hip)}°")
        print(f"  Kąt kolana (knee):  min={min(knee)}°, max={max(knee)}°")

    template_payload = {
        "exercise": "pushup",
        "references": references,
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(template_payload, f, indent=2, ensure_ascii=False)

    print(f"\nZapisano wzorzec do: {out_path}")


if __name__ == "__main__":
    build_pushup_template()
