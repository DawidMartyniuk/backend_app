import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.services.dtw_analyzer import segment_pushup_reps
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

    all_template_reps = []

    for video_path in videos:
        print(f"\nPrzetwarzanie: {video_path.name}...")
        data = extract_pushup_angles(video_path)
        reps = segment_pushup_reps(data)

        print(f"  Strona: {data['detected_side']} | Wykryte powtórzenia: {len(reps)}")
        for r in reps:
            r["source_file"] = video_path.name
            all_template_reps.append(r)
            print(
                f"    Rep #{r['rep_number']}: "
                f"{r['start_ms']/1000:.2f}s - {r['end_ms']/1000:.2f}s | "
                f"łokieć: {r['min_elbow']}°..{r['max_elbow']}° | "
                f"biodro min: {r['min_hip']}° | kolano min: {r['min_knee']}°"
            )

    template_payload = {
        "exercise": "pushup",
        "total_template_reps": len(all_template_reps),
        "template_reps": all_template_reps,
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(template_payload, f, indent=2, ensure_ascii=False)

    print(f"\nZapisano {len(all_template_reps)} wzorcowych powtórzeń do: {out_path}")


if __name__ == "__main__":
    build_pushup_template()
