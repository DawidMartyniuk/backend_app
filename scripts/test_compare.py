import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.services.dtw_analyzer import analyze_pushup
from app.services.pose_extractor import extract_pushup_angles

if len(sys.argv) < 2:
    print("Użycie: python scripts/test_compare.py <sciezka_do_wideo>")
    sys.exit(1)

video_path = Path(sys.argv[1])
print(f"Analizowanie: {video_path}...")

extracted = extract_pushup_angles(video_path)
result = analyze_pushup(extracted)

# Ukryj długie tablice wykresu przy wydruku w terminalu
result_to_print = {k: v for k, v in result.items() if k != "chart"}
print(json.dumps(result_to_print, indent=2, ensure_ascii=False))
