from pathlib import Path
def find_videos(root: Path) -> list[Path]:
    return list(root.rglob('*.mp4'))
