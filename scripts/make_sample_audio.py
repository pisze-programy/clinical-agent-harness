from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "data" / "samples" / "call_pat101.mp3"

DIALOGUE_TURNS: list[tuple[str, str]] = [
    ("Samantha", "Good morning Martha. Thanks for joining our follow-up telehealth call today."),
    ("Daniel", "Good morning doctor. My right knee has been sore and swollen for three days."),
    (
        "Samantha",
        "I see you are currently taking warfarin five milligrams once daily and lisinopril "
        "ten milligrams daily.",
    ),
    ("Daniel", "Yes, that is right. I also still have penicillin listed as a drug allergy."),
    ("Daniel", "Can I take ibuprofen four hundred milligrams for this knee pain?"),
    (
        "Samantha",
        "Hold on. Let me check whether ibuprofen interacts with warfarin and recommend "
        "a safer pain relief option.",
    ),
]


def build_sample_mp3(output_path: Path, pause_sec: float = 0.45) -> Path:
    if shutil.which("say") is None:
        raise RuntimeError("macOS 'say' command is required to synthesize sample voices.")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("'ffmpeg' is required to stitch dialogue tracks into MP3.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="clinical_sample_") as tmp_str:
        tmp_dir = Path(tmp_str)
        silence_wav = tmp_dir / "silence.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=16000:cl=mono",
                "-t",
                str(pause_sec),
                str(silence_wav),
            ],
            check=True,
        )

        concat_entries: list[str] = []
        for idx, (voice, text) in enumerate(DIALOGUE_TURNS):
            raw_aiff = tmp_dir / f"turn_{idx:02d}.aiff"
            norm_wav = tmp_dir / f"turn_{idx:02d}.wav"
            subprocess.run(["say", "-v", voice, "-o", str(raw_aiff), text], check=True)
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(raw_aiff),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(norm_wav),
                ],
                check=True,
            )
            concat_entries.append(f"file '{norm_wav}'")
            if idx < len(DIALOGUE_TURNS) - 1:
                concat_entries.append(f"file '{silence_wav}'")

        concat_list = tmp_dir / "concat.txt"
        concat_list.write_text("\n".join(concat_entries) + "\n", encoding="utf-8")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "64k",
                str(output_path),
            ],
            check=True,
        )

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate two-voice doctor/patient sample MP3.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output MP3 path.")
    args = parser.parse_args()
    result = build_sample_mp3(args.output)
    print(f"Created sample call audio: {result}")


if __name__ == "__main__":
    main()
