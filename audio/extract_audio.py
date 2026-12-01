"""Extract/normalize the audio track from any input video/audio file into a
plain mono 16kHz WAV, via ffmpeg. Downstream code reads this WAV instead of
decoding the original file itself -- keeps every consumer (diarization,
future steps) working from one predictable, simple format instead of each
needing its own container/codec support.
"""

import ffmpeg

TARGET_SAMPLE_RATE = 16000


def extract_wav(input_path: str, output_path: str, sample_rate: int = TARGET_SAMPLE_RATE) -> str:
    (
        ffmpeg.input(input_path)
        .output(output_path, ac=1, ar=sample_rate, format="wav")
        .overwrite_output()
        .run(quiet=True)
    )
    return output_path
