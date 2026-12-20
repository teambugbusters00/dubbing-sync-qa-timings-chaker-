"""Generate a synthetic dialogue-stem timing fixture; no recorded voices used."""
import math
import struct
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent

def generate(folder=HERE):
    expected = [(500, 1300), (2000, 2800), (3500, 4300), (5000, 5800), (6500, 7300)]
    activity = [(500, 1300), (2300, 2800), (3500, 4000), (6700, 7500), (8100, 8350)]
    def timestamp(ms):
        return f"00:00:{ms//1000:02d},{ms%1000:03d}"
    (folder/"expected.srt").write_text("\n\n".join(
        f"{i}\n{timestamp(a)} --> {timestamp(b)}\nSynthetic cue {i}"
        for i, (a,b) in enumerate(expected,1))+"\n", encoding="utf-8")
    rate = 8000
    with wave.open(str(folder/"dubbed.wav"), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        samples = [int(9000*math.sin(2*math.pi*220*i/rate))
                   if any(a*8 <= i < b*8 for a,b in activity) else 0 for i in range(rate*9)]
        out.writeframes(struct.pack(f"<{len(samples)}h", *samples))

if __name__ == "__main__":
    generate()
