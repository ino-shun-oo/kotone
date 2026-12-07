"""WAV ファイルを 100ms チャンクで流し、ストリーミング VAD のイベントを表示する（マイクなしで試せる）。

    .venv\\Scripts\\python sdk\\python\\examples\\stream_file.py [input.wav]
"""

import sys

from kotone.audio import ensure_16k
from kotone.audio.synth import demo_signal
from kotone.vad import StreamingVAD


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1:
        x = ensure_16k(sys.argv[1])
    else:
        x, truth = demo_signal()
        print("正解区間:", truth)
    sv = StreamingVAD(end_silence=0.3)
    chunk = 1600
    for i in range(0, x.size, chunk):
        for event, t in sv.feed(x[i : i + chunk]):
            print(f"{event:5s} {t:6.2f}s  （受信位置 {(i + chunk) / 16000:.2f}s）")


if __name__ == "__main__":
    main()
