"""Kotone SDK クイックスタート：合成音声を作り、一括解析する。

    .venv\\Scripts\\python sdk\\python\\examples\\quickstart.py [input.wav]
"""

import json
import sys

from kotone import Kotone
from kotone.audio.synth import demo_signal


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1:
        src, sr = sys.argv[1], None
    else:
        src, truth = demo_signal()
        sr = 16000
        print("合成音声（正解区間）:", truth)
    k = Kotone()
    r = k.analyze(src, sr)
    print(json.dumps(r.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
