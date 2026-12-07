# Contributing to Kotone

[日本語は下にあります](#日本語)

Thank you for your interest. Kotone is at 0.1-alpha: interfaces may change, and the default VAD and ASR are a provisional baseline and a mock.

## Issues

- **Bugs:** include the Kotone version (`kotone info`), your OS and Python version, the command you ran and the full output. `kotone selftest` output helps.
- **Ideas:** describe the use case first, then the change you have in mind.
- Do not attach recordings of real people's voices, personal data, keys or tokens. Use `kotone demo` to make a synthetic clip when you need audio.

## Pull requests

1. Open an issue first for anything larger than a small fix, so the approach can be agreed.
2. Keep the change focused. Text files use LF line endings.
3. Run the checks before you push:

   ```sh
   kotone selftest
   python -m unittest discover -s tests -t .
   ```

4. Do not add model weights, audio or dataset files to the repository.

Contributions are accepted under the [Apache License 2.0](LICENSE).

## 日本語

Kotone は 0.1-alpha です。インターフェースは変わることがあり、既定の VAD・ASR は暫定ベースラインとモックです。

- **不具合の報告：** Kotone のバージョン（`kotone info`）、OS と Python のバージョン、実行したコマンドと出力の全文を書いてください。`kotone selftest` の出力もあると助かります。
- **提案：** まず使いたい場面を書き、次に考えている変更を書いてください。
- 実在の人の声の録音、個人情報、鍵やトークンは添付しないでください。音声が必要なときは `kotone demo` で合成音声を作れます。
- **プルリクエスト：** 小さな修正より大きいものは、先に Issue で方針を相談してください。送る前に `kotone selftest` と `python -m unittest discover -s tests -t .` を実行してください。モデルの重み・音声・データセットのファイルは追加しないでください。

コントリビューションは [Apache License 2.0](LICENSE) のもとで受け付けます。
