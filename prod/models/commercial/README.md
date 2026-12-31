# Commercial speech boundary profile

`local-libri-ami-v1` · seed 1701 · [profile and model checksums](profile.json)

Use `detect(audio, profile="commercial")`. Keep this notice, the [shared detector](../shared/), and the [Silero MIT notice](../../SILERO_LICENSE.txt) with the worker.

| File | What was fit |
|---|---|
| `edges.onnx` | A new EdgeNet estimates the adjustment to each proposed start or stop. |
| `pause.onnx` | A new temporal network scores speech, filled pauses, starts and stops. |
| `gaps.onnx` | A new boosted classifier scores gaps between consecutive proposals. |
| `profile.json` | Decoder settings selected on a separate validation split and SHA-256 hashes of all three graphs. |

All three fits started from scratch. The training split contains 1,314 utterances by 219 LibriSpeech readers and 12 AMI meetings. Validation uses 360 utterances by 36 other readers and three other meetings. No L2-ARCTIC or TIMIT data, research checkpoints, predictions or teacher outputs enter these fits or calibration.

## Attribution and modifications

The following sources are published under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Keep the credits, links and description of changes with distributions. The source providers do not endorse this model.

- [LibriSpeech ASR corpus, OpenSLR 12](https://www.openslr.org/12/), Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur, 2015. Speech derived from LibriVox audiobooks. We used selected `train-clean-100` and `dev-clean` recordings for training and validation. `dev-other` supplied the held-out evaluation.
- [LibriSpeech Alignments v1.0](https://doi.org/10.5281/zenodo.2619474), Loren Lugosch, 2019. We used the word tiers. See Lugosch, Ravanelli, Ignoto, Tomar and Bengio, *Speech Model Pre-training for End-to-End Spoken Language Understanding* (Interspeech 2019), and McAuliffe, Socolof, Mihuc, Wagner and Sonderegger, *Montreal Forced Aligner* (Interspeech 2017).
- [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/), AMI Consortium, Carletta et al. We used the mixed headset recordings and the word timestamps in the public manual annotation release 1.6.2. The [AMI license](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml) covers both recordings and annotations.

We selected recordings, concatenated reader utterances with short silences, combined word intervals, and made 24 kbps MP3 versions with and without synthetic noise. We derived acoustic features and trained the three models above. This directory contains no source audio or transcripts.

The profile name describes the data used for this project's training and calibration. The [Silero VAD](https://github.com/snakers4/silero-vad) front end is a separately provided, frozen MIT-licensed model. Its original training corpus was outside this audit. Review other components of your deployment separately, including any FFmpeg build you distribute.
