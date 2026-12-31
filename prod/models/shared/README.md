# Shared voice activity detector

`vad.onnx` is the fixed 16 kHz sequence model from [Silero VAD 6.3](https://pypi.org/project/silero-vad/6.3/), © 2020–present Silero Team, distributed under the [MIT license](../../SILERO_LICENSE.txt). Ship that notice with the worker.

The conversion moves spectral analysis into Python and exposes recurrent state to the worker. The learned parameters are unchanged. Neither profile trains this detector. The worker verifies its SHA-256 before creating an inference session.
