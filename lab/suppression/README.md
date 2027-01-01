# Background noise suppression

[Research and dataset review](review.md) · [Try the local preview](protocol.md#run-locally) · [Benchmark protocol](protocol.md) · [Result files](results/)

**Start with DeepFilterNet3 as an optional dialogue effect.** It produced the best average intelligibility score in this comparison, with almost the same signal fidelity as the more compute-intensive DPDFNet8 HR. It also gave the lowest mean boundary error on noisy speech. Keep an unprocessed path for clean recordings. The production detector and its released models are unchanged.

| Decision | First choice | Reason |
|---|---|---|
| Versatile cleanup | DeepFilterNet3 | +10.54 dB mean SI-SDR, highest mean STOI, 0.156 CPU seconds per audio second in a short local test. |
| Gentle playback | 75% DeepFilterNet3, 25% original | Smaller gain in fidelity, fewer large intelligibility drops. |
| Tightest noisy cuts at the 95th percentile | DPDFNet8 HR | 176.6 ms p95 on this panel. Slower in our runtime and more likely to reduce the intelligibility score. |
| Clean or unknown material | Original with preview available | Full DeepFilterNet3 raised clean p95 error from 56.45 to 140.34 ms. A reliable automatic bypass still needs validation. |

![Change in waveform fidelity and intelligibility, followed by detector F1, merge counts and boundary errors across all methods.](results/comparison.png)

## Signal fidelity and estimated intelligibility

The public VoiceBank + DEMAND test has 824 noisy recordings paired with clean references. These scores estimate signal fidelity and intelligibility. **We have no blind listener ratings.** The two speakers are too few to infer performance across voices.

| Processing | SI-SDR (dB) ↑ | Gain (dB) ↑ | STOI ↑ | STOI drop > 0.03 ↓ | Clean STOI ↑ | CPU s per audio s ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Original | 8.39 | — | 0.9211 | 0.0% | 1.0000 | — |
| 100 Hz high-pass | 14.19 | +5.79 | 0.9208 | 0.0% | 0.9990 | 0.001 |
| FFmpeg afftdn | 8.40 | +0.0013 | 0.9166 | 0.0% | 0.9934 | 0.027 |
| RNNoise | 12.26 | +3.86 | 0.8901 | 41.9% | 0.9473 | 0.049 |
| DeepFilterNet3 | 18.93 | +10.54 | 0.9450 | 1.6% | 0.9954 | 0.156 |
| DeepFilterNet3, 75% | 16.19 | +7.80 | 0.9391 | 0.0% | 0.9982 | 0.156 |
| DPDFNet2 HR | 18.89 | +10.50 | 0.9398 | 4.6% | 0.9853 | 0.516 |
| DPDFNet8 HR | 18.95 | +10.56 | 0.9309 | 10.1% | 0.9793 | 1.198 |

Gain is the mean change in [SI-SDR](https://arxiv.org/abs/1811.02508) from the same unprocessed input. It reflects both speech distortion and remaining noise. [STOI](https://ceestaal.nl/code/) is a unitless proxy for intelligibility. The drop column counts the share of noisy clips that lost more than 0.03 STOI relative to their own input. This threshold is a diagnostic choice. Clean STOI uses 40 already-clear controls. The last column is a [short CPU probe](results/probe.csv) on this host, with one warm-up and three measured passes. It includes the full render for the 75% mix.

- **DeepFilterNet3** improved SI-SDR on **823 of 824** noisy clips. Its mean STOI gain was +0.0237 on one speaker and +0.0241 on the other. Gains were largest at the noisiest setting, +0.0433 STOI at 2.5 dB nominal SNR versus +0.0086 at 17.5 dB.
- **The 75% mix** blends in 25% of the aligned original. Zero noisy clips lost more than 0.03 STOI, versus 13 for full DeepFilterNet3. The tradeoff was 2.74 dB less SI-SDR gain. This is a useful candidate for a gentler setting.
- **DPDFNet8 HR** led mean SI-SDR by only 0.02 dB over DeepFilterNet3. The extra cost and 83 large STOI drops make that a weak reason to choose it for playback. At the easiest tested SNR, mean STOI actually fell by 0.0058.
- **RNNoise** improved mean SI-SDR but lowered mean STOI. The high-pass improved SI-SDR while barely changing STOI. A single metric would hide both distinctions.

[Scores by environment, SNR and speaker](results/voicebank.csv) · [All per-clip scores](results/voicebank.jsonl.gz)

## Does cleanup improve the suggested cuts?

We ran the same [commercial detector](../../prod/models/commercial/) on 24 readers outside its previous training, validation and test cohort. We mixed each reader with washing-machine noise, street traffic and cafeteria chatter at a nominal +5 dB. The 59 reference intervals give 177 noisy segment trials. This is a small stress test with automatically aligned word times. The 66-track [profile benchmark](../commercial/) uses different recordings and conditions, so compare methods within each study.

| Detector input | Matched / 177 | Segment F1 ↑ | Mean ms ↓ | P95 ms ↓ | Splits | Merges | Shared mean / p95 ms ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 97 | 61.98% | 129.4 | 771.8 | 2 | 43 | 104.9 / 732.4 |
| Resampled only | 99 | 63.87% | 123.6 | 768.8 | 0 | 42 | 106.1 / 746.4 |
| 100 Hz high-pass | 136 | 80.00% | 107.2 | 735.7 | 0 | 19 | 50.4 / 165.4 |
| FFmpeg afftdn | 85 | 56.11% | 150.7 | 820.7 | 0 | 48 | 144.3 / 743.8 |
| RNNoise | 170 | 95.24% | 100.1 | 614.0 | 1 | 4 | 56.1 / 181.9 |
| DeepFilterNet3 | 170 | 93.15% | 53.0 | 204.4 | 4 | 4 | 32.3 / 124.4 |
| DeepFilterNet3, 75% | 155 | 90.38% | 85.3 | 523.7 | 0 | 14 | 49.5 / 177.4 |
| DPDFNet2 HR | 173 | 94.80% | 61.3 | 235.3 | 1 | 3 | 34.5 / 121.4 |
| DPDFNet8 HR | 174 | 95.08% | 56.3 | 176.6 | 2 | 2 | 37.4 / 145.0 |

Each method's timing uses both endpoints of its matched segments. **Shared** uses the same 80 segment trials that every method matched. Both comparisons favor enhancement on these noisy tracks. F1 also penalizes missed and extra predictions. The resampling control shows how much of the difference could come from the 16 → 48 → 16 kHz conversions alone.

- **DeepFilterNet3** cut merges from 43 to 4 while splits rose from 2 to 4. It gained 31.17 percentage points of segment F1. The 95% paired interval was +24.97 to +38.04 points. Mean error fell by 76.3 ms (interval for the reduction 22.0 to 137.7 ms). P95 fell by 567.3 ms (148.6 to 1,132.7 ms). These intervals resample readers, keeping backgrounds fixed.
- **DPDFNet8 HR** matched 174 of 177 segments. Its p95 advantage over DeepFilterNet3 disappeared on the common 80 trials. That makes the ranking sensitive to which segments were detected. The data do not establish a universal winner.
- **RNNoise** had the highest segment F1, yet a p95 error of 614 ms. Locating the right phrase and placing a clean cut are different goals.
- **Cafeteria chatter** was the hardest case for DeepFilterNet3, with 83.08% foreground F1 and 423.5 ms p95. DPDFNet2 HR reached 89.92% F1 and DPDFNet8 HR had 252.3 ms p95. A general denoiser can keep other people's speech. None of these models was given a target voice.
- **Clean controls** revealed a regression. On the same 52 clean spans matched by every method, p95 rose from 56.45 ms to 103.54 ms with DeepFilterNet3. On the separate 15-second traffic excerpt without an inserted speaker, it led to 0.31 seconds of detected speech versus zero on the original. Background-only results cover just one short excerpt per environment.

[All conditions and counts](results/boundaries.csv) · [Reader bootstrap intervals](results/paired.csv) · [Background-only trials](results/noise_only.csv) · [Reference and predicted intervals](results/predictions.jsonl)

## Proposed editor behavior

Let the editor audition the original, gentle and full cleanup on the same timeline. Store the original audio and edit decisions independently. When the user selects an effect, render from the original dialogue before mixing it back into the project. Preserve duration and compensate for fixed delay. Keep detection on the original by default. Test a separate full-strength analysis path on confirmed noisy recordings before enabling it automatically. Moving the playback slider should never shift a cut.

This study evaluates released checkpoints without retraining. The [review](review.md) covers model rights, public datasets and a fresh listening test using consented footage. No external audio, binaries or enhancement weights are included. The next decision depends on blind listener preference and hand-labeled cuts across new speakers and recording environments.
