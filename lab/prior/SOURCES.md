# Source record and scope

Use these data for noncommercial research only in this evaluation. Retain the original source terms. The archive contains data-derived measurements and research weights. It does not grant commercial rights to source data or downstream use. The selected research recipe and the practical rules for making edit suggestions are separate decisions.

## T · TIMIT sample

[NLTK distribution manifest](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/index.xml) and [LDC catalog for the full corpus](https://catalog.ldc.upenn.edu/LDC93S1). Only the NLTK sample, 160 recordings from 16 speakers, enters training. NLTK identifies the sample as © 1993 Linguistic Data Consortium with Creative Commons Attribution, NonCommercial, ShareAlike terms. Credit J. S. Garofolo and coauthors, TIMIT Acoustic-Phonetic Continuous Speech Corpus. Exclude h#, pau and epi labels. The sample was previously studied and cannot be a fresh test here.

## R and S · L2-ARCTIC v5

[Texas A&M PSI Lab with Iowa State University](https://psi.engr.tamu.edu/l2-arctic-corpus/) · [Zhao et al., Interspeech 2018](https://doi.org/10.21437/Interspeech.2018-1110) · [public distribution used](https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

Guanlong Zhao, Sinem Sonsaat, Alif Silpachai, Ivana Lucic, Evgeny Chukharev-Hudilainen, John Levis and Ricardo Gutierrez-Osuna. The 2020 v5 release includes spontaneous suitcase retellings. The authors describe the read subset as corrected word and phone boundaries from an initial alignment. This lab uses the annotation folders only. It excludes the remaining uncorrected alignments. The spontaneous sample uses the same 12 test voices and is dependent on the main test. The initial access used public mirror archives, with SHA-256 checked against the mirror’s LFS metadata in archives.json. This verifies file integrity relative to the mirror. It does not establish an independent university signature.

## L · LibriSpeech

[Panayotov et al., OpenSLR 12](https://www.openslr.org/12/) · [Lugosch et al., Montreal Forced Aligner outputs on Zenodo](https://doi.org/10.5281/zenodo.2619474). LibriSpeech is distributed under CC BY 4.0. This lab selects six utterances per eligible train-clean-100 reader, ten per dev-clean reader and twenty per test-other reader. Test-clean is reserved because the previous benchmark used it. Split names are official. The sample and overlap exclusions are custom. Chapter, book, reader and project identifiers come from the global chapter list. The word boundaries are automatic, so agreement can reflect modeling of the aligner’s timing preferences.

## A · AMI meetings

[Edinburgh corpus and terms](https://groups.inf.ed.ac.uk/ami/) · [official downloads](https://groups.inf.ed.ac.uk/ami/download/) · [transcription process](https://groups.inf.ed.ac.uk/ami/corpus/transcription.shtml) · [BUT Speech processing research group files](https://github.com/BUTSpeechFIT/AMI-diarization-setup/tree/2509d8933721023fab4def2618aabd5c28eb82e9).

Credit Carletta et al., The AMI Meeting Corpus, and BUT Speech@FIT. The AMI recordings and annotations are offered under CC BY 4.0. Mixed-headset session-a audio and the word-only speech union are used. Transcription involves human review, while word times are automatically aligned. The official training partition supplies all the new sessions. The new split holds out complete meeting series and every listed participant. Do not compare these numbers to published results on the official test partition.

## K · VAD Toolkit recordings

[Jaeseok Kim and KAIST, author repository](https://github.com/jtkim-kaist/VAD#recorded-dataset) · [dataset catalog](https://audeering.github.io/datasets/datasets/vadtoolkit.html). Directly recorded smartphone recordings with manual speech activity labels. The author description identifies two Korean male speakers at each of four locations. Treat the environments as correlated, regardless of whether the speakers can be linked individually. The code repository’s license should not be treated as an independent grant of rights to redistribute raw recordings. No K recordings enter training or selection.

## Other references and exclusions

- [Silero VAD](https://github.com/snakers4/silero-vad) provides the fixed proposal model. The overlap checks cover the new refiner, the available pilot identifiers and corpus metadata. The full upstream pretraining roster is unknown.
- [Ohio State Buckeye Corpus](https://buckeyecorpus.osu.edu/) is a potential future conversational English evaluation. It was not used here. Access through the authors requires registration. The full licensed TIMIT release was also excluded.
- The checks test equality of known IDs, exact PCM and normalized scripts where available. They do not establish biometric identity across unrelated archives. Transcripts were checked for read material, with an additional consistent normalization pass based on aligned words for L. Spontaneous and meeting text is not asserted to be unique.

## Transformations

The study decoded or converted to mono 16 kHz PCM, joined short items per group with half-second gaps, made deterministic low-bitrate and noise variants, converted corrected phones, automatic word spans or binary labels to intervals, and trained local timing networks. No original recordings or full texts are included. The source manifests retain URLs, file identifiers and checksums. The results reflect the evaluated samples and settings, with no endorsement by the corpus creators.
