# Research speech boundary profile

`local-libri-arctic-ami-v1` · seed 1701 · [profile and model checksums](profile.json)

**For noncommercial research and evaluation only.** The original worker's three repair graphs are preserved byte for byte. The edge checkpoint used LibriSpeech and L2-ARCTIC. The pause and gap checkpoints also used AMI. The original selection procedure included research data. See the [study](../../../lab/README.md) and [source credits](../../../lab/prior/SOURCES.md), including [L2-ARCTIC](https://psi.engr.tamu.edu/l2-arctic-corpus/) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

Select `profile="research"` to reproduce the original worker. Existing Python calls without a profile select these weights. Exclude this directory and the historical lab from commercial packages. Use the [commercial profile](../commercial/) for that deployment.
