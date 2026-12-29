#!/usr/bin/env python3
"""Play each input and its speech edit, with linked waveform cursors and chapters."""

import argparse
import csv
import json
import shutil
import subprocess as sp
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from timeline import RATE, Recording, chapter, join, map_spans
from waveforms import H, Plot, W, summary

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "docs/examples"
FFMPEG = ["ffmpeg", "-v", "error", "-nostdin"]
STEREO = ["-f", "f32le", "-ar", str(RATE), "-ac", "2"]
BYTES_PER_FRAME = 2 * np.dtype("<f4").itemsize


def decode(file):
    cmd = [
        *FFMPEG,
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(file.resolve()),
        "-map",
        "0:a:0",
        "-vn",
        *STEREO,
        "pipe:1",
    ]
    raw = sp.check_output(cmd)
    if not raw:
        raise ValueError(f"No decoded audio in {file.name}")
    return np.frombuffer(raw, "<f4").reshape(-1, 2)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def inputs(args):
    if args.example:
        # Reuse ONLY the undecorated input audio in each input pass. The sheet
        # stores PCM offsets, not chapter boundaries (which have lead-in holds).
        pcm = decode(DEMO / "Speech_Boundary_Comparison.mp4")
        for row in read_json(DEMO / "recordings.json"):
            name = row["name"]
            a = row["first_sample"]
            x = pcm[a : a + row["frames"]]
            if len(x) != row["frames"]:
                raise ValueError("Example audio is truncated")
            yield name, row["title"], x, read_json(DEMO / (Path(name).stem + ".json"))
        return

    for path in args.audio:
        if args.segments_dir:
            prediction = read_json(args.segments_dir / (path.stem + ".json"))
        else:
            if not (ROOT / "lab/path.so").is_file():
                raise ValueError(
                    "Build the detector with 'make build' or use --segments-dir"
                )
            cmd = [
                sys.executable,
                str(ROOT / "lab/offline.py"),
                str(ROOT / "lab/detect_pause.py"),
                str(path.resolve()),
                "--method",
                args.method or "local",
                "--seed",
                str(args.seed or 1701),
            ]
            if args.reduce_rumble:
                cmd.append("--reduce-rumble")
            prediction = json.loads(sp.check_output(cmd))
        yield path.name, path.stem.replace("_", " "), decode(path), prediction


def export_edit(directory, item, prediction, y):
    stem = Path(item.name).stem
    (directory / f"{stem}.json").write_text(
        json.dumps(prediction, indent=2) + "\n", encoding="utf8"
    )
    cmd = [
        *FFMPEG,
        *STEREO,
        "-i",
        "pipe:0",
        "-c:a",
        "pcm_s24le",
        str(directory / f"{stem}_edited.wav"),
    ]
    sp.run(cmd, input=y.astype("<f4", copy=False).tobytes(), check=True)
    table = directory / "segments.csv"
    with table.open("a", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        if stream.tell() == 0:
            writer.writerow(
                [
                    "file",
                    "segment",
                    "input_start_44100",
                    "input_stop_44100",
                    "output_start_44100",
                    "output_stop_44100",
                    "input_start_s",
                    "input_stop_s",
                    "output_start_s",
                    "output_stop_s",
                ]
            )
        for i, span in enumerate(item.spans, 1):
            writer.writerow([item.name, i, *span, *(f"{s / RATE:.9f}" for s in span)])


def prepare(args, directory):
    """All pass boundaries land on both a video frame and a PCM sample."""
    items, chapters = [], []
    cursor = 0
    with (directory / "audio.f32").open("wb") as track:
        for i, (name, title, source, doc) in enumerate(inputs(args)):
            spans = map_spans(doc, len(source))
            item = Recording(
                name,
                title,
                str(doc.get("method", "saved segments")),
                len(source),
                spans,
            )
            items.append(item)
            edit = join(source, spans)
            print(
                f"{name}   {len(spans)} segments   {len(source) / RATE:.3f} s -> {len(edit) / RATE:.3f} s",
                flush=True,
            )
            if args.edits_dir:
                export_edit(directory / "edits", item, doc, edit)
            for output, pcm in enumerate((source, edit)):
                ch = chapter(i, bool(output), cursor, len(pcm), args.fps)
                chapters.append(ch)
                track.write(bytes(ch.pre * ch.step * BYTES_PER_FRAME))
                track.write(pcm.astype("<f4", copy=False).tobytes())
                tail = (ch.run + ch.post) * ch.step - len(pcm)
                track.write(bytes(tail * BYTES_PER_FRAME))
                cursor = ch.end
        pages = (len(items) + 2) // 3
        track.write(bytes(pages * 5 * RATE * BYTES_PER_FRAME))
    return items, chapters


def metadata(items, chapters, directory):
    fps = chapters[0].fps
    lines = [";FFMETADATA1", "title=Speech Boundary"]

    def entry(a, b, title):
        lines.extend(
            [
                "[CHAPTER]",
                f"TIMEBASE=1/{fps}",
                f"START={a}",
                f"END={b}",
                f"title={title}",
            ]
        )

    for ch in chapters:
        name = "Output" if ch.output else "Input"
        # Avoid interpolating arbitrary filenames into FFmetadata.
        entry(ch.start, ch.end, f"{ch.index + 1} / {name}")
    end = chapters[-1].end
    for i in range(0, len(items), 3):
        entry(end, end + 5 * fps, "Duration comparison")
        end += 5 * fps
    path = directory / "chapters.ffmeta"
    path.write_text("\n".join(lines) + "\n", encoding="utf8")
    return path


def plot(items, chapters, pcm, ch):
    item = items[ch.index]

    def samples(output, length):
        part = chapters[2 * ch.index + output]
        offset = (part.start + part.pre) * part.step
        return pcm[offset : offset + length]

    return Plot(item, samples(0, item.source), samples(1, item.edited), ch, len(items))


def poster(items, chapters, pcm, destination):
    """Choose a frame inside the longest retained span of the first voiced clip."""
    i = next((i for i, r in enumerate(items) if r.spans), 0)
    ch = chapters[2 * i + bool(items[i].spans)]
    frame = ch.pre
    if ch.output:
        span = max(items[i].spans, key=lambda s: s.stop - s.start)
        frame += (span.out_start + span.out_stop) // (2 * ch.step)
    plot(items, chapters, pcm, ch).frame(frame).save(destination)


def frames(items, chapters, pcm):
    for ch in chapters:
        view = plot(items, chapters, pcm, ch)
        print(
            "Rendering",
            items[ch.index].name,
            "output" if ch.output else "input",
            flush=True,
        )
        for t in range(ch.end - ch.start):
            if t == 0 or ch.pre <= t <= ch.pre + ch.run:
                data = view.frame(t).tobytes()
            yield data
    for start in range(0, len(items), 3):
        data = summary(items, start).tobytes()
        for _ in range(5 * chapters[0].fps):
            yield data


def video(items, chapters, pcm, directory, destination):
    fps = chapters[0].fps
    spec = metadata(items, chapters, directory)
    cmd = [
        *FFMPEG,
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{W}x{H}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        *STEREO,
        "-i",
        str(directory / "audio.f32"),
        "-f",
        "ffmetadata",
        "-i",
        str(spec),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map_chapters",
        "2",
        "-map_metadata",
        "2",
        "-filter_threads",
        "2",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-g",
        str(6 * fps),
        "-force_key_frames",
        "chapters",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    with sp.Popen(cmd, stdin=sp.PIPE) as proc:
        for data in frames(items, chapters, pcm):
            proc.stdin.write(data)
    if proc.returncode:
        raise sp.CalledProcessError(proc.returncode, cmd)


def run(args):
    path = args.output.absolute()
    suffix = path.suffix.lower()
    if suffix not in (".mp4", ".png"):
        raise ValueError("Output must end in .mp4 (video) or .png (still)")
    dest = [path]
    if args.edits_dir:
        dest.append(args.edits_dir.absolute())
    if len(dest) > 1 and (
        dest[1] == path or dest[1] in path.parents or path in dest[1].parents
    ):
        raise ValueError("Keep the output and --edits-dir separate")
    for target in dest:
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Choose a new output path. {target} already exists")
        target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        directory = Path(tmp)
        if args.edits_dir:
            (directory / "edits").mkdir()
        items, chapters = prepare(args, directory)
        pcm = np.memmap(directory / "audio.f32", dtype="<f4", mode="r").reshape(-1, 2)
        out = directory / ("result" + suffix)
        if suffix == ".png":
            poster(items, chapters, pcm, out)
        else:
            video(items, chapters, pcm, directory, out)
        del pcm
        if args.edits_dir:
            shutil.copytree(directory / "edits", args.edits_dir)
        # Exclusive creation also protects the source from an accidental overwrite.
        with out.open("rb") as src, path.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    print(f"Saved {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "audio",
        type=Path,
        nargs="*",
        help="local audio or video files in playback order",
    )
    p.add_argument(
        "-o", "--output", type=Path, required=True, help="new MP4 or PNG path"
    )
    p.add_argument(
        "--example",
        action="store_true",
        help="replay the bundled input audio with its saved predictions",
    )
    p.add_argument(
        "--segments-dir", type=Path, help="reuse <input stem>.json from this folder"
    )
    p.add_argument(
        "--edits-dir",
        type=Path,
        help="write WAV edits, JSON and a sample map to a new directory",
    )
    p.add_argument(
        "--reduce-rumble",
        action="store_true",
        help="filter low rumble for detection only, preserving playback audio",
    )
    p.add_argument("--method", help="detector method (default local)")
    p.add_argument(
        "--seed",
        choices=(1701, 2903, 4709),
        type=int,
        help="detector seed (default 1701)",
    )
    p.add_argument("--fps", choices=(15, 30, 60), type=int, default=60)
    args = p.parse_args()
    if bool(args.audio) == args.example:
        p.error("Pass one or more media files or use --example")
    if args.example and args.segments_dir:
        p.error("--example already has predictions")
    if args.reduce_rumble and (args.example or args.segments_dir):
        p.error("--reduce-rumble only applies to new detections")
    if (args.example or args.segments_dir) and (args.method or args.seed):
        p.error("--method and --seed only apply to new detections")
    if (args.segments_dir or args.edits_dir) and len(
        {x.stem.casefold() for x in args.audio}
    ) != len(args.audio):
        p.error("Use distinct input stems for loading or saving edits")
    if not shutil.which("ffmpeg"):
        p.error("FFmpeg is required")
    try:
        run(args)
    except (ValueError, TypeError, OSError, sp.CalledProcessError) as exc:
        p.exit(1, f"visualize: {exc}\n")


if __name__ == "__main__":
    main()
