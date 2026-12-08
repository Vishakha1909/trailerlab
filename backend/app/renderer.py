import json
import math
import re
import subprocess
import tempfile
import shutil
from pathlib import Path

from .audio_mix import (
    music_volume_filter,
    selected_dialogue_ranges_for_clip,
    source_audio_volume_filter,
)
from .media import MediaToolError, require_binary
from .schemas import (
    AspectRatio,
    AudioMixMode,
    CropAnchor,
    FramingMode,
    MultiTrackTimeline,
    TimelineClip,
    Transcript,
    VisualTransitionKind,
)
from .text_tracks import write_ass
from .validation import transition_aware_duration


DIMENSIONS = {
    AspectRatio.LANDSCAPE: (1280, 720),
    AspectRatio.PORTRAIT: (720, 1280),
    AspectRatio.SQUARE: (720, 720),
}
OUTPUT_AUDIO_SAMPLE_RATE = 48000


def framing_filter(
    width: int,
    height: int,
    mode: FramingMode,
    anchor: CropAnchor,
) -> str:
    if mode == FramingMode.FIT:
        return (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,setsar=1"
        )
    x = {
        CropAnchor.LEFT: "0",
        CropAnchor.RIGHT: "iw-ow",
    }.get(anchor, "(iw-ow)/2")
    y = {
        CropAnchor.TOP: "0",
        CropAnchor.BOTTOM: "ih-oh",
    }.get(anchor, "(ih-oh)/2")
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}:{x}:{y},setsar=1"
    )


def render_clip(
    source: Path,
    output: Path,
    start_seconds: float,
    duration_seconds: float,
    aspect_ratio: AspectRatio,
    has_audio: bool,
    ffmpeg_binary: str,
    audio_filter: str | None = None,
    extra_video_filters: list[str] | None = None,
    framing_mode: FramingMode = FramingMode.FIT,
    crop_anchor: CropAnchor = CropAnchor.CENTER,
) -> list[str]:
    binary = require_binary(ffmpeg_binary)
    width, height = DIMENSIONS[aspect_ratio]
    video_filter = framing_filter(width, height, framing_mode, crop_anchor)
    if extra_video_filters:
        video_filter += "," + ",".join(extra_video_filters)
    command = [
        binary,
        "-hide_banner",
        "-y",
        "-ss",
        f"{start_seconds:.3f}",
        "-i",
        str(source),
        "-t",
        f"{duration_seconds:.3f}",
        "-map",
        "0:v:0",
    ]
    if has_audio:
        command += [
            "-map", "0:a:0?",
            "-af", "asetpts=PTS-STARTPTS" + (f",{audio_filter}" if audio_filter else ""),
            "-c:a", "aac", "-b:a", "160k", "-ar", str(OUTPUT_AUDIO_SAMPLE_RATE),
        ]
    else:
        command += ["-an"]
    command += [
        "-vf",
        video_filter,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)
    if result.returncode != 0 or not output.is_file() or output.stat().st_size == 0:
        output.unlink(missing_ok=True)
        detail = result.stderr.strip()[-2000:] or "FFmpeg did not create an output file."
        raise MediaToolError(f"Render failed: {detail}")
    return command


def _run(command: list[str], output: Path, timeout: int = 600) -> None:
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    if result.returncode != 0 or not output.is_file() or output.stat().st_size == 0:
        output.unlink(missing_ok=True)
        detail = result.stderr.strip()[-2000:] or "FFmpeg did not create an output file."
        raise MediaToolError(f"Render failed: {detail}")


def _normalize_audio_two_pass(
    binary: str,
    source: Path,
    output: Path,
    target_loudness_lufs: float,
) -> list[list[str]]:
    analysis_filter = (
        f"loudnorm=I={target_loudness_lufs:.1f}:LRA=11:TP=-1.5:print_format=json"
    )
    analysis_command = [
        binary, "-hide_banner", "-nostats", "-i", str(source),
        "-map", "0:a:0", "-af", analysis_filter, "-f", "null", "-",
    ]
    analysis = subprocess.run(
        analysis_command, capture_output=True, text=True, timeout=300, check=False
    )
    if analysis.returncode != 0:
        raise MediaToolError(f"Loudness analysis failed: {analysis.stderr.strip()[-1600:]}")
    matches = re.findall(r'\{\s*"input_i".*?\}', analysis.stderr, flags=re.DOTALL)
    if not matches:
        raise MediaToolError("Loudness analysis did not return measurement JSON.")
    try:
        measured = json.loads(matches[-1])
        numeric = {
            key: float(measured[key])
            for key in ("input_i", "input_lra", "input_tp", "input_thresh", "target_offset")
        }
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise MediaToolError("Loudness analysis returned unusable measurements.") from exc
    if not all(math.isfinite(value) for value in numeric.values()):
        shutil.copy2(source, output)
        return [analysis_command]
    second_filter = (
        f"loudnorm=I={target_loudness_lufs:.1f}:LRA=11:TP=-1.5:"
        f"measured_I={numeric['input_i']}:measured_LRA={numeric['input_lra']}:"
        f"measured_TP={numeric['input_tp']}:measured_thresh={numeric['input_thresh']}:"
        f"offset={numeric['target_offset']}:linear=true:print_format=summary"
    )
    normalize_command = [
        binary, "-hide_banner", "-y", "-i", str(source),
        "-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy",
        "-af", second_filter, "-c:a", "aac", "-b:a", "192k",
        "-ar", str(OUTPUT_AUDIO_SAMPLE_RATE),
        "-movflags", "+faststart", str(output),
    ]
    _run(normalize_command, output)
    return [analysis_command, normalize_command]


def render_timeline(
    source: Path,
    output: Path,
    clips: list[TimelineClip],
    aspect_ratio: AspectRatio,
    source_has_audio: bool,
    preserve_source_audio: bool,
    ffmpeg_binary: str,
    soundtrack: Path | None = None,
    soundtrack_volume: float = 0.35,
    ducked_soundtrack_volume: float = 0.12,
    dialogue_ranges: list[tuple[float, float]] | None = None,
    transcript: Transcript | None = None,
    normalize_loudness: bool = True,
    target_loudness_lufs: float = -16,
    framing_mode: FramingMode = FramingMode.FIT,
    crop_anchor: CropAnchor = CropAnchor.CENTER,
) -> list[list[str]]:
    """Normalize clips, concatenate them, and optionally mix a looping soundtrack."""
    binary = require_binary(ffmpeg_binary)
    commands: list[list[str]] = []
    total_duration = sum(clip.duration_seconds for clip in clips)
    with tempfile.TemporaryDirectory(prefix="trailerlab-") as temporary:
        workdir = Path(temporary)
        segments: list[Path] = []
        for index, clip in enumerate(sorted(clips, key=lambda item: item.order)):
            segment = workdir / f"segment-{index:03d}.mp4"
            command = render_clip(
                source,
                segment,
                clip.source_start_seconds,
                clip.duration_seconds,
                aspect_ratio,
                source_has_audio and preserve_source_audio,
                binary,
                audio_filter=source_audio_volume_filter(
                    clip.source_audio_policy,
                    selected_dialogue_ranges_for_clip(clip, transcript),
                ),
                framing_mode=framing_mode,
                crop_anchor=crop_anchor,
            )
            commands.append(command)
            segments.append(segment)

        concat_file = workdir / "segments.txt"
        concat_file.write_text(
            "".join(f"file '{segment.as_posix()}'\n" for segment in segments),
            encoding="utf-8",
        )
        assembled = workdir / "assembled.mp4"
        concat_command = [
            binary,
            "-hide_banner",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(assembled),
        ]
        _run(concat_command, assembled)
        commands.append(concat_command)

        premaster = assembled
        has_premaster_audio = source_has_audio and preserve_source_audio
        if soundtrack is not None:
            premaster = workdir / "premaster.mp4"
            mix_command = [
                binary, "-hide_banner", "-y", "-i", str(assembled),
                "-stream_loop", "-1", "-i", str(soundtrack),
            ]
            effective_dialogue_ranges = dialogue_ranges or []
            music_filter = music_volume_filter(
                soundtrack_volume,
                ducked_soundtrack_volume,
                effective_dialogue_ranges if has_premaster_audio else [],
            )
            if has_premaster_audio:
                audio_filter = (
                    f"[1:a]{music_filter},atrim=duration={total_duration:.3f},asetpts=N/SR/TB[music];"
                    "[0:a][music]amix=inputs=2:duration=first:dropout_transition=1:normalize=0[aout]"
                )
            else:
                audio_filter = (
                    f"[1:a]{music_filter},atrim=duration={total_duration:.3f},"
                    "asetpts=N/SR/TB[aout]"
                )
            mix_command += [
                "-filter_complex", audio_filter,
                "-map", "0:v:0", "-map", "[aout]",
                "-t", f"{total_duration:.3f}", "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k", "-ar", str(OUTPUT_AUDIO_SAMPLE_RATE),
                "-movflags", "+faststart",
                str(premaster),
            ]
            _run(mix_command, premaster)
            commands.append(mix_command)
            has_premaster_audio = True

        if normalize_loudness and has_premaster_audio:
            commands.extend(
                _normalize_audio_two_pass(binary, premaster, output, target_loudness_lufs)
            )
        else:
            shutil.copy2(premaster, output)
    return commands


def _assemble_visual_track(
    binary: str,
    segments: list[Path],
    clips: list[TimelineClip],
    workdir: Path,
) -> tuple[Path, float, list[list[str]]]:
    commands: list[list[str]] = []
    current = segments[0]
    current_duration = clips[0].duration_seconds
    for index, segment in enumerate(segments[1:], start=1):
        transition = clips[index - 1].transition_to_next
        assembled = workdir / f"visual-{index:03d}.mp4"
        if transition.kind == VisualTransitionKind.CROSS_DISSOLVE:
            offset = current_duration - transition.duration_seconds
            filter_graph = (
                "[0:v]settb=AVTB,setpts=PTS-STARTPTS[v0];"
                "[1:v]settb=AVTB,setpts=PTS-STARTPTS[v1];"
                f"[v0][v1]xfade=transition=fade:duration={transition.duration_seconds:.3f}:"
                f"offset={offset:.3f},format=yuv420p[vout]"
            )
            current_duration += clips[index].duration_seconds - transition.duration_seconds
        else:
            filter_graph = (
                "[0:v]settb=AVTB,setpts=PTS-STARTPTS[v0];"
                "[1:v]settb=AVTB,setpts=PTS-STARTPTS[v1];"
                "[v0][v1]concat=n=2:v=1:a=0,format=yuv420p[vout]"
            )
            current_duration += clips[index].duration_seconds
        command = [
            binary, "-hide_banner", "-y", "-i", str(current), "-i", str(segment),
            "-filter_complex", filter_graph, "-map", "[vout]", "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(assembled),
        ]
        _run(command, assembled)
        commands.append(command)
        current = assembled
    return current, current_duration, commands


def _render_placed_source_audio(
    binary: str,
    source: Path,
    timeline: MultiTrackTimeline,
    duration: float,
    output: Path,
) -> list[list[str]]:
    commands: list[list[str]] = []
    item_outputs: list[Path] = []
    for index, item in enumerate([*timeline.dialogue_track, *timeline.source_accents]):
        fade_out_start = max(0, item.duration_seconds - item.fade_out_seconds)
        filters = (
            f"atrim=start={item.source_start_seconds:.3f}:end={item.source_end_seconds:.3f},"
            f"asetpts=PTS-STARTPTS,aresample={OUTPUT_AUDIO_SAMPLE_RATE},"
            f"aformat=sample_fmts=fltp:channel_layouts=mono,volume={item.gain:.3f}"
        )
        if item.fade_in_seconds > 0:
            filters += f",afade=t=in:st=0:d={item.fade_in_seconds:.3f}"
        if item.fade_out_seconds > 0:
            filters += f",afade=t=out:st={fade_out_start:.3f}:d={item.fade_out_seconds:.3f}"
        delay_ms = round(item.timeline_start_seconds * 1000)
        if delay_ms > 0:
            filters += f",adelay=delays={delay_ms}:all=1"
        item_output = output.parent / f"source-audio-{index:03d}.wav"
        item_command = [
            binary, "-hide_banner", "-y", "-i", str(source), "-af", filters,
            "-map", "0:a:0", "-vn", "-c:a", "pcm_s16le", "-ar",
            str(OUTPUT_AUDIO_SAMPLE_RATE), str(item_output),
        ]
        _run(item_command, item_output)
        commands.append(item_command)
        item_outputs.append(item_output)
    command = [
        binary, "-hide_banner", "-y", "-f", "lavfi", "-i",
        f"anullsrc=r={OUTPUT_AUDIO_SAMPLE_RATE}:cl=mono:d={duration:.3f}",
    ]
    for item_output in item_outputs:
        command += ["-i", str(item_output)]
    labels = "".join(f"[{index}:a]" for index in range(len(item_outputs) + 1))
    command += [
        "-filter_complex",
        labels
        + f"amix=inputs={len(item_outputs) + 1}:duration=first:dropout_transition=0:normalize=0,"
        + f"atrim=duration={duration:.3f}[aout]",
        "-map", "[aout]", "-vn", "-c:a", "pcm_s16le", "-ar",
        str(OUTPUT_AUDIO_SAMPLE_RATE), "-t", f"{duration:.3f}", str(output),
    ]
    _run(command, output)
    commands.append(command)
    return commands


def _render_soundtrack_track(
    binary: str,
    soundtrack: Path,
    timeline: MultiTrackTimeline,
    duration: float,
    dialogue_ranges: list[tuple[float, float]],
    audio_mix_mode: AudioMixMode,
    output: Path,
) -> list[str]:
    track = timeline.soundtrack_track
    if track is None:
        raise MediaToolError("A soundtrack path was provided without a soundtrack track.")
    end = track.timeline_end_seconds or duration
    track_duration = end - track.timeline_start_seconds
    fade_out_start = max(0, track_duration - track.fade_out_seconds)
    parts = [
        f"atrim=duration={track_duration:.3f}",
        "asetpts=PTS-STARTPTS",
        f"aresample={OUTPUT_AUDIO_SAMPLE_RATE}",
        "aformat=sample_fmts=fltp:channel_layouts=mono",
    ]
    if track.fade_in_seconds > 0:
        parts.append(f"afade=t=in:st=0:d={track.fade_in_seconds:.3f}")
    if track.fade_out_seconds > 0:
        parts.append(f"afade=t=out:st={fade_out_start:.3f}:d={track.fade_out_seconds:.3f}")
    if track.timeline_start_seconds > 0:
        parts.append(
            f"adelay=delays={round(track.timeline_start_seconds * 1000)}:all=1"
        )
    parts.extend([f"apad=whole_dur={duration:.3f}", f"atrim=duration={duration:.3f}"])
    ranges = dialogue_ranges if audio_mix_mode == AudioMixMode.DIALOGUE_DUCKING else []
    parts.append(music_volume_filter(track.volume, track.ducked_volume, ranges))
    command = [binary, "-hide_banner", "-y"]
    if track.loop:
        command += ["-stream_loop", "-1"]
    command += [
        "-i", str(soundtrack), "-af", ",".join(parts), "-vn",
        "-c:a", "aac", "-b:a", "192k", "-ar", str(OUTPUT_AUDIO_SAMPLE_RATE),
        "-t", f"{duration:.3f}", str(output),
    ]
    _run(command, output)
    return command


def _render_text_tracks(
    binary: str,
    source: Path,
    output: Path,
    timeline: MultiTrackTimeline,
    width: int,
    height: int,
    duration: float,
) -> list[str]:
    ass_path = output.parent / "text-tracks.ass"
    write_ass(timeline, ass_path, width, height)
    filters: list[str] = []
    for card in timeline.title_cards:
        color = card.background_color.replace("#", "0x")
        filters.append(
            f"drawbox=x=0:y=0:w=iw:h=ih:color={color}@1:t=fill:"
            f"enable='between(t,{card.start_seconds:.3f},{card.end_seconds:.3f})'"
        )
    escaped = ass_path.as_posix().replace(":", r"\:").replace("'", r"\'")
    filters.append(f"ass=filename='{escaped}'")
    command = [
        binary, "-hide_banner", "-y", "-i", str(source), "-vf", ",".join(filters),
        "-an", "-t", f"{duration:.3f}", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ]
    _run(command, output)
    return command


def render_multitrack_timeline(
    source: Path,
    output: Path,
    timeline: MultiTrackTimeline,
    aspect_ratio: AspectRatio,
    source_has_audio: bool,
    ffmpeg_binary: str,
    *,
    soundtrack: Path | None = None,
    audio_mix_mode: AudioMixMode = AudioMixMode.DIALOGUE_DUCKING,
    normalize_loudness: bool = True,
    target_loudness_lufs: float = -16,
    framing_mode: FramingMode = FramingMode.FIT,
    crop_anchor: CropAnchor = CropAnchor.CENTER,
    additional_visual_sources: dict[str, Path] | None = None,
) -> list[list[str]]:
    """Render decoupled video, dialogue, and soundtrack tracks into one MP4."""
    binary = require_binary(ffmpeg_binary)
    commands: list[list[str]] = []
    clips = sorted(timeline.video_track, key=lambda item: item.order)
    duration = transition_aware_duration(clips)
    with tempfile.TemporaryDirectory(prefix="trailerlab-multitrack-") as temporary:
        workdir = Path(temporary)
        segments: list[Path] = []
        for index, clip in enumerate(clips):
            extra_filters: list[str] = []
            if index > 0:
                previous = clips[index - 1].transition_to_next
                if previous.kind == VisualTransitionKind.FADE_FROM_BLACK:
                    extra_filters.append(f"fade=t=in:st=0:d={previous.duration_seconds:.3f}")
            if clip.transition_to_next.kind == VisualTransitionKind.FADE_TO_BLACK:
                start = max(0, clip.duration_seconds - clip.transition_to_next.duration_seconds)
                extra_filters.append(
                    f"fade=t=out:st={start:.3f}:d={clip.transition_to_next.duration_seconds:.3f}"
                )
            segment = workdir / f"video-{index:03d}.mp4"
            commands.append(
                render_clip(
                    (additional_visual_sources or {}).get(clip.source_asset_id, source),
                    segment,
                    clip.source_start_seconds,
                    clip.duration_seconds,
                    aspect_ratio,
                    False,
                    binary,
                    extra_video_filters=extra_filters,
                    framing_mode=framing_mode,
                    crop_anchor=crop_anchor,
                )
            )
            segments.append(segment)
        visual, _, visual_commands = _assemble_visual_track(binary, segments, clips, workdir)
        commands.extend(visual_commands)
        has_burned_text = bool(timeline.title_cards or timeline.text_overlays)
        has_burned_text = has_burned_text or bool(
            timeline.subtitle_track
            and timeline.subtitle_track.burn_in
            and timeline.subtitle_track.cues
        )
        if has_burned_text:
            titled_visual = workdir / "visual-with-text.mp4"
            width, height = DIMENSIONS[aspect_ratio]
            commands.append(
                _render_text_tracks(
                    binary, visual, titled_visual, timeline, width, height, duration
                )
            )
            visual = titled_visual

        audio_tracks: list[Path] = []
        if timeline.dialogue_track or timeline.source_accents:
            if not source_has_audio:
                raise MediaToolError("Placed source audio requires an audio stream in the source video.")
            placed_source_audio = workdir / "source-audio.wav"
            commands.extend(
                _render_placed_source_audio(binary, source, timeline, duration, placed_source_audio)
            )
            audio_tracks.append(placed_source_audio)
        if timeline.soundtrack_track is not None:
            if soundtrack is None:
                raise MediaToolError("Soundtrack track references audio that was not provided.")
            music = workdir / "soundtrack.m4a"
            dialogue_ranges = [
                (item.timeline_start_seconds, item.timeline_end_seconds)
                for item in timeline.dialogue_track
            ]
            commands.append(
                _render_soundtrack_track(
                    binary,
                    soundtrack,
                    timeline,
                    duration,
                    dialogue_ranges,
                    audio_mix_mode,
                    music,
                )
            )
            audio_tracks.append(music)

        premaster = workdir / "premaster.mp4"
        if audio_tracks:
            audio_master = audio_tracks[0]
            if len(audio_tracks) > 1:
                audio_master = workdir / "audio-master.m4a"
                mix_command = [
                    binary, "-hide_banner", "-y", "-i", str(audio_tracks[0]),
                    "-i", str(audio_tracks[1]),
                    "-filter_complex",
                    "[0:a]asetpts=N/SR/TB[dialogue];[1:a]asetpts=N/SR/TB[music];"
                    f"[dialogue][music]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,"
                    f"atrim=duration={duration:.3f},asetpts=N/SR/TB[aout]",
                    "-map", "[aout]", "-vn", "-t", f"{duration:.3f}",
                    "-c:a", "aac", "-b:a", "192k", "-ar", str(OUTPUT_AUDIO_SAMPLE_RATE),
                    str(audio_master),
                ]
                _run(mix_command, audio_master)
                commands.append(mix_command)
            mux_command = [
                binary, "-hide_banner", "-y", "-i", str(visual), "-i", str(audio_master),
                "-map", "0:v:0", "-map", "1:a:0",
            ]
            mux_command += [
                "-t", f"{duration:.3f}", "-c:v", "copy", "-c:a", "aac",
                "-b:a", "192k", "-ar", str(OUTPUT_AUDIO_SAMPLE_RATE),
                "-movflags", "+faststart", str(premaster),
            ]
            _run(mux_command, premaster)
            commands.append(mux_command)
            if normalize_loudness:
                commands.extend(
                    _normalize_audio_two_pass(binary, premaster, output, target_loudness_lufs)
                )
            else:
                shutil.copy2(premaster, output)
        else:
            shutil.copy2(visual, output)
    return commands

