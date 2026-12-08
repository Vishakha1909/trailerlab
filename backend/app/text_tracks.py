from pathlib import Path
from uuid import uuid4

from .schemas import (
    MultiTrackTimeline,
    SourceAudioPolicy,
    SubtitleCue,
    SubtitleMode,
    SubtitleTrack,
    TextPosition,
    Transcript,
)


def _cue_text(segment, mode: SubtitleMode) -> tuple[str, str | None]:
    translated = segment.translated_text
    if mode == SubtitleMode.ENGLISH:
        return translated or segment.text, None
    if mode == SubtitleMode.BILINGUAL:
        return segment.text, translated
    return segment.text, None


def build_subtitle_cues(
    timeline: MultiTrackTimeline,
    transcript: Transcript | None,
) -> list[SubtitleCue]:
    track = timeline.subtitle_track
    if track is None or track.mode == SubtitleMode.NONE:
        return []
    if track.cues:
        return sorted(track.cues, key=lambda cue: cue.start_seconds)
    if transcript is None:
        return []
    segments = {segment.id: segment for segment in transcript.segments}
    cues: list[SubtitleCue] = []
    if timeline.dialogue_track:
        for item in timeline.dialogue_track:
            segment = segments.get(item.transcript_segment_id)
            if segment is None:
                continue
            original, translated = _cue_text(segment, track.mode)
            cues.append(
                SubtitleCue(
                    id=uuid4().hex,
                    start_seconds=item.timeline_start_seconds,
                    end_seconds=item.timeline_end_seconds,
                    original_text=original,
                    translated_text=translated,
                    transcript_segment_id=segment.id,
                )
            )
        return sorted(cues, key=lambda cue: cue.start_seconds)

    output_cursor = 0.0
    for clip_index, clip in enumerate(sorted(timeline.video_track, key=lambda value: value.order)):
        available = [
            segment
            for segment in transcript.segments
            if segment.start_seconds >= clip.source_start_seconds - 0.05
            and segment.end_seconds <= clip.source_end_seconds + 0.05
        ]
        if clip.source_audio_policy == SourceAudioPolicy.MUTE_SOURCE_AUDIO:
            available = []
        elif clip.source_audio_policy == SourceAudioPolicy.PRESERVE_SELECTED_DIALOGUE:
            selected = set(clip.selected_dialogue_segment_ids)
            available = [segment for segment in available if segment.id in selected]
        for segment in available:
            original, translated = _cue_text(segment, track.mode)
            cue_start = output_cursor + segment.start_seconds - clip.source_start_seconds
            cues.append(
                SubtitleCue(
                    id=uuid4().hex,
                    start_seconds=max(0, cue_start),
                    end_seconds=max(0, cue_start + segment.end_seconds - segment.start_seconds),
                    original_text=original,
                    translated_text=translated,
                    transcript_segment_id=segment.id,
                )
            )
        output_cursor += clip.duration_seconds
        if clip_index < len(timeline.video_track) - 1 and clip.transition_to_next.kind == "cross_dissolve":
            output_cursor -= clip.transition_to_next.duration_seconds
    return sorted(cues, key=lambda cue: cue.start_seconds)


def _srt_timestamp(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def subtitle_text(cue: SubtitleCue) -> str:
    if cue.translated_text and cue.translated_text != cue.original_text:
        return f"{cue.original_text}\n{cue.translated_text}"
    return cue.original_text


def write_srt(cues: list[SubtitleCue], output: Path) -> None:
    blocks = []
    for index, cue in enumerate(cues, start=1):
        blocks.append(
            f"{index}\n{_srt_timestamp(cue.start_seconds)} --> {_srt_timestamp(cue.end_seconds)}\n"
            f"{subtitle_text(cue)}"
        )
    output.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")


def _ass_timestamp(seconds: float) -> str:
    centiseconds = max(0, round(seconds * 100))
    hours, remainder = divmod(centiseconds, 360_000)
    minutes, remainder = divmod(remainder, 6_000)
    secs, cents = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cents:02d}"


def _ass_color(value: str) -> str:
    red, green, blue = value[1:3], value[3:5], value[5:7]
    return f"&H00{blue}{green}{red}"


def _ass_escape(value: str) -> str:
    return value.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}").replace("\n", r"\N")


def _alignment(position: TextPosition) -> int:
    return {TextPosition.TOP: 8, TextPosition.CENTER: 5, TextPosition.BOTTOM: 2}[position]


def write_ass(timeline: MultiTrackTimeline, output: Path, width: int, height: int) -> None:
    subtitle = timeline.subtitle_track or SubtitleTrack()
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding",
        f"Style: Subtitle,{subtitle.font_family},{subtitle.font_size},{_ass_color(subtitle.text_color)},&H000000FF,{_ass_color(subtitle.outline_color)},&H80000000,0,0,0,0,100,100,0,0,1,3,0,{_alignment(subtitle.position)},55,55,45,1",
        "Style: Title,Segoe UI,64,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,2,0,5,50,50,35,1",
        "Style: Overlay,Segoe UI,38,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,1,2,50,50,45,1",
        "",
        "[Events]",
        "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text",
    ]
    for cue in subtitle.cues:
        lines.append(
            f"Dialogue: 0,{_ass_timestamp(cue.start_seconds)},{_ass_timestamp(cue.end_seconds)},Subtitle,,0,0,0,,{_ass_escape(subtitle_text(cue))}"
        )
    for card in timeline.title_cards:
        fade = f"{{\\fad({round(card.fade_in_seconds * 1000)},{round(card.fade_out_seconds * 1000)})\\an{_alignment(card.position)}\\fn{_ass_escape(card.font_family)}\\fs{card.font_size}\\c{_ass_color(card.text_color)}}}"
        lines.append(
            f"Dialogue: 2,{_ass_timestamp(card.start_seconds)},{_ass_timestamp(card.end_seconds)},Title,,0,0,0,,{fade}{_ass_escape(card.text)}"
        )
    for overlay in timeline.text_overlays:
        fade = f"{{\\fad({round(overlay.fade_in_seconds * 1000)},{round(overlay.fade_out_seconds * 1000)})\\an{_alignment(overlay.position)}\\fn{_ass_escape(overlay.font_family)}\\fs{overlay.font_size}\\c{_ass_color(overlay.text_color)}}}"
        lines.append(
            f"Dialogue: 1,{_ass_timestamp(overlay.start_seconds)},{_ass_timestamp(overlay.end_seconds)},Overlay,,0,0,0,,{fade}{_ass_escape(overlay.text)}"
        )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
