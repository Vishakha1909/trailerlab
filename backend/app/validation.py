from collections import Counter
from itertools import combinations

from .schemas import (
    DialogueEditKind,
    DialoguePreference,
    MultiTrackTimeline,
    MusicAnalysis,
    SoundtrackTrack,
    QualityWarning,
    SourceAudioPolicy,
    SubtitleMode,
    TimelineClip,
    Transcript,
    ValidationCheck,
    ValidationReport,
    VideoAnalysis,
    VisualTransitionKind,
)


def transition_aware_duration(clips: list[TimelineClip]) -> float:
    total = sum(clip.duration_seconds for clip in clips)
    overlap = sum(
        clip.transition_to_next.duration_seconds
        for clip in clips[:-1]
        if clip.transition_to_next.kind == VisualTransitionKind.CROSS_DISSOLVE
    )
    return round(total - overlap, 6)


def visual_timeline_ranges(clips: list[TimelineClip]) -> dict[int, tuple[float, float]]:
    ranges: dict[int, tuple[float, float]] = {}
    cursor = 0.0
    ordered = sorted(clips, key=lambda clip: clip.order)
    for index, clip in enumerate(ordered):
        start = cursor
        end = start + clip.duration_seconds
        ranges[clip.order] = (round(start, 6), round(end, 6))
        cursor = end
        if (
            index < len(ordered) - 1
            and clip.transition_to_next.kind == VisualTransitionKind.CROSS_DISSOLVE
        ):
            cursor -= clip.transition_to_next.duration_seconds
    return ranges


def timeline_quality_warnings(clips: list[TimelineClip]) -> list[QualityWarning]:
    if len(clips) < 3:
        return []
    identities = [
        clip.shot_id or f"{clip.source_start_seconds:.3f}-{clip.source_end_seconds:.3f}"
        for clip in clips
    ]
    counts = Counter(identities)
    most_common_id, most_common_count = counts.most_common(1)[0]
    unique_count = len(counts)
    warnings: list[QualityWarning] = []
    if most_common_count >= 3 or most_common_count / len(clips) > 0.5:
        warnings.append(
            QualityWarning(
                name="excessive_shot_repetition",
                message="The same source shot is used for most of the timeline.",
                actual=f"{most_common_count}/{len(clips)} clips use {most_common_id}",
                suggestion="Use additional evidence-supported shots when constraints permit.",
            )
        )
    if unique_count / len(clips) < 0.5:
        warnings.append(
            QualityWarning(
                name="low_source_footage_diversity",
                message="The timeline uses very little distinct source footage.",
                actual=f"{unique_count} unique sources across {len(clips)} clips",
                suggestion="Increase source-shot diversity without violating hard constraints.",
            )
        )
    return warnings


def unique_shot_check(clips: list[TimelineClip]) -> ValidationCheck:
    identities = [
        (clip.source_asset_id, clip.shot_id or f"{clip.source_start_seconds:.6f}-{clip.source_end_seconds:.6f}")
        for clip in clips
    ]
    repeated = [shot for (_, shot), count in Counter(identities).items() if count > 1]
    return ValidationCheck(
        name="use_each_shot_once", passed=not repeated,
        expected="one clip per source shot", actual=f"Repeated shots: {', '.join(repeated)}" if repeated else "No repeated shots",
    )


def near_duplicate_shots(analysis: VideoAnalysis) -> dict[str, list[str]]:
    measured = [shot for shot in analysis.shots if shot.appearance_hash]
    hashes = {shot.id: int(shot.appearance_hash, 16) for shot in measured}
    similar: dict[str, list[str]] = {}
    for first, second in combinations(measured, 2):
        distance = (hashes[first.id] ^ hashes[second.id]).bit_count()
        if distance <= 4 and abs(first.brightness - second.brightness) <= 0.12:
            similar.setdefault(first.id, []).append(second.id)
            similar.setdefault(second.id, []).append(first.id)
    return similar


def visual_similarity_warning(clips: list[TimelineClip], analysis: VideoAnalysis) -> list[QualityWarning]:
    similar = near_duplicate_shots(analysis)
    selected = list(dict.fromkeys(clip.shot_id for clip in clips if clip.shot_id))
    pairs = [(first, second) for first, second in combinations(selected, 2) if second in similar.get(first, [])]
    if not pairs:
        return []
    return [QualityWarning(
        name="visually_similar_shots", message="Some selected shots look similar in their sampled frames.",
        actual=f"{len(pairs)} similar pair(s): " + ", ".join(f"{a} / {b}" for a, b in pairs[:4]),
        suggestion="Review the duplicate-looking angles and keep one when they serve the same purpose.",
    )]


def music_cue_checks(
    clips: list[TimelineClip], music: MusicAnalysis | None, soundtrack: SoundtrackTrack | None,
    *, allowed_cue_ids: set[str] | None = None,
) -> list[ValidationCheck]:
    if not any(clip.music_cue_id for clip in clips):
        return []
    cues = {cue.id: cue for cue in music.music_cues} if music else {}
    ranges = visual_timeline_ranges(clips)
    checks = []
    for clip in clips:
        if clip.music_cue_id is None:
            continue
        cue = cues.get(clip.music_cue_id)
        cut = ranges[clip.order][0]
        mapped = soundtrack.timeline_start_seconds + cue.time_seconds if cue and soundtrack else None
        end = soundtrack.timeline_end_seconds if soundtrack else None
        tolerance = 0.25 if cue and cue.kind == "impact" else 0.45
        eligible = allowed_cue_ids is None or clip.music_cue_id in allowed_cue_ids
        matches = mapped is not None and (end is None or mapped < end) and abs(cut - mapped) <= tolerance
        checks.append(ValidationCheck(
            name=f"clip_{clip.order + 1}_music_cue", passed=eligible and matches,
            expected=f"a selected cue within {tolerance:.2f}s of this cut on the first soundtrack pass",
            actual=f"cut {cut:.3f}s, cue {mapped:.3f}s" if mapped is not None else f"unavailable cue {clip.music_cue_id}",
        ))
    return checks


def source_accent_checks(
    timeline: MultiTrackTimeline,
    analysis: VideoAnalysis | None,
    transcript: Transcript | None,
    allowed: bool,
) -> list[ValidationCheck]:
    if not timeline.source_accents:
        return []
    shots = {shot.id: shot for shot in analysis.shots} if analysis else {}
    spoken = transcript.segments if transcript else []
    duration = transition_aware_duration(timeline.video_track)
    checks = []
    previous_end = 0.0
    for item in sorted(timeline.source_accents, key=lambda item: item.timeline_start_seconds):
        shot = shots.get(item.shot_id)
        source_ok = shot is not None and shot.start_seconds <= item.source_start_seconds < item.source_end_seconds <= shot.end_seconds
        speech_free = transcript is not None and all(
            item.source_end_seconds <= segment.start_seconds or item.source_start_seconds >= segment.end_seconds
            for segment in spoken
        )
        output_ok = previous_end <= item.timeline_start_seconds and item.timeline_end_seconds <= duration + 1e-6
        checks.append(ValidationCheck(
            name=f"source_accent_{item.id}", passed=allowed and source_ok and speech_free and output_ok,
            expected="opted-in, non-overlapping accent inside its source shot and trailer, without detected speech",
            actual=(f"allowed={allowed}, source range valid={source_ok}, "
                    f"speech-free evidence={speech_free}, trailer placement valid={output_ok}"),
        ))
        previous_end = item.timeline_end_seconds
    return checks


def dialogue_policy_checks(
    clips: list[TimelineClip],
    transcript: Transcript | None,
    preference: DialoguePreference,
) -> list[ValidationCheck]:
    segments = transcript.segments if transcript and transcript.has_speech else []
    by_id = {segment.id: segment for segment in segments}
    checks: list[ValidationCheck] = []
    preserved_ids: set[str] = set()
    for index, clip in enumerate(clips):
        overlapping = [
            segment
            for segment in segments
            if max(clip.source_start_seconds, segment.start_seconds)
            < min(clip.source_end_seconds, segment.end_seconds)
        ]
        valid = True
        detail = "source audio explicitly muted"
        if clip.source_audio_policy == SourceAudioPolicy.PRESERVE_DIALOGUE:
            incomplete = [
                segment.id
                for segment in overlapping
                if clip.source_start_seconds > segment.start_seconds + 0.05
                or clip.source_end_seconds < segment.end_seconds - 0.05
            ]
            valid = not incomplete
            preserved_ids.update(segment.id for segment in overlapping if segment.id not in incomplete)
            detail = "complete overlapping dialogue preserved" if valid else f"partial segments: {incomplete}"
        elif clip.source_audio_policy == SourceAudioPolicy.PRESERVE_SELECTED_DIALOGUE:
            selected = [by_id.get(segment_id) for segment_id in clip.selected_dialogue_segment_ids]
            missing = [
                segment_id
                for segment_id, segment in zip(clip.selected_dialogue_segment_ids, selected)
                if segment is None
            ]
            incomplete = [
                segment.id
                for segment in selected
                if segment is not None
                and (
                    clip.source_start_seconds > segment.start_seconds + 0.05
                    or clip.source_end_seconds < segment.end_seconds - 0.05
                )
            ]
            valid = bool(selected) and not missing and not incomplete
            preserved_ids.update(segment.id for segment in selected if segment is not None and segment.id not in incomplete)
            detail = (
                f"selected complete segments: {sorted(preserved_ids)}"
                if valid
                else f"missing={missing}, partial={incomplete}, selected={clip.selected_dialogue_segment_ids}"
            )
        checks.append(
            ValidationCheck(
                name=f"clip_{index + 1}_dialogue_policy",
                passed=valid,
                expected="muted source audio or only complete retained dialogue segments",
                actual=detail,
            )
        )
    if preference == DialoguePreference.MUSIC_ONLY:
        music_only = all(clip.source_audio_policy == SourceAudioPolicy.MUTE_SOURCE_AUDIO for clip in clips)
        checks.append(
            ValidationCheck(
                name="creative_brief_music_only",
                passed=music_only,
                expected="every clip explicitly mutes source audio",
                actual="all muted" if music_only else "one or more clips retain source audio",
            )
        )
    elif preference == DialoguePreference.PRESERVE_IMPORTANT_DIALOGUE and segments:
        checks.append(
            ValidationCheck(
                name="creative_brief_preserve_dialogue",
                passed=bool(preserved_ids),
                expected="at least one complete dialogue segment is explicitly retained",
                actual=f"preserved segments: {sorted(preserved_ids)}" if preserved_ids else "none retained",
            )
        )
    return checks


def validate_timeline(
    clips: list[TimelineClip],
    source_duration: float,
    target_duration: float | None = None,
    *,
    additional_source_durations: dict[str, float] | None = None,
) -> tuple[ValidationReport, int]:
    checks: list[ValidationCheck] = []
    violations = 0
    orders = [clip.order for clip in clips]
    order_ok = len(set(orders)) == len(orders) and orders == sorted(orders)
    checks.append(ValidationCheck(name="clip_order", passed=order_ok, expected="unique ascending order", actual=str(orders)))
    violations += int(not order_ok)
    for index, clip in enumerate(clips):
        duration_limit = (additional_source_durations or {}).get(clip.source_asset_id, source_duration)
        range_ok = 0 <= clip.source_start_seconds < clip.source_end_seconds <= duration_limit + 0.01
        checks.append(
            ValidationCheck(
                name=f"clip_{index + 1}_source_range",
                passed=range_ok,
                expected=f"0 <= start < end <= {duration_limit:.3f}s",
                actual=f"{clip.source_start_seconds:.3f}-{clip.source_end_seconds:.3f}s",
            )
        )
        violations += int(not range_ok)
        duration_ok = 0.5 <= clip.duration_seconds <= 15
        checks.append(
            ValidationCheck(
                name=f"clip_{index + 1}_duration",
                passed=duration_ok,
                expected="0.500-15.000s",
                actual=f"{clip.duration_seconds:.3f}s",
            )
        )
        violations += int(not duration_ok)
        transition = clip.transition_to_next
        has_next = index < len(clips) - 1
        transition_ok = (
            transition.kind == VisualTransitionKind.HARD_CUT
            if not has_next
            else transition.duration_seconds < clip.duration_seconds
            and transition.duration_seconds < clips[index + 1].duration_seconds
        )
        checks.append(
            ValidationCheck(
                name=f"clip_{index + 1}_visual_transition",
                passed=transition_ok,
                expected="hard cut on final clip; otherwise transition shorter than adjacent clips",
                actual=f"{transition.kind.value} {transition.duration_seconds:.3f}s",
            )
        )
        violations += int(not transition_ok)
    total = transition_aware_duration(clips)
    if target_duration is not None:
        total_ok = abs(total - target_duration) <= 0.25
        checks.append(
            ValidationCheck(
                name="timeline_duration",
                passed=total_ok,
                expected=f"{target_duration:.3f}s +/- 0.250s",
                actual=f"{total:.3f}s",
            )
        )
        violations += int(not total_ok)
    return ValidationReport(
        passed=all(check.passed for check in checks),
        checks=checks,
        warnings=timeline_quality_warnings(clips),
    ), violations


def validate_multitrack_timeline(
    timeline: MultiTrackTimeline,
    source_duration: float,
    transcript: Transcript | None,
    *,
    target_duration: float | None = None,
    dialogue_preference: DialoguePreference | None = None,
    additional_source_durations: dict[str, float] | None = None,
) -> tuple[ValidationReport, int]:
    """Validate independent video, dialogue, and soundtrack mappings."""
    base, violations = validate_timeline(
        timeline.video_track,
        source_duration,
        target_duration=target_duration,
        additional_source_durations=additional_source_durations,
    )
    checks = list(base.checks)
    warnings = list(base.warnings)
    output_duration = transition_aware_duration(timeline.video_track)
    visual_ranges = visual_timeline_ranges(timeline.video_track)
    segments = {
        segment.id: segment
        for segment in (transcript.segments if transcript and transcript.has_speech else [])
    }

    segment_ids = [item.transcript_segment_id for item in timeline.dialogue_track]
    unique_segments = len(segment_ids) == len(set(segment_ids))
    checks.append(
        ValidationCheck(
            name="dialogue_segment_uniqueness",
            passed=unique_segments,
            expected="each transcript segment appears at most once",
            actual=str(segment_ids),
        )
    )
    violations += int(not unique_segments)

    ordered_dialogue = sorted(timeline.dialogue_track, key=lambda item: item.timeline_start_seconds)
    for index, item in enumerate(ordered_dialogue):
        segment = segments.get(item.transcript_segment_id)
        source_ok = bool(
            segment
            and item.source_asset_id == (transcript.asset_id if transcript else item.source_asset_id)
            and abs(item.source_start_seconds - segment.start_seconds) <= 0.05
            and abs(item.source_end_seconds - segment.end_seconds) <= 0.05
            and item.source_end_seconds <= source_duration + 0.01
        )
        checks.append(
            ValidationCheck(
                name=f"dialogue_{index + 1}_source_mapping",
                passed=source_ok,
                expected="one complete transcript segment with matching source timestamps",
                actual=(
                    f"{item.transcript_segment_id} "
                    f"{item.source_start_seconds:.3f}-{item.source_end_seconds:.3f}s"
                ),
            )
        )
        violations += int(not source_ok)

        placement_ok = item.timeline_end_seconds <= output_duration + 0.01
        checks.append(
            ValidationCheck(
                name=f"dialogue_{index + 1}_timeline_mapping",
                passed=placement_ok,
                expected=f"0 <= dialogue <= {output_duration:.3f}s",
                actual=f"{item.timeline_start_seconds:.3f}-{item.timeline_end_seconds:.3f}s",
            )
        )
        violations += int(not placement_ok)

        relation_ok = True
        relation_actual = "unlinked overlay"
        if item.linked_visual_clip_order is not None:
            linked = visual_ranges.get(item.linked_visual_clip_order)
            relation_ok = linked is not None
            if linked is not None:
                visual_start, visual_end = linked
                relation_actual = f"dialogue vs visual {visual_start:.3f}-{visual_end:.3f}s"
                if item.edit_kind == DialogueEditKind.J_CUT:
                    relation_ok = item.timeline_start_seconds < visual_start - 0.01
                elif item.edit_kind == DialogueEditKind.L_CUT:
                    relation_ok = item.timeline_end_seconds > visual_end + 0.01
                elif item.edit_kind == DialogueEditKind.SYNCHRONOUS:
                    relation_ok = (
                        item.timeline_start_seconds >= visual_start - 0.01
                        and item.timeline_end_seconds <= visual_end + 0.01
                    )
        checks.append(
            ValidationCheck(
                name=f"dialogue_{index + 1}_edit_relation",
                passed=relation_ok,
                expected=f"timing consistent with {item.edit_kind.value}",
                actual=relation_actual,
            )
        )
        violations += int(not relation_ok)

        if index > 0:
            previous = ordered_dialogue[index - 1]
            no_overlap = item.timeline_start_seconds >= previous.timeline_end_seconds - 0.01
            checks.append(
                ValidationCheck(
                    name=f"dialogue_{index + 1}_single_track_overlap",
                    passed=no_overlap,
                    expected="dialogue items on one track do not overlap",
                    actual=(
                        f"previous ends {previous.timeline_end_seconds:.3f}s; "
                        f"current starts {item.timeline_start_seconds:.3f}s"
                    ),
                )
            )
            violations += int(not no_overlap)

    if dialogue_preference == DialoguePreference.MUSIC_ONLY:
        preference_ok = not timeline.dialogue_track
        preference_name = "multitrack_music_only"
        preference_expected = "dialogue track is empty"
    elif dialogue_preference == DialoguePreference.PRESERVE_IMPORTANT_DIALOGUE and segments:
        preference_ok = bool(timeline.dialogue_track)
        preference_name = "multitrack_preserve_dialogue"
        preference_expected = "at least one complete dialogue segment is placed"
    else:
        preference_ok = True
        preference_name = "multitrack_dialogue_preference"
        preference_expected = "optional complete dialogue placement"
    checks.append(
        ValidationCheck(
            name=preference_name,
            passed=preference_ok,
            expected=preference_expected,
            actual=f"{len(timeline.dialogue_track)} dialogue items",
        )
    )
    violations += int(not preference_ok)

    if timeline.soundtrack_track is not None:
        track = timeline.soundtrack_track
        soundtrack_end = track.timeline_end_seconds or output_duration
        soundtrack_ok = (
            track.timeline_start_seconds < output_duration
            and soundtrack_end <= output_duration + 0.01
            and track.fade_in_seconds + track.fade_out_seconds
            <= soundtrack_end - track.timeline_start_seconds + 0.01
        )
        checks.append(
            ValidationCheck(
                name="soundtrack_timeline_mapping",
                passed=soundtrack_ok,
                expected=f"soundtrack and fades fit within {output_duration:.3f}s",
                actual=f"{track.timeline_start_seconds:.3f}-{soundtrack_end:.3f}s",
            )
        )
        violations += int(not soundtrack_ok)

    if timeline.subtitle_track is not None and timeline.subtitle_track.mode != SubtitleMode.NONE:
        track = timeline.subtitle_track
        cue_ranges_ok = bool(track.cues) and all(
            cue.start_seconds >= 0 and cue.end_seconds <= output_duration + 0.01
            for cue in track.cues
        )
        checks.append(
            ValidationCheck(
                name="subtitle_timeline_mapping",
                passed=cue_ranges_ok,
                expected=f"at least one subtitle cue within 0-{output_duration:.3f}s",
                actual=f"{len(track.cues)} cues",
            )
        )
        violations += int(not cue_ranges_ok)
        translation_required = track.mode in {SubtitleMode.ENGLISH, SubtitleMode.BILINGUAL}
        source_is_english = bool(transcript and transcript.language.lower().startswith("en"))
        translations_ok = not translation_required or source_is_english or all(
            cue.translated_text for cue in track.cues
        )
        checks.append(
            ValidationCheck(
                name="subtitle_translation_availability",
                passed=translations_ok,
                expected="English text exists for translated or bilingual subtitles",
                actual=(
                    "translation available"
                    if translations_ok
                    else "one or more retained dialogue cues lack English translation"
                ),
            )
        )
        violations += int(not translations_ok)

    for kind, items in (
        ("title_card", timeline.title_cards),
        ("text_overlay", timeline.text_overlays),
    ):
        for index, item in enumerate(items):
            range_ok = item.end_seconds <= output_duration + 0.01
            checks.append(
                ValidationCheck(
                    name=f"{kind}_{index + 1}_timeline_mapping",
                    passed=range_ok,
                    expected=f"0 <= item <= {output_duration:.3f}s",
                    actual=f"{item.start_seconds:.3f}-{item.end_seconds:.3f}s",
                )
            )
            violations += int(not range_ok)
            evidence_ok = item.user_supplied or bool(item.evidence_refs)
            checks.append(
                ValidationCheck(
                    name=f"{kind}_{index + 1}_grounding",
                    passed=evidence_ok,
                    expected="user-authored text or explicit evidence references",
                    actual="user supplied" if item.user_supplied else str(item.evidence_refs),
                )
            )
            violations += int(not evidence_ok)

    for index, card in enumerate(timeline.title_cards):
        if card.placement.value == "opening":
            placement_ok = card.start_seconds <= 0.25
        elif card.placement.value == "closing":
            placement_ok = card.end_seconds >= output_duration - 0.25
        else:
            placement_ok = card.start_seconds > 0 and card.end_seconds < output_duration
        checks.append(
            ValidationCheck(
                name=f"title_card_{index + 1}_placement",
                passed=placement_ok,
                expected=f"timing consistent with {card.placement.value}",
                actual=f"{card.start_seconds:.3f}-{card.end_seconds:.3f}s",
            )
        )
        violations += int(not placement_ok)

    if any(track.enabled and track.items for track in timeline.extension_tracks):
        warnings.append(
            QualityWarning(
                name="unsupported_extension_track_items",
                message="Unknown extension-track data is preserved but not rendered.",
                actual="one or more enabled extension tracks contain items",
                suggestion="Use the typed subtitle, title-card, and text-overlay fields for rendered text.",
            )
        )
    return ValidationReport(
        passed=all(check.passed for check in checks),
        checks=checks,
        warnings=warnings,
    ), violations


def soundtrack_window(
    music: MusicAnalysis, duration: float, track: SoundtrackTrack | None = None,
) -> tuple[float, float]:
    start = track.timeline_start_seconds if track else 0
    end = min(duration, track.timeline_end_seconds or duration) if track else duration
    if track is not None and not track.loop:
        end = min(end, start + music.duration_seconds)
    return start, end


def soundtrack_beat_times(
    music: MusicAnalysis, duration: float, track: SoundtrackTrack | None = None,
) -> list[float]:
    start, end = soundtrack_window(music, duration, track)
    if not music.beat_timestamps or music.duration_seconds <= 0 or end <= start:
        return []
    loops = int((end - start) / music.duration_seconds) + 1 if track is None or track.loop else 1
    return [
        start + loop * music.duration_seconds + beat
        for loop in range(loops) for beat in music.beat_timestamps
        if start <= start + loop * music.duration_seconds + beat < end
    ]


def cut_to_beat_error(
    clips: list[TimelineClip], beats: list[float], *, window: tuple[float, float] | None = None,
) -> float | None:
    if len(clips) < 2 or not beats:
        return None
    starts = [start for start, _ in list(visual_timeline_ranges(clips).values())[1:]]
    if window is not None:
        starts = [start for start in starts if window[0] <= start < window[1]]
    errors = [min(abs(start - beat) for beat in beats) for start in starts]
    return round(sum(errors) / len(errors), 4) if errors else None

