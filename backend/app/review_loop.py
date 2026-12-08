from collections.abc import Callable

from .schemas import CritiqueDecision, RenderCritique, RenderEvidence, TrailerVersion


EvidenceFactory = Callable[[TrailerVersion], RenderEvidence]
CritiqueFactory = Callable[[TrailerVersion, RenderEvidence], RenderCritique]
RevisionFactory = Callable[[TrailerVersion, RenderCritique, int], TrailerVersion]


def _violations(version: TrailerVersion) -> int:
    if version.render is None or version.render.metrics is None:
        return 10**9
    return version.render.metrics.timeline_constraint_violations


def run_bounded_post_render_review(
    initial: TrailerVersion,
    evidence_factory: EvidenceFactory,
    critique_factory: CritiqueFactory,
    revision_factory: RevisionFactory,
    *,
    max_revisions: int = 1,
) -> tuple[TrailerVersion, list[TrailerVersion]]:
    if not 0 <= max_revisions <= 2:
        raise ValueError("Post-render revisions must be between zero and two.")
    if initial.render is None or not initial.render.validation.passed:
        raise ValueError("Post-render review requires a valid rendered version.")
    history = [initial]
    current = initial
    best = initial
    for attempt in range(max_revisions + 1):
        evidence = evidence_factory(current)
        critique = critique_factory(current, evidence)
        current = current.model_copy(
            update={"evidence": evidence, "critiques": [*current.critiques, critique]}
        )
        history[-1] = current
        if critique.decision == CritiqueDecision.ACCEPT or attempt >= max_revisions:
            if current.render and current.render.validation.passed and (
                critique.decision == CritiqueDecision.ACCEPT or _violations(current) < _violations(best)
            ):
                best = current
            break
        candidate = revision_factory(current, critique, attempt + 1)
        candidate_valid = bool(candidate.render and candidate.render.validation.passed)
        if not candidate_valid:
            current = current.model_copy(
                update={
                    "selection_rationale": "Rejected invalid post-render revision; preserved previous valid render."
                }
            )
            history[-1] = current
            break
        history.append(candidate)
        current = candidate
    if best.id == initial.id and not best.selection_rationale:
        best = best.model_copy(
            update={"selection_rationale": "Preserved the valid original unless a valid revision was accepted or objectively reduced violations."}
        )
    return best, history
