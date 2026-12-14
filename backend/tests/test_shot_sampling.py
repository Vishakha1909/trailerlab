from app.shot_sampling import sample_shots_by_time


def test_shot_budget_covers_entire_film_even_when_cuts_cluster_at_the_start() -> None:
    shots = [(index / 10, (index + 1) / 10) for index in range(100)]
    shots.extend((start, start + 4) for start in range(10, 110, 4))
    selected = sample_shots_by_time(shots, 16, lambda span: sum(span) / 2)

    assert len(selected) == len(set(selected)) == 16
    assert selected == sorted(selected)
    assert (selected[0], selected[-1]) == (shots[0], shots[-1])
    assert sum(start >= 50 for start, _ in selected) >= 7


def test_single_shot_query_prefers_the_middle_of_the_window() -> None:
    assert sample_shots_by_time([0, 5, 9, 20], 1, float) == [9]
