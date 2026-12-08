from handobj.eval.testset_hoi import resolve_action_pass


def test_pass_evaluable_matches_visual_review_case():
    """cov global bajo por unknown, evaluable alto → pass con métrica evaluable."""
    info = resolve_action_pass(
        coverage_all=0.2044,
        coverage_evaluable=0.9024,
        n_evaluable_frames=41,
        min_coverage=0.50,
        pass_metric="evaluable",
    )
    assert info["pass"] is True
    assert info["pass_all_frames"] is False
    assert info["pass_basis"] == "evaluable"


def test_pass_all_strict_on_unknown_heavy():
    info = resolve_action_pass(
        coverage_all=0.42,
        coverage_evaluable=0.89,
        n_evaluable_frames=9,
        min_coverage=0.50,
        pass_metric="all",
    )
    assert info["pass"] is False
    assert info["pass_evaluable"] is True


def test_insufficient_evaluable_frames():
    info = resolve_action_pass(
        coverage_all=0.0,
        coverage_evaluable=1.0,
        n_evaluable_frames=2,
        min_coverage=0.50,
        min_evaluable_frames=3,
    )
    assert info["pass"] is False
    assert info["pass_basis"] == "evaluable_insufficient"