import pytest

from qrc.item_risk import item_difficulty, fit, predict


def test_difficulty_excludes_own_family_and_weights_other_families_equally():
    families = {"a": "A", "a2": "A", "b": "B", "b2": "B", "c": "C", "d": "D"}
    ref = {(m, "coding"): {"one": v}
           for m, v in zip(families, [False, False, True, True, False, False])}
    # A is excluded even if supplied in the pool; D is not in the training pool.
    assert item_difficulty(ref, families, "a", "coding", "one",
                           ["a", "a2", "b", "b2", "c"]) == 0.5
    with pytest.raises(ValueError, match="no other"):
        item_difficulty(ref, families, "a", "coding", "one", ["a", "a2"])


def test_fit_uses_training_group_means_and_pooled_slope():
    train = [("a", "coding", "Q4_K_M", "one", 0, 0),
             ("b", "coding", "Q4_K_M", "two", 1, 1),
             ("a", "math", "Q8_0", "one", 0, 0),
             ("b", "math", "Q8_0", "two", .5, 0)]
    centers, slope = fit(train)
    assert centers["coding", "Q4_K_M"] == (.5, .5)
    assert slope == pytest.approx(.8)
    # Prediction must not read the held-out label.
    assert predict(("c", "coding", "Q4_K_M", "x", 1, 0), centers, slope) == (.5, .9)
    assert predict(("c", "coding", "Q4_K_M", "x", 1, 1), centers, slope) == (.5, .9)
    assert predict(("c", "math", "Q8_0", "x", 0, 1), centers, slope) == (0, 0)
