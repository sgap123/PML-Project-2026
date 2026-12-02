import numpy as np
import pytest

from notebooks.lib.models.kmeans3 import PerClassKMeansScreen, kmeans, squared_distances


def three_blobs(sizes=(40, 20, 10), spread=0.5, seed=0):
    """Three 2-D blobs labelled like overall_impact."""
    rng = np.random.default_rng(seed)
    labels = ["Beneficial", "Neutral", "Negative"]
    centers = np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 6.0]])
    X = np.vstack([rng.normal(c, spread, size=(n, 2)) for c, n in zip(centers, sizes)])
    y = np.concatenate([[label] * n for label, n in zip(labels, sizes)])
    return X, y, dict(zip(labels, centers))


def test_kmeans_finds_the_three_blobs():
    X, _, centers = three_blobs()
    centroids, labels, inertia = kmeans(X, 3, random_state=0)
    for c in centers.values():
        assert np.linalg.norm(centroids - c, axis=1).min() < 0.5
    assert len(np.unique(labels)) == 3
    assert inertia == pytest.approx(squared_distances(X, centroids).min(axis=1).sum())


def test_kmeans_nan_input_raises_value_error():
    X, _, _ = three_blobs()
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        kmeans(X, 2, random_state=0)


def test_screen_creates_k_centroids_per_class():
    X, y, _ = three_blobs()
    screen = PerClassKMeansScreen(ks={"Beneficial": 3, "Neutral": 2}).fit(X, y)
    assert len(screen.centroids_) == 6
    assert list(screen.centroid_class_).count("Beneficial") == 3
    assert list(screen.centroid_class_).count("Neutral") == 2
    assert list(screen.centroid_class_).count("Negative") == 1


def test_screen_tau_zero_is_nearest_centroid():
    X, y, _ = three_blobs(spread=2.0)
    screen = PerClassKMeansScreen(ks={"Beneficial": 2}, tau=0.0).fit(X, y)
    nearest = screen.classes_[screen.class_distances(X).argmin(axis=1)]
    assert np.array_equal(screen.predict(X), nearest)


def test_screen_lower_tau_flags_more_students():
    X, y, _ = three_blobs(spread=2.0)
    strict = PerClassKMeansScreen(tau=1.0).fit(X, y).predict(X) != "Beneficial"
    lenient = PerClassKMeansScreen(tau=-1.0).fit(X, y).predict(X) != "Beneficial"
    assert np.all(lenient[strict])  # everyone flagged by the strict screen is still flagged
    assert lenient.sum() > strict.sum()


def test_screen_flagged_rows_get_nearest_at_risk_class():
    X, y, _ = three_blobs()
    screen = PerClassKMeansScreen(tau=-np.inf).fit(X, y)
    assert np.array_equal(screen.predict(X), screen.risk_class(X))
    assert "Beneficial" not in screen.predict(X)


def test_screen_bad_settings_raise_value_error():
    X, y, _ = three_blobs()
    with pytest.raises(ValueError, match="safe_class"):
        PerClassKMeansScreen(safe_class="Fine").fit(X, y)
    with pytest.raises(ValueError, match="not in y"):
        PerClassKMeansScreen(ks={"Neutrall": 2}).fit(X, y)
    with pytest.raises(ValueError, match="Negative"):
        PerClassKMeansScreen(ks={"Negative": 11}).fit(X, y)
