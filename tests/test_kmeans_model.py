import numpy as np
import pytest

from notebooks.lib.models.kmeans import PerClassKMeansClassifier, _sq_distances, kmeans


def three_blobs(n_per_class=(40, 20, 10), seed=0):
    """Three well-separated 2-D blobs labelled like overall_impact."""
    rng = np.random.default_rng(seed)
    labels = ["Beneficial", "Neutral", "Negative"]
    centers = np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 6.0]])
    X = np.vstack([rng.normal(c, 0.5, size=(n, 2)) for c, n in zip(centers, n_per_class)])
    y = np.concatenate([[label] * n for label, n in zip(labels, n_per_class)])
    return X, y, dict(zip(labels, centers))


def test_kmeans_inertia_never_increases_between_steps():
    X, _, _ = three_blobs()
    history, _, inertia = kmeans(X, 4, rng=0)
    step_inertia = [_sq_distances(X, c).min(axis=1).sum() for c in history]
    assert np.all(np.diff(step_inertia) <= 1e-9)
    assert step_inertia[-1] == pytest.approx(inertia)


def test_kmeans_nan_input_raises_value_error():
    X, _, _ = three_blobs()
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        kmeans(X, 2, rng=0)


def test_classifier_ks_dict_creates_k_centroids_per_class():
    X, y, _ = three_blobs()
    ks = {"Beneficial": 3, "Neutral": 2, "Negative": 1}
    clf = PerClassKMeansClassifier(ks=ks).fit(X, y)
    assert len(clf.cluster_centers_) == 6
    for label, k in ks.items():
        assert int((clf.cluster_labels_ == label).sum()) == k


def test_classifier_ks_dict_maps_centroids_to_correct_class():
    X, y, true_centers = three_blobs()
    clf = PerClassKMeansClassifier(ks={"Beneficial": 1, "Neutral": 1, "Negative": 1}).fit(X, y)
    for center, label in zip(clf.cluster_centers_, clf.cluster_labels_):
        assert np.linalg.norm(center - true_centers[label]) < 0.5
    assert (clf.predict(X) == y).mean() == 1.0


def test_classifier_missing_ks_entries_default_to_one_centroid():
    X, y, _ = three_blobs()
    clf = PerClassKMeansClassifier(ks={"Beneficial": 2}).fit(X, y)
    assert clf.ks_ == {"Beneficial": 2, "Negative": 1, "Neutral": 1}


def test_classifier_k_larger_than_class_raises_value_error():
    X, y, _ = three_blobs()
    with pytest.raises(ValueError, match="Negative"):
        PerClassKMeansClassifier(ks={"Negative": 11}).fit(X, y)


def test_classifier_unknown_class_in_ks_raises_value_error():
    X, y, _ = three_blobs()
    with pytest.raises(ValueError, match="not present"):
        PerClassKMeansClassifier(ks={"Neutrall": 2}).fit(X, y)


def test_classifier_predict_proba_rows_sum_to_one_and_match_predict():
    X, y, _ = three_blobs()
    clf = PerClassKMeansClassifier(ks={"Beneficial": 2}).fit(X, y)
    proba = clf.predict_proba(X)
    assert proba.shape == (len(X), 3)
    assert np.allclose(proba.sum(axis=1), 1)
    assert np.array_equal(clf.classes_[proba.argmax(axis=1)], clf.predict(X))


def test_classifier_same_random_state_gives_same_centroids():
    X, y, _ = three_blobs()
    a = PerClassKMeansClassifier(ks={"Beneficial": 3}, random_state=7).fit(X, y)
    b = PerClassKMeansClassifier(ks={"Beneficial": 3}, random_state=7).fit(X, y)
    assert np.array_equal(a.cluster_centers_, b.cluster_centers_)
