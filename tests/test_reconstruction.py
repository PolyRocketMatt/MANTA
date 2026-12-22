"""Registrations in both directions and the reconstruction of a stack."""
import numpy as np
import pytest
import scipy.sparse as sp

import manta
from manta.backend import NumpyBackend, TorchBackend
from manta.reconstruction.reconcile import align_bidirectional

from conftest import make_sections, make_slices

# Workers may run with another number of BLAS threads, which alone changes displacements by up to 0.2 um through round-off.
# Displacements of two different pairs of these sections differ by more than 40 um.
TOLERANCE = 1.0


def test_bidirectional_results_belong_to_their_pair(domain_arguments, fast_config):
    """Parallel results arrive in the order of completion; the first pairs are the slowest here."""
    sections = make_sections([2500, 1500, 400, 300])
    coords = [s.coords for s in sections]
    arguments = (coords, [s.embedding for s in sections], *domain_arguments(sections))
    runs = [align_bidirectional(*arguments, skip=1, config=fast_config(), n_jobs=n_jobs, verbose=False) for n_jobs in (1, 3)]
    expected = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]
    for forward, backward in runs:
        assert list(forward) == expected and list(backward) == [(target, source) for source, target in expected]
        for (source, target), result in (forward | backward).items():
            assert len(result.source_coords) == len(coords[source])
            np.testing.assert_array_equal(result.target_coords, coords[target])
    for sequential, parallel in zip(*runs):
        for pair in sequential:
            np.testing.assert_allclose(parallel[pair].displacement(), sequential[pair].displacement(), atol=TOLERANCE)


def test_parallel_workers_use_the_default_backend(fast_config):
    """The backend chosen with set_backend also runs in the worker processes."""
    class Marked(NumpyBackend):
        def estep_knn(self, *args, **kwargs):
            raise RuntimeError("marked backend")

    sections = make_sections([300, 250])
    original = manta.get_backend()
    try:
        manta.set_backend(Marked())
        with pytest.raises(RuntimeError, match="marked backend"):
            align_bidirectional([s.coords for s in sections], [s.embedding for s in sections], config=fast_config(), n_jobs=2, verbose=False)
    finally:
        manta.set_backend(original)


def test_torch_backend_reaches_the_workers(fast_config):
    """A torch backend with matrices in its cache can be sent to the workers and gives the same result there."""
    sections = make_sections([300, 250])
    arguments = ([s.coords for s in sections], [s.embedding for s in sections])
    backend = TorchBackend(device="cpu")
    runs = []
    for n_jobs in (1, 2):
        backend.spmm(sp.eye(3, format="csr"), np.ones((3, 2)))
        assert backend._sparse
        runs.append(align_bidirectional(*arguments, config=fast_config(), backend=backend, n_jobs=n_jobs, verbose=False))
    for sequential, parallel in zip(*runs):
        for pair in sequential:
            np.testing.assert_allclose(parallel[pair].displacement(), sequential[pair].displacement(), atol=TOLERANCE)


@pytest.mark.parametrize("bidirectional", [False, True])
def test_reconstruct(bidirectional, fast_config, capfd):
    """Small stack in single precision; nothing is printed with verbose=False."""
    slices = make_slices([500, 420, 460, 380])
    result = manta.reconstruct(
        slices, bidirectional=bidirectional, pair_config=fast_config(), verbose=False,
        representation_config=manta.RepresentationConfig(n_pcs=5, n_nmf=4, dtype=np.float32),
        domain_config=manta.DomainConfig(n_domains=6, levels=(2, 3), n_features=8), stack_config=manta.StackConfig(n_iter=2, n_samples=3))
    assert capfd.readouterr() == ("", "")
    assert sorted(result.pairs) == [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]
    assert (result.registrations is not None) == bidirectional
    points = result.all_xyz()
    assert points.shape == (sum(s.n_cells for s in slices), 3) and np.isfinite(points).all()
    assert np.isfinite(result.aligned_sd(1)).all() and len(result.pair_table()) == 5
    assert [len(p) for p in result.refined_posteriors] == [s.n_cells for s in slices]


def test_progress_is_shown_by_default(fast_config, capfd):
    """One bar over the pairs, no bars of the individual registrations."""
    manta.reconstruct(make_slices([300, 260, 280]), skip=0, pair_config=fast_config(point_max_iter=1),
                      representation_config=manta.RepresentationConfig(n_pcs=4, n_nmf=3),
                      domain_config=manta.DomainConfig(n_domains=4, levels=(2,), n_features=6), stack_config=manta.StackConfig(n_iter=1, n_samples=2))
    out, err = capfd.readouterr()
    assert "Registering pairs" in err and "Rigid alignment" not in err and "image likelihood" not in err
    assert "{" not in out
