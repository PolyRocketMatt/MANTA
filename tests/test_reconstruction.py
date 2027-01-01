"""Registrations in both directions and the reconstruction of a stack."""
import pickle
from dataclasses import replace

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


# ---------------------------------------------------------------- registrations made beforehand
SMALL = dict(representation_config=manta.RepresentationConfig(n_pcs=5, n_nmf=4),
             domain_config=manta.DomainConfig(n_domains=6, levels=(2, 3), n_features=8))
SMALL_STACK = manta.StackConfig(n_iter=2, n_samples=3)


@pytest.fixture(scope="module")
def registered(fast_config):
    """A prepared stack and its registrations in both directions, sent through pickle as between jobs."""
    slices = make_slices([500, 420, 460])
    prepared = manta.prepare_stack(slices, **SMALL, verbose=False)
    pairs = {pair: manta.register_pair(slices, prepared, *pair, fast_config()) for pair in manta.section_pairs(3, bidirectional=True)}
    return pickle.loads(pickle.dumps((slices, prepared, pairs)))


def forward_only(pairs):
    return {pair: result for pair, result in pairs.items() if pair[0] < pair[1]}


@pytest.mark.parametrize("bidirectional", [False, True])
def test_pairs_registered_separately_give_the_same_reconstruction(registered, bidirectional, fast_config, monkeypatch):
    slices, prepared, pairs = registered
    together = manta.reconstruct(make_slices([500, 420, 460]), **SMALL, pair_config=fast_config(), stack_config=SMALL_STACK,
                                 bidirectional=bidirectional, verbose=False)

    def refuse(*_, **__):
        raise AssertionError("a given registration was computed again")

    monkeypatch.setattr(manta.reconstruction.reconcile, "align_rigid", refuse)
    given = dict(reversed((pairs if bidirectional else forward_only(pairs)).items()))      # jobs end in any order
    separate = manta.reconstruct(slices, pair_config=fast_config(), stack_config=SMALL_STACK, bidirectional=bidirectional,
                                 prepared=prepared, pairs=given, verbose=False)
    assert list(separate.pairs) == list(together.pairs) == manta.section_pairs(3)
    np.testing.assert_allclose(separate.all_xyz(), together.all_xyz(), atol=1e-6)
    assert np.abs(separate.aligned(1) - slices[1].coords).max() > 1.0


def test_prepared_sections_keep_their_positions(registered, fast_config):
    """A placement made after the preparation is not undone by centring."""
    slices, prepared, _ = registered
    moved = [replace(s, coords=s.coords + [70.0 * k, 0.0]) for k, s in enumerate(slices)]
    before = [s.coords.copy() for s in moved]
    manta.reconstruct(moved, skip=0, pair_config=fast_config(point_max_iter=1), stack_config=SMALL_STACK, prepared=prepared, verbose=False)
    for section, coords in zip(moved, before):
        np.testing.assert_array_equal(section.coords, coords)


def test_pairs_that_do_not_belong_to_the_stack_are_refused(registered, fast_config):
    slices, prepared, pairs = registered
    forward = forward_only(pairs)

    def run(slices=slices, prepared=prepared, pairs=forward, **options):
        return manta.reconstruct(slices, pair_config=options.pop("pair_config", fast_config()), stack_config=SMALL_STACK, prepared=prepared, pairs=pairs,
                                 verbose=False, **options)

    with pytest.raises(ValueError, match="needs prepared"):
        run(prepared=None)
    with pytest.raises(ValueError, match=r"missing \[\(1, 2\)\]"):
        run(pairs={pair: result for pair, result in forward.items() if pair != (1, 2)})
    with pytest.raises(ValueError, match=r"not expected \[\(0, 2\)\]"):
        run(skip=0)
    with pytest.raises(ValueError, match="other positions"):
        run(slices=[replace(s, coords=s.coords + 5.0) for s in slices])
    with pytest.raises(ValueError, match="another lattice"):
        run(pair_config=fast_config(lattice_start=0.4))
    with pytest.raises(ValueError, match="no posterior"):
        run(pairs=forward | {(0, 1): replace(forward[(0, 1)], posterior_lattice=None)})
    with pytest.raises(ValueError, match="other sections"):
        run(slices=slices[:2], pairs=None)
