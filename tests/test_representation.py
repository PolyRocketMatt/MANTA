"""Configuration defaults, the joint representation and the domain model."""
import inspect
from dataclasses import fields

import numpy as np
import pytest

import manta
from manta.config import DomainConfig, PairwiseConfig, RepresentationConfig, StackConfig
from manta.core.graph import knn_graph
from manta.domains import potts_mean_field
from manta.gpu._online_nmf import _online_nmf
from manta.plotting import plot_acceptance_test, plot_convergence

from conftest import make_slices


def defaults(function):
    return {name: parameter.default for name, parameter in inspect.signature(function).parameters.items()
            if parameter.default is not parameter.empty}


@pytest.mark.parametrize("function, config, complete", [
    (manta.fit_joint_representation, RepresentationConfig, True),
    (manta.DomainModel, DomainConfig, True),
    (manta.JointRepresentation, RepresentationConfig, False),
    (manta.JointRepresentation.transform, RepresentationConfig, False),
    (_online_nmf, RepresentationConfig, False),
    (potts_mean_field, DomainConfig, False),
])
def test_defaults_are_those_of_the_config(function, config, complete):
    given, expected = defaults(function), {f.name: getattr(config(), f.name) for f in fields(config)}
    shared = set(given) & set(expected) - ({"dtype"} if function is _online_nmf else set())     # its dtype is a torch one
    assert shared
    assert {name: given[name] for name in shared} == {name: expected[name] for name in shared}
    if complete:
        assert set(expected) <= set(given)


def test_other_defaults():
    assert defaults(knn_graph)["n_neighbours"] == DomainConfig.n_neighbours
    assert defaults(plot_convergence)["tolerance"] == PairwiseConfig.point_tolerance
    assert defaults(plot_convergence)["fold_threshold"] == PairwiseConfig.fold_threshold
    assert defaults(plot_acceptance_test)["tolerance"] == PairwiseConfig.point_gate_tolerance
    assert {RepresentationConfig().seed, DomainConfig().seed, PairwiseConfig().seed, PairwiseConfig().auto_seed, StackConfig().seed} == {42}
    assert RepresentationConfig().nmf_solver == "online"


def test_every_setting_is_a_field():
    """A class attribute without annotation would not be a parameter of the configuration."""
    for config in (RepresentationConfig, DomainConfig, PairwiseConfig, StackConfig):
        assert {name for name in vars(config) if not name.startswith("_")} <= {f.name for f in fields(config)}
    assert RepresentationConfig(dtype=np.float32).dtype is np.float32
    assert PairwiseConfig(point_sigma_min=0.7).point_sigma_min == 0.7


@pytest.mark.parametrize("solver", ["online", "sklearn"])
def test_sparse_and_dense_input_agree(solver):
    results = [manta.fit_joint_representation(make_slices([500, 400], sparse=sparse), n_pcs=5, n_nmf=4, nmf_solver=solver, verbose=False)[1]
               for sparse in (True, False)]
    for sparse, dense in zip(*results):
        for from_sparse, from_dense in zip(sparse, dense):
            np.testing.assert_allclose(from_sparse, from_dense, rtol=1e-6, atol=1e-8)


def test_dtype_of_the_embeddings():
    slices = make_slices([400, 300])
    model, single = manta.fit_joint_representation(slices, n_pcs=5, n_nmf=4, dtype=np.float32, verbose=False)
    assert all(array.dtype == np.float32 for embedding in single for array in embedding)
    double = model.transform(slices[0].X, verbose=False)
    assert all(array.dtype == np.float64 for array in double)
    np.testing.assert_allclose(single[0][0], double[0], rtol=1e-4, atol=1e-4)


def test_domain_posteriors_are_probabilities():
    slices = make_slices([500, 400])
    _, embeddings = manta.fit_joint_representation(slices, n_pcs=5, n_nmf=4, verbose=False)
    model = manta.DomainModel(n_domains=6, levels=(2, 3), n_features=8).fit(slices, embeddings, verbose=False)
    refined = model.refine_3d([np.c_[s.coords, np.full(s.n_cells, s.z)] for s in slices], verbose=False)
    for k, section in enumerate(slices):
        for level in model.levels:
            posteriors = model.posteriors(k, level)
            assert posteriors.shape == (section.n_cells, level) and posteriors.min() >= 0
            np.testing.assert_allclose(posteriors.sum(1), 1.0)
        np.testing.assert_allclose(refined[k].sum(1), 1.0)
    assert model.prior().sum() == pytest.approx(1.0)
