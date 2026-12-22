"""Small synthetic tissue shared by the tests: an ellipse with a few smooth, distinct expression patches."""
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
import scipy.sparse as sp

import manta

PATCHES = np.array([[-900.0, 300.0], [-400.0, -600.0], [100.0, 500.0], [300.0, -200.0], [900.0, 400.0], [900.0, -400.0]])
MERGE = np.repeat(np.eye(3), 2, axis=0)         # coarse domains: pairs of patches


def patch_weights(points):
    """Smooth intensity (N, 6) of every patch at anatomical positions."""
    return np.exp(-((points[:, None] - PATCHES[None]) ** 2).sum(-1) / (2 * 350.0 ** 2)) + 0.02


def tissue(rng, n):
    """n cells spread uniformly over an ellipse of 3000 x 2200 um."""
    points = rng.uniform(-1, 1, (3 * n, 2))
    return points[(points ** 2).sum(1) < 1][:n] * [1500.0, 1100.0]


def rotation(degrees):
    angle = np.deg2rad(degrees)
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def wave(points, amplitude=40.0):
    """Smooth displacement used as sectioning artefact."""
    return amplitude * np.c_[np.sin(points[:, 1] / 500), np.cos(points[:, 0] / 600)]


def make_slices(sizes, seed=0, sparse=True):
    """Sections with Poisson counts of 24 genes, 100 um apart; every second one is deformed."""
    rng, slices = np.random.default_rng(seed), []
    for k, n in enumerate(sizes):
        points = tissue(rng, n)
        counts = rng.poisson(np.repeat(4 * patch_weights(points), 4, axis=1) + 0.1).astype(float)
        coords = points + wave(points) * (k % 2)
        slices.append(manta.Slice(coords, sp.csr_matrix(counts) if sparse else counts, z=100.0 * k, name=f"s{k}"))
    return slices


def make_sections(sizes, seed=0):
    """Coordinates, noisy embeddings and domain posteriors of sections, without fitting a representation."""
    rng, sections = np.random.default_rng(seed), []
    for k, n in enumerate(sizes):
        points = tissue(rng, n)
        weights = patch_weights(points)
        distinct = weights ** 6                 # domains with narrow borders, as a fitted mixture gives them
        sections.append(SimpleNamespace(points=points, coords=points + wave(points) * (k % 2),
                                        embedding=weights + rng.normal(0, 0.02, weights.shape),
                                        posterior=distinct / distinct.sum(1, keepdims=True)))
    return sections


@pytest.fixture(scope="session")
def domain_arguments():
    """Turns two or more sections into the domain arguments of the registration functions."""
    def build(sections):
        frequencies = np.concatenate([s.posterior for s in sections]).mean(0)
        return [s.posterior for s in sections], frequencies, [MERGE, np.eye(6)]
    return build


@pytest.fixture(scope="session")
def fast_config():
    """Coarse and short registrations."""
    def build(**kwargs):
        return manta.PairwiseConfig(**(dict(max_control_points=150, point_max_iter=4, image_max_iter=30, image_outer=2,
                                            ransac_iter=300, min_bin_points=5) | kwargs))
    return build
