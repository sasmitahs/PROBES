import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'supplied/PROBES'))
from probes import ProbesCache, ProbesRelease, build_sprobes_models
from mechanisms import cyclic_five_design, exact_moments, split_noise_moments, steiner_noise_moments, tensor_noise_moments


def test_tensor_same_noise_equivalence():
    generator = np.random.default_rng(42)
    for dimension in (1, 2, 4, 6):
        features = generator.uniform(size=(17, dimension))
        response = generator.uniform(size=17)
        cache = ProbesCache(features, response)
        noise = generator.laplace(size=cache.N_joint)
        full = cache.assemble_gram(ProbesRelease(cache.A_c + noise[:cache.K], cache.B_c + noise[cache.K:], dimension, 2))
        moments = exact_moments(features, response)
        errors = tensor_noise_moments(noise, dimension)
        for original, exact, error in zip(full, moments, errors):
            np.testing.assert_allclose(original, exact + error, rtol=1e-12, atol=1e-10)


def test_steiner_same_noise_equivalence():
    generator = np.random.default_rng(43)
    for dimension, model in build_sprobes_models().items():
        features = generator.uniform(size=(17, dimension))
        response = generator.uniform(size=17)
        noise = generator.laplace(size=model.N)
        full = model.gram_from_cells(model.compute_cells(features, response) + noise)
        moments = exact_moments(features, response)
        errors = steiner_noise_moments(noise, dimension, model.steiner_blocks, model.diag_blocks)
        for original, exact, error in zip(full, moments, errors):
            np.testing.assert_allclose(original, exact + error, rtol=1e-12, atol=1e-10)


def test_requested_five_designs():
    for points in (41, 61):
        blocks, bases = cyclic_five_design(points)
        assert len(bases) == (points - 1) // 20
        assert len(blocks) == points * (points - 1) // 20


def test_naive_query_count_and_symmetry():
    for dimension in (1, 12, 40, 60):
        count = (dimension + 1) * (dimension + 4) // 2
        noise = np.arange(count, dtype=float)
        gram, cross = split_noise_moments(noise, dimension)
        np.testing.assert_array_equal(gram, gram.T)
        np.testing.assert_array_equal(cross, noise[-dimension-1:])