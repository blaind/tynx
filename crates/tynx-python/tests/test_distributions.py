"""Categorical and Normal distribution behavior."""

import math
from typing import cast

import pytest
import tynx


def test_categorical_log_prob_entropy_and_gradients() -> None:
    logits = tynx.Tensor([[0.0, math.log(3.0)]], requires_grad=True)
    distribution = tynx.distributions.Categorical(logits=logits)
    action = tynx.Tensor([0], dtype="int64")

    log_prob = distribution.log_prob(action)
    entropy = distribution.entropy()
    (-log_prob).mean().backward()

    assert log_prob.tolist() == pytest.approx([math.log(0.25)])
    assert entropy.tolist() == pytest.approx([-(0.25 * math.log(0.25) + 0.75 * math.log(0.75))])
    assert logits.grad is not None
    assert logits.grad.flatten().tolist() == pytest.approx([-0.75, 0.75])


def test_categorical_sampling_is_seeded_detached_and_advances_rng() -> None:
    distribution = tynx.distributions.Categorical(logits=tynx.Tensor([[0.0, 0.0]] * 128))

    first = distribution.sample(seed=123)
    repeated = distribution.sample(seed=123)
    advanced = distribution.sample()

    assert first.dtype == "int64"
    assert first.shape == (128,)
    assert first.tolist() == repeated.tolist()
    assert advanced.tolist() != repeated.tolist()

    tynx.manual_seed(77)
    manual_first = distribution.sample()
    tynx.manual_seed(77)
    manual_repeated = distribution.sample()
    assert manual_first.tolist() == manual_repeated.tolist()


def test_categorical_sample_shape_leads_batch_shape() -> None:
    distribution = tynx.distributions.Categorical(logits=tynx.Tensor([[0.0, 1.0], [1.0, 0.0]]))

    first = distribution.sample((3, 4), seed=91)
    repeated = distribution.sample((3, 4), seed=91)

    assert first.shape == (3, 4, 2)
    assert first.tolist() == repeated.tolist()


def test_categorical_log_prob_broadcasts_leading_sample_dimensions() -> None:
    distribution = tynx.distributions.Categorical(
        logits=tynx.Tensor([[1.0, 2.0, 0.5], [0.0, 1.0, 3.0]])
    )

    selected = distribution.log_prob(tynx.Tensor([[1, 2], [0, 1]], dtype="int64"))

    first_normalizer = math.log(math.exp(1.0) + math.exp(2.0) + math.exp(0.5))
    second_normalizer = math.log(math.exp(0.0) + math.exp(1.0) + math.exp(3.0))
    assert selected.shape == (2, 2)
    assert selected.flatten().tolist() == pytest.approx(
        [
            2.0 - first_normalizer,
            3.0 - second_normalizer,
            1.0 - first_normalizer,
            1.0 - second_normalizer,
        ]
    )


def test_categorical_log_prob_broadcasts_singleton_batch_dimension() -> None:
    distribution = tynx.distributions.Categorical(
        logits=tynx.Tensor([[1.0, 2.0, 0.5], [0.0, 1.0, 3.0]])
    )

    selected = distribution.log_prob(tynx.Tensor([[1], [2]], dtype="int64"))

    assert selected.shape == (2, 2)


def test_categorical_log_prob_rejects_incompatible_batch_shape() -> None:
    distribution = tynx.distributions.Categorical(
        logits=tynx.Tensor([[1.0, 2.0, 0.5], [0.0, 1.0, 3.0]])
    )

    with pytest.raises(ValueError, match="not broadcastable"):
        distribution.log_prob(tynx.Tensor([[1, 2, 0]], dtype="int64"))


def test_normal_log_prob_entropy_gradients_and_seeded_sample() -> None:
    loc = tynx.Tensor([0.0, 1.0], requires_grad=True)
    scale = tynx.Tensor([1.0, 2.0], requires_grad=True)
    distribution = tynx.distributions.Normal(loc, scale)
    value = tynx.Tensor([1.0, 1.0])

    log_prob = distribution.log_prob(value)
    entropy = distribution.entropy()
    (-log_prob).sum().backward()

    assert log_prob.tolist() == pytest.approx(
        [-0.5 - 0.5 * math.log(2.0 * math.pi), -math.log(2.0) - 0.5 * math.log(2.0 * math.pi)]
    )
    assert entropy.tolist() == pytest.approx(
        [
            0.5 * math.log(2.0 * math.pi * math.e),
            math.log(2.0) + 0.5 * math.log(2.0 * math.pi * math.e),
        ]
    )
    assert loc.grad is not None
    assert loc.grad.tolist() == pytest.approx([-1.0, 0.0])
    assert scale.grad is not None
    assert scale.grad.tolist() == pytest.approx([0.0, 0.5])

    first = distribution.sample(seed=42)
    repeated = distribution.sample(seed=42)
    assert first.tolist() == repeated.tolist()
    assert first.requires_grad is False
    assert tynx.distributions.Normal(loc, 1.0).entropy().shape == (2,)


def test_normal_sample_shape_leads_broadcast_batch_shape() -> None:
    distribution = tynx.distributions.Normal(
        tynx.Tensor([[0.0, 1.0]]),
        tynx.Tensor([[1.0], [2.0]]),
    )

    first = distribution.sample((3,), seed=42)
    repeated = distribution.sample((3,), seed=42)

    assert first.shape == (3, 2, 2)
    assert first.tolist() == repeated.tolist()
    assert not first.requires_grad


@pytest.mark.parametrize(
    ("loc_shape", "scale_shape"),
    [((0, 1), (1, 3)), ((1, 3), (0, 1))],
)
def test_normal_sample_broadcast_preserves_empty_dimensions(
    loc_shape: tuple[int, ...],
    scale_shape: tuple[int, ...],
) -> None:
    distribution = tynx.distributions.Normal(
        tynx.zeros(loc_shape),
        tynx.ones(scale_shape),
    )

    sample = distribution.sample((2,), seed=42)

    assert sample.shape == (2, 0, 3)
    assert sample.tolist() == [[], []]


def test_normal_sample_rejects_empty_dimension_against_non_unit_dimension() -> None:
    distribution = tynx.distributions.Normal(
        tynx.zeros((0,)),
        tynx.ones((2,)),
    )

    with pytest.raises(ValueError, match="not broadcastable"):
        distribution.sample()


def test_distribution_sample_shape_is_capturable_and_rng_advances() -> None:
    @tynx.compile(fullgraph=True)
    def draw(logits: tynx.Tensor) -> tynx.Tensor:
        return tynx.distributions.Categorical(logits=logits).sample((32,))

    logits = tynx.Tensor([0.0, 0.0])
    first = draw(logits)
    second = draw(logits)

    assert first.shape == (32,)
    assert second.shape == (32,)
    assert first.tolist() != second.tolist()
    assert draw.graph_count == 1
    assert draw.replay_count == 1


def test_distribution_argument_errors_are_visible() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        tynx.distributions.Categorical()
    with pytest.raises(ValueError, match="exactly one"):
        tynx.distributions.Categorical(
            probs=tynx.Tensor([0.5, 0.5]), logits=tynx.Tensor([0.0, 0.0])
        )
    with pytest.raises(TypeError, match="float32"):
        tynx.distributions.Normal(tynx.Tensor([0], dtype="int64"), tynx.Tensor([1.0]))
    for scale in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="greater than zero"):
            tynx.distributions.Normal(0.0, scale)
    for tensor_scale in (
        tynx.Tensor([1.0, 0.0]),
        tynx.Tensor([-1.0, 1.0]),
        tynx.Tensor([float("nan")]),
    ):
        with pytest.raises(ValueError, match="greater than zero"):
            tynx.distributions.Normal(tynx.Tensor([0.0]), tensor_scale, validate_args=True)
    with pytest.raises(TypeError, match="validate_args must be a bool or None"):
        tynx.distributions.Normal(0.0, 1.0, validate_args=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="sample_shape must be a tuple"):
        tynx.distributions.Normal(0.0, 1.0).sample([2])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative"):
        tynx.distributions.Categorical(logits=tynx.Tensor([0.0, 1.0])).sample((-1,))


def test_normal_tensor_scale_validation_is_explicit() -> None:
    scale = tynx.Tensor([1.0, 0.0])

    distribution = tynx.distributions.Normal(tynx.Tensor([0.0]), scale)

    assert distribution.scale is scale


def test_normal_validate_args_false_consistently_skips_scale_checks() -> None:
    scalar = tynx.distributions.Normal(0.0, -1.0, validate_args=False)
    tensor_scale = tynx.Tensor([-1.0])
    tensor = tynx.distributions.Normal(
        tynx.Tensor([0.0]),
        tensor_scale,
        validate_args=False,
    )

    assert scalar.scale.item() == pytest.approx(-1.0)
    assert tensor.scale is tensor_scale


def test_categorical_with_an_impossible_class_has_finite_entropy() -> None:
    masked = tynx.distributions.Categorical(logits=tynx.Tensor([[-math.inf, 0.0, 0.0]]))
    certain = tynx.distributions.Categorical(probs=tynx.Tensor([[1.0, 0.0]]))

    assert masked.entropy().tolist() == pytest.approx([math.log(2.0)])
    assert masked.log_prob(tynx.Tensor([0], dtype="int64")).tolist() == [-math.inf]
    assert certain.entropy().tolist() == pytest.approx([1.192093e-07], rel=1e-4)
    assert certain.log_prob(tynx.Tensor([1], dtype="int64")).tolist() == pytest.approx([-15.942385])


def test_categorical_entropy_gradient_ignores_an_impossible_class() -> None:
    logits = tynx.Tensor([[0.5, -0.5]], requires_grad=True)
    mask = tynx.Tensor([[0.0, 0.0, -math.inf]])
    padded = tynx.cat([logits, tynx.Tensor([[0.0]])], dim=1) + mask

    tynx.distributions.Categorical(logits=padded).entropy().sum().backward()

    assert logits.grad is not None
    assert all(
        math.isfinite(value) for value in cast(list[float], logits.grad.reshape(-1).tolist())
    )


def test_categorical_without_classes_does_not_panic() -> None:
    empty = tynx.distributions.Categorical(logits=tynx.zeros(3, 0))

    assert empty.entropy().tolist() == [0.0, 0.0, 0.0]


def test_float16_categorical_with_an_impossible_class_has_finite_entropy() -> None:
    masked = tynx.distributions.Categorical(
        logits=tynx.Tensor([[-math.inf, 0.0, 0.0]], dtype="float16")
    )
    certain = tynx.distributions.Categorical(probs=tynx.Tensor([[1.0, 0.0]], dtype="float16"))

    assert masked.entropy().dtype == "float16"
    assert masked.entropy().tolist() == pytest.approx([math.log(2.0)], abs=1e-3)
    assert certain.entropy().tolist() == pytest.approx([0.0009775], rel=1e-3)


def test_categorical_samples_use_unclamped_probabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    def sample(logits: tynx.Tensor, seed: object) -> tynx.Tensor:
        assert logits.tolist() == [[0.0, -math.inf]]
        return tynx.tensor([0])

    monkeypatch.setattr(tynx.distributions, "_categorical_sample", sample)
    certain = tynx.distributions.Categorical(probs=tynx.tensor([[1.0, 0.0]]))
    assert certain.sample().tolist() == [0]
