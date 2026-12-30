import smoothkick  # noqa: F401
import torch

from smoothkick.scales import StepScale


def rollout(steps=400, robots=8):
    """Four inputs: one that never changes, a slow one, a fast one and one ten times faster."""
    torch.manual_seed(0)
    x = torch.randn(steps, robots, 4) * torch.tensor([0.0, 0.01, 0.1, 1.0])
    x[:, :, 0] = torch.linspace(-3, 3, robots)  # different for every robot, but constant
    return x, torch.zeros(steps, robots)


def test_an_input_that_never_changes_gets_scale_zero():
    scale = StepScale(4)
    scale.update(*rollout())
    assert scale.value()[0] == 0


def test_scales_grow_with_the_size_of_the_steps():
    scale = StepScale(4)
    scale.update(*rollout())
    slow, fast, faster = scale.value()[1:]
    assert torch.isclose(fast / slow, torch.tensor(10.0), rtol=0.05)
    assert torch.isclose(faster / fast, torch.tensor(10.0), rtol=0.05)


def test_the_mean_square_is_one_so_that_weights_can_be_compared_with_the_paper():
    scale = StepScale(4)
    scale.update(*rollout())
    assert torch.isclose(scale.value().square().mean(), torch.tensor(1.0))


def test_the_jump_back_to_the_start_does_not_count():
    x, done = rollout()
    x[200:, :, 0] += 50.0  # a new penalty starts somewhere else
    done[199] = 1
    scale = StepScale(4)
    scale.update(x, done)
    assert scale.value()[0] == 0


def test_the_scales_of_equal_inputs_are_one():
    torch.manual_seed(0)
    scale = StepScale(3)
    scale.update(torch.randn(5000, 4, 3), torch.zeros(5000, 4))
    assert torch.allclose(scale.value(), torch.ones(3), atol=0.03)


def test_before_the_first_update_it_is_the_papers_penalty():
    assert torch.equal(StepScale(3).value(), torch.ones(3))
