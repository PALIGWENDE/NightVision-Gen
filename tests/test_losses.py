import torch

from nightvision.losses import DiffusionObjective, EdgePreservationLoss, sobel_magnitude
from nightvision.models.diffusion import DiffusionOutput


def _output(x0_pred: torch.Tensor) -> DiffusionOutput:
    noise = torch.randn_like(x0_pred)
    return DiffusionOutput(
        noise=noise,
        predicted_noise=noise.clone(),
        predicted_x0=x0_pred,
        timesteps=torch.zeros(x0_pred.shape[0], dtype=torch.long),
        signal_weight=torch.ones(x0_pred.shape[0]),
    )


def test_sobel_flat_image_has_no_edges():
    edges = sobel_magnitude(torch.full((1, 3, 8, 8), 0.5))
    assert edges.max() < 1e-2


def test_sobel_detects_step_edge():
    image = torch.zeros(1, 3, 8, 8)
    image[..., 4:] = 1.0
    edges = sobel_magnitude(image)
    assert edges[..., 3:5].mean() > edges[..., :2].mean()


def test_edge_loss_zero_for_identical():
    x = torch.rand(2, 3, 16, 16) * 2 - 1
    assert EdgePreservationLoss()(x, x).item() < 1e-6


def test_edge_loss_weights():
    target = torch.zeros(2, 3, 16, 16)
    pred = target.clone()
    pred[1, :, :, 8:] = 1.0
    loss = EdgePreservationLoss()
    only_first = loss(pred, target, torch.tensor([1.0, 0.0]))
    only_second = loss(pred, target, torch.tensor([0.0, 1.0]))
    assert only_first < only_second


def test_objective_a_b_has_no_edge_term():
    out = DiffusionObjective(0.0)(_output(torch.zeros(1, 3, 8, 8)), torch.zeros(1, 3, 8, 8))
    assert "edge_loss" not in out
    assert out["loss"].item() == 0.0


def test_objective_c_adds_edge_term():
    target = torch.zeros(1, 3, 8, 8)
    pred = target.clone()
    pred[..., 4:] = 1.0
    out = DiffusionObjective(0.5)(_output(pred), target)
    assert out["edge_loss"] > 0
    assert torch.isclose(out["loss"], out["noise_loss"] + 0.5 * out["edge_loss"])
