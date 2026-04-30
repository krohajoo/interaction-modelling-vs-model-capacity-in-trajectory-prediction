import torch
from torch import nn


class SocialLSTMLoss(nn.Module):                                            # pred: (B, T, A, 5), target: (B, T, A, 2), mask: (B, T, A)
    """Negative log-likelihood loss for a bivariate Gaussian output.

    The model predicts (mu_x, mu_y, sigma_x, sigma_y, rho) per timestep and agent.
    This computes the masked mean NLL over all valid entries.
    """
    def forward(self, pred, target, mask):
        mu_x, mu_y, sx, sy, rho = pred.unbind(-1)
        dx = target[..., 0] - mu_x
        dy = target[..., 1] - mu_y

        sx = sx.clamp_min(1e-6)
        sy = sy.clamp_min(1e-6)

        Q = (dx**2 / sx**2) + (dy**2 / sy**2) - (2 * rho * dx * dy) / (sx * sy)

        one_minus_rho2 = (1 - rho**2).clamp_min(1e-8)
        L = torch.log(sx * sy) + 0.5 * torch.log(one_minus_rho2) + Q / (2 * one_minus_rho2)

        mask = mask.to(L.dtype)
        den = mask.sum().clamp_min(1)
        return (L * mask).sum() / den
    

def average_displacement_error(pred, target, mask):                         # pred: (B, T, A, 5), target: (B, T, A, 2), mask: (B, T, A)
    diff = pred[..., :2] - target
    e = torch.linalg.norm(diff, dim=-1)

    mask = mask.to(e.dtype)
    den = mask.sum().clamp_min(1)
    return (e * mask).sum() / den


def final_displacement_error(pred, target, mask):                           # pred: (B, T, A, 5), target: (B, T, A, 2), mask: (B, T, A)
    diff = pred[:, -1, :, :2] - target[:, -1]
    e = torch.linalg.norm(diff, dim=-1)

    mask = mask[:, -1, :].to(e.dtype)
    den = mask.sum().clamp_min(1)
    return (e * mask).sum() / den


def average_nl_displacement_error(pred, target, mask, tau=0.1):
    diff = pred[..., :2] - target
    e = torch.linalg.norm(diff, dim=-1)                       # (B, T, A)

    acc = target[:, 2:, :, :] - 2 * target[:, 1:-1, :, :] + target[:, :-2, :, :]
    curvature = torch.linalg.norm(acc, dim=-1)                  # (B, T-2, A)

    mask_nl = torch.zeros_like(e, dtype=torch.bool)
    mask_nl[:, 1:-1] = curvature > tau

    mask = mask.to(e.dtype)
    mask_nl = mask_nl.to(e.dtype)

    den = (mask * mask_nl).sum().clamp_min(1)
    return (e * mask * mask_nl).sum() / den