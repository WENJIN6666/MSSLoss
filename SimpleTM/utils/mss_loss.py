from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _base_model(model: torch.nn.Module) -> torch.nn.Module:
    model = model.module if hasattr(model, "module") else model
    return model._orig_mod if hasattr(model, "_orig_mod") else model


def _output_parameters(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    model = _base_model(model)
    if hasattr(model, "Linear_Seasonal") and hasattr(model, "Linear_Trend"):
        modules = (model.Linear_Seasonal, model.Linear_Trend)
    elif hasattr(model, "cycleQueue") and hasattr(model, "model"):
        modules = (model.model,)
    elif hasattr(model, "projector"):
        modules = (model.projector,)
    elif hasattr(model, "decoder") and hasattr(model.decoder, "projection"):
        modules = (model.decoder.projection,)
    elif hasattr(model, "model") and hasattr(model.model, "head"):
        modules = (model.model.head,)
    elif hasattr(model, "projection"):
        modules = (model.projection,)
    else:
        raise ValueError("MSSLoss cannot identify the forecasting output module")
    parameters = [
        parameter
        for module in modules
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    if not parameters:
        raise ValueError("MSSLoss requires trainable output-module parameters")
    return parameters


def _stable_lse(prediction: torch.Tensor, target: torch.Tensor, tau: float) -> torch.Tensor:
    if tau <= 0:
        raise ValueError("tau must be positive")
    scaled_error = torch.abs(prediction - target) / tau
    return (tau * (torch.logsumexp(scaled_error, dim=1) - math.log(prediction.shape[1]))).mean()


def _moving_average(series: torch.Tensor, window: int) -> torch.Tensor:
    if window < 1:
        raise ValueError("window must be at least one")
    if window == 1:
        return series
    left = math.ceil((window - 1) / 2)
    right = math.floor((window - 1) / 2)
    channel_first = series.transpose(1, 2)
    smoothed = F.avg_pool1d(F.pad(channel_first, (left, right)), kernel_size=window, stride=1)
    return smoothed.transpose(1, 2)


def _pearson_loss(prediction: torch.Tensor, target: torch.Tensor, eps: float) -> torch.Tensor:
    pred_centered = prediction - prediction.mean(dim=1, keepdim=True)
    target_centered = target - target.mean(dim=1, keepdim=True)
    covariance = (pred_centered * target_centered).mean(dim=1)
    pred_variance = pred_centered.square().mean(dim=1)
    target_variance = target_centered.square().mean(dim=1)
    variance_floor = eps * eps
    valid = (pred_variance > variance_floor) & (target_variance > variance_floor)
    denominator = (
        pred_variance.clamp_min(variance_floor).sqrt()
        * target_variance.clamp_min(variance_floor).sqrt()
        + eps
    )
    correlation = torch.where(valid, covariance / denominator, torch.zeros_like(covariance))
    return (1.0 - correlation).mean()


def mss_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    model: torch.nn.Module,
    *,
    tau: float = 3.0,
    window: int = 8,
    eps: float = 1e-8,
) -> torch.Tensor:
    if prediction.ndim != 3 or prediction.shape != target.shape:
        raise ValueError(
            "MSSLoss expects matching [batch, horizon, channel] tensors; "
            f"received {tuple(prediction.shape)} and {tuple(target.shape)}"
        )

    magnitude = _stable_lse(prediction, target, tau)
    shape = _pearson_loss(
        _moving_average(prediction, window),
        _moving_average(target, window),
        eps,
    )

    parameters = _output_parameters(model)
    magnitude_gradients = torch.autograd.grad(
        magnitude, parameters, retain_graph=True, create_graph=True
    )
    shape_gradients = torch.autograd.grad(shape, parameters, retain_graph=True, create_graph=True)
    magnitude_norm = torch.cat([gradient.reshape(-1) for gradient in magnitude_gradients]).norm(2)
    shape_norm = torch.cat([gradient.reshape(-1) for gradient in shape_gradients]).norm(2)
    mean_norm = 0.5 * (magnitude_norm + shape_norm)
    magnitude_weight = (mean_norm / (magnitude_norm + eps)).detach()
    shape_weight = (mean_norm / (shape_norm + eps)).detach()
    return magnitude_weight * magnitude + shape_weight * shape


def training_loss(
    name: str,
    prediction: torch.Tensor,
    target: torch.Tensor,
    model: torch.nn.Module,
) -> torch.Tensor:
    normalized = name.lower()
    if normalized == "mse":
        return F.mse_loss(prediction, target)
    if normalized in {"mss", "mssloss"}:
        return mss_loss(prediction, target, model)
    raise ValueError(f"Unsupported loss: {name}. Choose MSE or MSSLoss.")
