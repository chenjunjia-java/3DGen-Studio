import sys
import warnings
from bisect import bisect_right
from typing import Dict, Literal, Tuple

import torch
import torch.nn as nn
from torch.optim import lr_scheduler

import threestudio


def select_guidance_loss(
    loss_dict: Dict[str, torch.Tensor],
    guidance_type: Literal["sds", "vsd"] | None = None,
) -> Tuple[torch.Tensor, str]:
    """Select the primary guidance loss based on available keys and guidance type.

    Selection priority (AC1, AC3):
        1. If ``loss_vsd`` exists in ``loss_dict`` → use ``loss_vsd`` (VSD mode)
        2. Else if ``loss_sds`` exists in ``loss_dict`` → use ``loss_sds`` (SDS mode)
        3. Otherwise raise ``RuntimeError``

    This guarantees mutual exclusivity between SDS and VSD within the same
    training step, as defined in AC1.

    Args:
        loss_dict: Dictionary of losses returned by a guidance ``forward()`` call.
            May contain ``loss_sds`` and/or ``loss_vsd``.
        guidance_type: Optional hint from the guidance configuration
            (``"sds"`` or ``"vsd"``). When supplied, a warning is emitted if the
            selected loss type does not match ``guidance_type``.

    Returns:
        A 2-tuple of ``(selected_loss_tensor, loss_type_str)`` where
        ``loss_type_str`` is either ``"vsd"`` or ``"sds"``.

    Raises:
        RuntimeError: When neither ``loss_vsd`` nor ``loss_sds`` is present in
            ``loss_dict``.

    Extension note (AC3):
        To add a new guidance loss (e.g. ``loss_refine``), insert a new
        branch *before* the SDS fallback. The calling sites in the training
        loop (``dynamic123.py``) do not need any changes.
    """
    if "loss_vsd" in loss_dict:
        loss_type = "vsd"
        selected_loss = loss_dict["loss_vsd"]
    elif "loss_sds" in loss_dict:
        loss_type = "sds"
        selected_loss = loss_dict["loss_sds"]
    else:
        available = list(loss_dict.keys())
        raise RuntimeError(
            f"Guidance output contains none of the expected loss keys "
            f"('loss_vsd' or 'loss_sds'). Available keys: {available}"
        )

    if guidance_type is not None and guidance_type != loss_type:
        warnings.warn(
            f"Guidance type hint is '{guidance_type}' but selected loss type "
            f"is '{loss_type}'. This may indicate a misconfiguration.",
            UserWarning,
            stacklevel=4,
        )

    return selected_loss, loss_type


def get_scheduler(name):
    if hasattr(lr_scheduler, name):
        return getattr(lr_scheduler, name)
    else:
        raise NotImplementedError


def getattr_recursive(m, attr):
    for name in attr.split("."):
        m = getattr(m, name)
    return m


def get_parameters(model, name):
    module = getattr_recursive(model, name)
    if isinstance(module, nn.Module):
        return module.parameters()
    elif isinstance(module, nn.Parameter):
        return module
    return []


def parse_optimizer(config, model):
    if hasattr(config, "params"):
        params = [
            {"params": get_parameters(model, name), "name": name, **args}
            for name, args in config.params.items()
        ]
        threestudio.debug(f"Specify optimizer params: {config.params}")
    else:
        params = model.parameters()
    if config.name in ["FusedAdam"]:
        import apex

        optim = getattr(apex.optimizers, config.name)(params, **config.args)
    elif config.name in ["Adan"]:
        from threestudio.systems import optimizers

        optim = getattr(optimizers, config.name)(params, **config.args)
    else:
        optim = getattr(torch.optim, config.name)(params, **config.args)
    return optim


def parse_scheduler_to_instance(config, optimizer):
    if config.name == "ChainedScheduler":
        schedulers = [
            parse_scheduler_to_instance(conf, optimizer) for conf in config.schedulers
        ]
        scheduler = lr_scheduler.ChainedScheduler(schedulers)
    elif config.name == "Sequential":
        schedulers = [
            parse_scheduler_to_instance(conf, optimizer) for conf in config.schedulers
        ]
        scheduler = lr_scheduler.SequentialLR(
            optimizer, schedulers, milestones=config.milestones
        )
    else:
        scheduler = getattr(lr_scheduler, config.name)(optimizer, **config.args)
    return scheduler


def parse_scheduler(config, optimizer):
    interval = config.get("interval", "epoch")
    assert interval in ["epoch", "step"]
    if config.name == "SequentialLR":
        scheduler = {
            "scheduler": lr_scheduler.SequentialLR(
                optimizer,
                [
                    parse_scheduler(conf, optimizer)["scheduler"]
                    for conf in config.schedulers
                ],
                milestones=config.milestones,
            ),
            "interval": interval,
        }
    elif config.name == "ChainedScheduler":
        scheduler = {
            "scheduler": lr_scheduler.ChainedScheduler(
                [
                    parse_scheduler(conf, optimizer)["scheduler"]
                    for conf in config.schedulers
                ]
            ),
            "interval": interval,
        }
    else:
        scheduler = {
            "scheduler": get_scheduler(config.name)(optimizer, **config.args),
            "interval": interval,
        }
    return scheduler
