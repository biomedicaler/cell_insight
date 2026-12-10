"""Load native and training-checkpoint weights without silent zero-match loads."""

import logging
from collections.abc import Mapping

import torch

logger = logging.getLogger(__name__)
_PREFIXES = ("module.", "_orig_mod.", "net.", "model.")


def extract_state_dict(checkpoint):
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Checkpoint must contain a state dictionary")
    for key in ("model_state_dict", "state_dict", "model"):
        if isinstance(checkpoint.get(key), Mapping):
            return extract_state_dict(checkpoint[key])
    if not checkpoint or not all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
        raise ValueError("Checkpoint contains no usable model state dictionary")
    return dict(checkpoint)


def load_model_weights(module, checkpoint, strict=False):
    """Match known wrapper prefixes, check shapes, then load; return incompatibilities.

    Partial pretrained weights are allowed with a warning. A load that matches no
    model parameters, or has incompatible tensor shapes, always fails.
    """
    state = extract_state_dict(checkpoint)
    expected = module.state_dict()
    candidates = [state]
    # Strip only uniform wrapper prefixes; never rewrite arbitrary internal keys.
    current = state
    while current:
        prefix = next((p for p in _PREFIXES if all(k.startswith(p) for k in current)), None)
        if prefix is None:
            break
        current = {k[len(prefix):]: v for k, v in current.items()}
        candidates.append(current)
    target_keys = list(expected)
    target_prefix = ""
    while target_keys:
        prefix = next((p for p in _PREFIXES if all(k.startswith(p) for k in target_keys)), None)
        if prefix is None:
            break
        target_prefix += prefix
        candidates.extend({target_prefix + k: v for k, v in candidate.items()}
                          for candidate in list(candidates) if not any(k.startswith(target_prefix) for k in candidate))
        target_keys = [k[len(prefix):] for k in target_keys]
    state = max(candidates, key=lambda candidate: len(expected.keys() & candidate.keys()))
    matched = expected.keys() & state.keys()
    parameter_names = dict(module.named_parameters()).keys()
    if not matched or (parameter_names and not (matched & parameter_names)):
        raise RuntimeError("Checkpoint matched no model parameters; check architecture and key prefixes")
    mismatched = [k for k in matched if expected[k].shape != state[k].shape]
    if mismatched:
        raise RuntimeError(f"Checkpoint tensor shape mismatch: {mismatched[:10]}")
    missing = expected.keys() - state.keys()
    unexpected = state.keys() - expected.keys()
    if strict and (missing or unexpected):
        raise RuntimeError(f"Checkpoint keys mismatch: missing={sorted(missing)[:10]}, unexpected={sorted(unexpected)[:10]}")
    result = module.load_state_dict(state, strict=strict)
    if missing or unexpected:
        logger.warning("Partial weight load: matched=%d, missing=%s, unexpected=%s",
                       len(matched), sorted(missing)[:10], sorted(unexpected)[:10])
    return result
