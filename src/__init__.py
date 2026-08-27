"""Citation-graph paper classification and template multi-hop QA."""

import functools
import os

# ogb imports `outdated`, which otherwise hits PyPI on every process start
os.environ.setdefault("OUTDATED_IGNORE", "1")

# OGB's processed-graph torch.load predates PyTorch 2.6 (weights_only=True default)
import torch

if not getattr(torch.load, "_ogb_compat", False):
    _orig_torch_load = torch.load

    @functools.wraps(_orig_torch_load)
    def _compat_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_torch_load(*args, **kwargs)

    _compat_load._ogb_compat = True
    torch.load = _compat_load
