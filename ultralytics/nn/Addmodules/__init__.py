from torch import import_ir_module
from .TransNeXt import *
from .iEMA import * 
from .HSFPN import *
from .RepNCSPELAN import*
from .MSBlock import*
from .LAE import *
from .DualConv import *
from .SlimNeck import *
from .DynamicDCNv3Head import *
try:
    from .WTConv import *
except Exception:
    # Optional dependency (pywt) not installed; define safe stubs to avoid NameError.
    import warnings
    import torch.nn as nn

    class C3k2_WTConv(nn.Module):
        """
        Fallback to standard C3k2 when PyWavelets is unavailable.
        This keeps training runnable but disables WTConv behavior.
        """

        def __init__(self, *args, **kwargs):
            super().__init__()
            warnings.warn(
                "WTConv requires 'pywt' (PyWavelets). Falling back to C3k2.",
                RuntimeWarning,
                stacklevel=2,
            )
            from ultralytics.nn.modules import C3k2

            self.impl = C3k2(*args, **kwargs)

        def forward(self, x):
            return self.impl(x)
