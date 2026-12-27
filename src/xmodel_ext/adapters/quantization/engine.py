"""Native x86-family quantization backend identity and compatibility checks.

PyTorch renamed the native CPU x86 backend identifier from ``x86`` to ``onednn``;
both strings designate the same x86-family backend family. Builds may expose only
``onednn`` in ``supported_engines``, and persisted metadata written by older
versions records ``"engine": "x86"``. Identity checks therefore accept the
x86-family alias set while still rejecting unrelated backends (e.g. qnnpack).
"""
from ...contracts import require

X86_CPU_ENGINES = frozenset({"x86", "onednn"})


def is_x86_quant_engine(engine):
    return isinstance(engine, str) and engine in X86_CPU_ENGINES


def require_x86_quant_engine(torch):
    engine = torch.backends.quantized.engine
    require(is_x86_quant_engine(engine), "x86 or oneDNN native quantization backend required")
    return engine
