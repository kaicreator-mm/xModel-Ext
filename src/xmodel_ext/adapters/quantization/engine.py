"""Native x86-family quantization backend identity and compatibility checks."""
from ...contracts import require

X86_CPU_ENGINES = frozenset({"x86", "onednn"})


def require_x86_quant_engine(torch):
    engine = torch.backends.quantized.engine
    require(engine in X86_CPU_ENGINES, "x86 or oneDNN native quantization backend required")
    return engine
