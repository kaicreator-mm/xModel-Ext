"""ST04.1 backend and format capability inventory; native CPU representative probes."""
from importlib.metadata import version,PackageNotFoundError
from pathlib import Path
import shutil
from ...contracts import digest,require

def backend_matrix(*,compute_capability=None):
    import torch
    packages={}
    for name in ("bitsandbytes","llmcompressor","nvidia-modelopt","torchao","gguf","autoawq","auto-gptq"):
        try:packages[name]=version(name)
        except PackageNotFoundError:packages[name]=None
    return {"scope":"BACKEND_METADATA_ONLY","packages":packages,
      "cpu_engines":list(torch.backends.quantized.supported_engines),
      "cpu_engine":torch.backends.quantized.engine,"compute_capability":compute_capability,
      "formats":[{"format":"safetensors","bits":[32,16,8,4],"note":"container; packing metadata and backend required"},
                 {"format":"GGUF","bits":[8,4],"note":"GGML block encoding; separate inference runtime required"},
                 {"format":"packed_int8","bits":[8],"note":"backend-specific PyTorch packed state; not GGUF"}],
      "llama_quantize":shutil.which("llama-quantize"),"llama_cli":shutil.which("llama-cli"),
      "gpu_quantization":"UNVERIFIED","runnable":False}

def probe_cpu_int8():
    import torch
    from torch.ao.quantization import quantize_dynamic
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model=torch.nn.Sequential(torch.nn.Linear(32,16)).eval()
        data=torch.randn(2,32)
        quant=quantize_dynamic(model,{torch.nn.Linear},dtype=torch.qint8)
        with torch.inference_mode():
            a,b=model(data),quant(data)
        w=quant[0].weight()
        require(w.dtype==torch.qint8 and w.is_quantized and torch.isfinite(b).all().item(),"native int8 failed")
        return {"scope":"NATIVE_CPU_LINEAR_INT8","engine":torch.backends.quantized.engine,
                "weight_dtype":str(w.dtype),"float_weight_bytes":model[0].weight.numel()*4,
                "packed_weight_payload_bytes":w.numel(),"shape":list(b.shape),
                "mean_abs_error":float((a-b).abs().mean()),"model_runtime_qualified":False}

def probe_gguf(path):
    import numpy as np
    import gguf
    path=Path(path)
    require(not path.exists(),"existing GGUF output")
    weights=np.linspace(-1,1,64,dtype=np.float32).reshape(2,32)
    types={"q8":gguf.GGMLQuantizationType.Q8_0,"q4":gguf.GGMLQuantizationType.Q4_0}
    writer=gguf.GGUFWriter(str(path),"fixture")
    expected={}
    for name,typ in types.items():
        encoded=gguf.quantize(weights,typ)
        writer.add_tensor(name,encoded,raw_dtype=typ)
        expected[name]=encoded.nbytes
    writer.write_header_to_file();writer.write_kv_data_to_file();writer.write_tensors_to_file();writer.close()
    reader=gguf.GGUFReader(str(path))
    rows=[]
    for t in reader.tensors:
        decoded=gguf.dequantize(t.data,t.tensor_type)
        require(decoded.shape==weights.shape and np.isfinite(decoded).all(),"GGUF decode failed")
        require(t.data.nbytes==expected[t.name],"packed payload mismatch")
        rows.append({"tensor":t.name,"type":t.tensor_type.name,"bytes":t.data.nbytes,
                     "mean_abs_error":float(np.abs(decoded-weights).mean())})
    require({r["tensor"] for r in rows}==set(types),"GGUF tensor set mismatch")
    return {"scope":"GGUF_NATIVE_PACK_READ_DEQUANTIZE","tensors":rows,"file_bytes":path.stat().st_size,
            "inference_runtime_qualified":False}
