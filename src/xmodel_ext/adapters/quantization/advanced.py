"""ST04.4 advanced quantization extension catalog and native QAT witness."""
from importlib.metadata import version,PackageNotFoundError
from ...contracts import digest,require
from ...contracts.method_pool import METHODS
from .backends import backend_matrix
from .engine import require_x86_quant_engine

CONTRACTS={"autoround":"FIT_CALIBRATION_AND_NATIVE_ROUNDING_OPTIMIZER",
           "smoothquant":"FIT_ACTIVATION_SCALES_AND_NATIVE_BACKEND",
           "qat":"FIT_SUPERVISION_AND_FAKE_QUANT_TRAINING",
           "kv_quant":"RUNTIME_CACHE_LAYOUT_AND_GENERATION_METRICS",
           "lowbit_2_3":"NATIVE_PACKING_AND_FULL_RUNTIME_WITNESS"}

def extension_catalog():
    matrix=backend_matrix()
    try:autoround=version("auto-round")
    except PackageNotFoundError:autoround=None
    rows=[]
    for name,contract in CONTRACTS.items():
        rows.append({"method":METHODS[name].public(),"required_contract":contract,
                     "implementation":"NATIVE_LINEAR_PROBE" if name=="qat" else "CANDIDATE_ONLY",
                     "runnable":False})
    body={"scope":"ADVANCED_QUANTIZATION_CATALOG","methods":rows,"backend":matrix,
          "auto_round_version":autoround,"training_authorized":False}
    return {**body,"catalog_digest":digest(body)}

def probe_qat_cpu():
    """Actual native fake-quant training and INT8 conversion of a tiny Linear.
    Not a language model, not model-level QAT qualification.
    """
    import torch
    from torch.ao.quantization import QuantStub,DeQuantStub,get_default_qat_qconfig,prepare_qat,convert
    engine = require_x86_quant_engine(torch)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model=torch.nn.Sequential(QuantStub(),torch.nn.Linear(32,16),DeQuantStub()).train()
        model.qconfig=get_default_qat_qconfig(engine)
        q=prepare_qat(model,inplace=False)
        x=torch.randn(4,32);target=torch.randn(4,16)
        p=q[1].weight
        before=p.detach().clone()
        opt=torch.optim.AdamW(q.parameters(),lr=0.01)
        losses=[]
        for _ in range(2):
            opt.zero_grad()
            y=q(x);loss=torch.nn.functional.mse_loss(y,target)
            require(torch.isfinite(loss).item(),"nonfinite QAT")
            loss.backward()
            require(p.grad is not None and torch.isfinite(p.grad).all().item(),"QAT gradient missing")
            opt.step();losses.append(float(loss.detach()))
        require(not torch.equal(before,p),"no weight update")
        require(bool(q[1].weight_fake_quant.fake_quant_enabled.item()),"fake quant disabled")
        scale=q[1].weight_fake_quant.scale.detach()
        require(torch.isfinite(scale).all().item() and (scale>0).all().item(),"invalid observed scale")
        q.eval()
        with torch.inference_mode():
            simulated=q(x)
        packed=convert(q,inplace=False).eval()
        with torch.inference_mode():
            output=packed(x)
        w=packed[1].weight()
        require(w.dtype==torch.qint8 and torch.isfinite(output).all().item(),"native INT8 conversion failed")
        return {"scope":"NATIVE_LINEAR_QAT_CPU","engine":engine,"actual_steps":2,"losses":losses,
                "observed_weight_scales":scale.numel(),"float_weight_payload_bytes":p.numel()*4,
                "int8_weight_payload_bytes":w.numel(),"mean_abs_error_to_fake_quant":float((simulated-output).abs().mean()),
                "output_shape":list(output.shape),"native_model_qat_qualified":False}
