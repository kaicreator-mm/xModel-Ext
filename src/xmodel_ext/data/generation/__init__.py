"""Local generation adapter; actual runtime admission is owned by the application service."""
from dataclasses import dataclass
from time import perf_counter
from typing import Callable
from ...contracts import (ModelRef, ProviderModelRef, model_subject_digest, SelectionReceipt, TeacherQualificationReceipt,
                          GeneratedDataset, digest, record_identity, require, canonical, loads)
from ...contracts.identity import sha256
from ..inventory import DataView


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    model: ModelRef | ProviderModelRef
    route_digest: str
    row_id: str
    prompt: str
    max_new_tokens: int = 32

    def __post_init__(self):
        require(isinstance(self.model, (ModelRef,ProviderModelRef)), "model reference required")
        sha256(self.route_digest)
        require(isinstance(self.row_id,str) and bool(self.row_id.strip()), "row id required")
        require(isinstance(self.prompt,str) and bool(self.prompt.strip()), "prompt required")
        require(type(self.max_new_tokens) is int and 1 <= self.max_new_tokens <= 4096, "invalid generation limit")

    @property
    def identity(self):
        return digest({"model":record_identity(self.model),"route":self.route_digest,
                       "id":self.row_id,"prompt":self.prompt,"max_new_tokens":self.max_new_tokens,
                       "decoding":"greedy"})


class TransformersAdapter:
    """Consume an already loaded, service-authorized local model/tokenizer.

    No from_pretrained, download, remote code, model discovery or resource admission here.
    The service binds the declared identity to the loaded objects.
    """
    def __init__(self, model, tokenizer, identity: ModelRef, route_digest: str):
        require(isinstance(identity, ModelRef), "model reference required")
        sha256(route_digest)
        self.model, self.tokenizer = model, tokenizer
        self.identity, self.route_digest = identity, route_digest

    def effective_request_digest(self,request:GenerationRequest):
        require(isinstance(request,GenerationRequest) and request.model==self.identity and
                request.route_digest==self.route_digest,"generation route/model mismatch")
        return request.identity

    def generate(self, request: GenerationRequest):
        request_digest=self.effective_request_digest(request)
        import torch
        start=perf_counter()
        try:
            inputs=self.tokenizer(request.prompt,return_tensors="pt")
            device=next(self.model.parameters()).device
            # This initial qualified route is CPU only; X01 owns selected-model GPU qualification.
            require(device.type=="cpu", "GPU route not qualified")
            inputs={k:v.to(device) for k,v in inputs.items()}
            width=int(inputs["input_ids"].shape[-1])
            self.model.eval()
            with torch.inference_mode():
                output=self.model.generate(**inputs,max_new_tokens=request.max_new_tokens,
                                           do_sample=False,return_dict_in_generate=True)
            sequence=output.sequences[0]
            is_encoder_decoder=bool(getattr(self.model.config,"is_encoder_decoder",False))
            if is_encoder_decoder:
                # Encoder-decoder outputs include the decoder start token.
                ids=sequence[1:].tolist()
            else:
                ids=sequence[width:].tolist()
            eos=getattr(self.model.generation_config,"eos_token_id",None)
            if eos is None:eos=getattr(self.tokenizer,"eos_token_id",None)
            eos_ids=set(eos if isinstance(eos,(list,tuple)) else [] if eos is None else [eos])
            stop="COMPLETE" if ids and ids[-1] in eos_ids else "LENGTH" if len(ids)>=request.max_new_tokens else "UNKNOWN"
            text=self.tokenizer.decode(ids,skip_special_tokens=True)
            if stop=="COMPLETE" and not text.strip():stop="FAILED"
            return {"id":request.row_id,"request_digest":request_digest,"status":stop,"text":text,"generated_tokens":len(ids),
                    "latency_ms":(perf_counter()-start)*1000,"peak_vram_bytes":None}
        except (RuntimeError,ValueError,TypeError,IndexError,StopIteration) as exc:
            return {"id":request.row_id,"request_digest":request_digest,"status":"FAILED","text":"","generated_tokens":0,
                    "latency_ms":(perf_counter()-start)*1000,"error":type(exc).__name__,
                    "peak_vram_bytes":None}


class GenerationCache:
    """In-memory cache keyed by exact request identity. No silent cross-route reuse."""
    def __init__(self):
        self._entries:dict[str,str]={}

    def run(self, request: GenerationRequest, infer: Callable):
        key=request.identity
        if key in self._entries:
            return loads(self._entries[key])
        result=infer(request)
        require(type(result) is dict and result.get("id")==request.row_id and
                result.get("status") in {"COMPLETE","LENGTH","FAILED","CANCELLED","BLOCKED","UNKNOWN"}
                and isinstance(result.get("text"),str), "invalid inference receipt")
        if result["status"]=="COMPLETE" and result["text"].strip():
            self._entries[key]=canonical(result).decode()
        return loads(canonical(result).decode())


def teacher_responses(prompts: DataView, teacher: ModelRef, qualification: TeacherQualificationReceipt,
                      selection: SelectionReceipt, *, teacher_route_digest: str, student_route_digest: str,
                      infer: Callable, render_prompt: Callable,
                      max_new_tokens: int, cache: GenerationCache|None=None):
    """Generate from FIT-only prompts; preserve all rows and incomplete reasons.

    The service authenticates the selected route and qualification, and binds the
    prompt renderer version into the exact route digest. No data admission here.
    """
    require(isinstance(prompts,DataView) and prompts.manifest.view=="FIT_PROMPTS_ONLY","FIT prompt view required")
    require(isinstance(teacher,(ModelRef,ProviderModelRef)) and teacher.role=="teacher","teacher required")
    require(isinstance(qualification,TeacherQualificationReceipt),"qualification required")
    qualification.require_for(selection)
    require(selection.namespace==prompts.manifest.namespace and
            model_subject_digest(teacher)==selection.teacher_digest,"teacher/namespace mismatch")
    sha256(teacher_route_digest);sha256(student_route_digest)
    require(selection.route_digest==digest({"teacher":teacher_route_digest,"student":student_route_digest}),
            "selected route mismatch")
    rows=prompts.rows
    require(len({r["id"] for r in rows})==len(rows),"duplicate prompt ids")
    cache=cache if cache is not None else GenerationCache()
    raw=[]
    for row in rows:
        req=GenerationRequest(teacher,teacher_route_digest,row["id"],render_prompt(row),max_new_tokens)
        item=cache.run(req,infer)
        # D01 accepts COMPLETE/FAILED/etc; LENGTH is never promoted to complete.
        status=item["status"]
        entry={"id":row["id"],"status":"FAILED" if status=="LENGTH" else status,
               "text":item["text"],"finish_reason":status,"inference_digest":digest(item)}
        if isinstance(teacher,ProviderModelRef):entry["provider_evidence"]=item
        raw.append(entry)
    receipt=GeneratedDataset(prompts.manifest.namespace,prompts.manifest.manifest_digest,
                             model_subject_digest(teacher),record_identity(qualification),digest(raw))
    return receipt,raw


_STUDIO_EXPORTS = frozenset({
    "GenerationTemplate", "GenerationStudio", "OfflineTeacherAdapter",
    "build_generation_template", "generation_template_from_draft",
    "deepseek_teacher_config", "offline_teacher_config", "teacher_spec_for",
})


def __getattr__(name):
    # Lazy re-export avoids a circular import (teacher -> data.generation.GenerationRequest).
    if name in _STUDIO_EXPORTS:
        from . import studio
        return getattr(studio, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
