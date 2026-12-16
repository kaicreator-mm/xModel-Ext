import unittest
from dataclasses import replace
from xmodel_ext.contracts import ModelRef,digest,loads,canonical
from xmodel_ext.data.generation import GenerationRequest,TransformersAdapter
from xmodel_ext.data.generation.deepseek import DeepSeekAdapter,VERSION
from xmodel_ext.teacher import TeacherSpec,TeacherTaskRequest,normalize_result,validate_binding,invoke_provider
H="a"*64
def request(provider,version,project="p",capability="text_generation",caps=("text_generation",)):
    spec=TeacherSpec(provider.identity,provider.route_digest,version,caps)
    return TeacherTaskRequest(project,"engineering_fixture",H,"FIT","response","v1","p1",H,
                              capability,spec,GenerationRequest(spec.identity,spec.route_digest,"r","hello",4))
def reply(key,body,timeout):
    return {"model":body["model"],"id":"fixture-1","system_fingerprint":"fixture-fp",
            "choices":[{"message":{"role":"assistant","content":"world"},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}
class TeacherTests(unittest.TestCase):
    def test_provider_independent_task_and_identity(self):
        from test_physical_ptq import fixture
        remote=DeepSeekAdapter(api_key="test-not-real",allow_remote=True,send=reply)
        m,t=fixture();local=TransformersAdapter(m,t,ModelRef("local",H,H,"teacher"),"b"*64)
        ids=[]
        for provider,version in ((remote,VERSION),(local,"local-transformers-v1")):
            req=request(provider,version);ids.append(req.identity)
            self.assertIs(validate_binding(req.teacher,provider),provider)
            inv=invoke_provider(req,H,provider);raw=loads(inv.raw_json)
            result=normalize_result(req,H,inv,validate_output=lambda text:{"answer":text})
            self.assertEqual(result.request_id,req.identity)
            self.assertEqual(result.status,raw["status"])
            self.assertNotEqual(req.identity,replace(req,project="q").identity)
            self.assertNotEqual(req.identity,replace(req,prompt_version="p2").identity)
            self.assertNotEqual(req.identity,replace(req,output_schema_digest="b"*64).identity)
            if provider is remote:
                self.assertEqual(result.output,{"answer":"world"})
                self.assertEqual(loads(result.provider_evidence_json)["version_evidence"],"FINGERPRINT_OBSERVED")
        self.assertNotEqual(*ids)
        with self.assertRaises(ValueError):validate_binding(request(remote,VERSION).teacher,local)
        with self.assertRaises(ValueError):request(remote,VERSION,capability="token_logits")
        with self.assertRaises(ValueError):replace(request(remote,VERSION),source_role="RETENTION")
    def test_ambiguous_transport_and_bad_output(self):
        def lost(*args):raise TimeoutError()
        p=DeepSeekAdapter(api_key="test-not-real",allow_remote=True,send=lost)
        req=request(p,VERSION);inv=invoke_provider(req,H,p);raw=loads(inv.raw_json)
        self.assertEqual(raw["status"],"FAILED")
        r=normalize_result(req,H,inv,validate_output=lambda s:s)
        self.assertEqual(r.status,"UNKNOWN");self.assertIsNone(r.output)
        p=DeepSeekAdapter(api_key="test-not-real",allow_remote=True,send=reply)
        req=request(p,VERSION,capability="structured_generation",caps=("structured_generation","text_generation"))
        inv=invoke_provider(req,H,p);raw=loads(inv.raw_json)
        def altered(**kw):return replace(inv,raw_json=canonical({**raw,**kw}).decode())
        self.assertEqual(normalize_result(req,H,inv,validate_output=loads).status,"FAILED")
        with self.assertRaises(ValueError):normalize_result(req,H,altered(requested_model="wrong"),validate_output=str)
        with self.assertRaises(ValueError):normalize_result(req,H,altered(returned_model="wrong"),validate_output=str)
        self.assertEqual(normalize_result(req,H,altered(generated_tokens=5),validate_output=str).status,"FAILED")
        r=normalize_result(req,H,altered(system_fingerprint=None,version_evidence="ALIAS_ONLY_VERSION_UNVERIFIED"),validate_output=str)
        self.assertEqual(loads(r.provider_evidence_json)["version_evidence"],"ALIAS_ONLY_VERSION_UNVERIFIED")
        blocked=invoke_provider(req,H,DeepSeekAdapter())
        self.assertEqual(normalize_result(req,H,blocked,validate_output=str).status,"BLOCKED")

    def test_stale_response_and_attempt_binding(self):
        p=DeepSeekAdapter(api_key="fixture-not-real",allow_remote=True,send=reply)
        req=request(p,VERSION);inv=invoke_provider(req,H,p)
        other=replace(req,generation=replace(req.generation,prompt="different prompt"))
        controls=replace(req,generation=replace(req.generation,max_new_tokens=5))
        for r in (other,controls,replace(req,project="different")):
            with self.assertRaises(ValueError):normalize_result(r,H,inv,validate_output=str)
        with self.assertRaises(ValueError):normalize_result(req,"b"*64,inv,validate_output=str)
        with self.assertRaises(ValueError):normalize_result(req,H,loads(inv.raw_json),validate_output=str)
        raw=loads(inv.raw_json)
        # Trusted adapter returning stale/missing request evidence cannot be bound.
        class Stale:
            identity=p.identity;route_digest=p.route_digest
            def effective_request_digest(self,r):return p.effective_request_digest(r)
            def generate(self,r):return raw
        with self.assertRaises(ValueError):invoke_provider(other,H,Stale())
        with self.assertRaises(ValueError):invoke_provider(controls,H,Stale())
        raw.pop("request_digest")
        with self.assertRaises(ValueError):invoke_provider(req,H,Stale())
        raw["request_digest"]="b"*64
        with self.assertRaises(ValueError):invoke_provider(req,H,Stale())
