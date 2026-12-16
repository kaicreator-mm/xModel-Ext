import unittest
from dataclasses import replace
from xmodel_ext.contracts import ModelRef,digest,loads
from xmodel_ext.data.generation import GenerationRequest,TransformersAdapter
from xmodel_ext.data.generation.deepseek import DeepSeekAdapter,VERSION
from xmodel_ext.teacher import TeacherSpec,TeacherTaskRequest,normalize_result,validate_binding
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
            raw=provider.generate(req.generation)
            result=normalize_result(req,H,raw,validate_output=lambda text:{"answer":text})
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
        req=request(p,VERSION);raw=p.generate(req.generation)
        self.assertEqual(raw["status"],"FAILED")
        r=normalize_result(req,H,raw,validate_output=lambda s:s)
        self.assertEqual(r.status,"UNKNOWN");self.assertIsNone(r.output)
        p=DeepSeekAdapter(api_key="test-not-real",allow_remote=True,send=reply)
        req=request(p,VERSION,capability="structured_generation",caps=("structured_generation","text_generation"))
        raw=p.generate(req.generation)
        self.assertEqual(normalize_result(req,H,raw,validate_output=loads).status,"FAILED")
        with self.assertRaises(ValueError):normalize_result(req,H,{**raw,"requested_model":"wrong"},validate_output=str)
        with self.assertRaises(ValueError):normalize_result(req,H,{**raw,"returned_model":"wrong"},validate_output=str)
        self.assertEqual(normalize_result(req,H,{**raw,"generated_tokens":5},validate_output=str).status,"FAILED")
        r=normalize_result(req,H,{**raw,"system_fingerprint":None,"version_evidence":"ALIAS_ONLY_VERSION_UNVERIFIED"},validate_output=str)
        self.assertEqual(loads(r.provider_evidence_json)["version_evidence"],"ALIAS_ONLY_VERSION_UNVERIFIED")
        blocked=DeepSeekAdapter().generate(req.generation)
        self.assertEqual(normalize_result(req,H,blocked,validate_output=str).status,"BLOCKED")
