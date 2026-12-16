import json,unittest
from dataclasses import replace
from urllib.error import HTTPError,URLError
from unittest.mock import patch,Mock,MagicMock
from xmodel_ext.contracts import *
from xmodel_ext.data.generation import GenerationRequest,teacher_responses
from xmodel_ext.data.generation.deepseek import DeepSeekAdapter,teacher_ref,DEFAULT_MODEL,_send,ENDPOINT
from xmodel_ext.data.inventory import DataView,fit_prompts
from xmodel_ext.evaluation.directional import protocol_for,score
from xmodel_ext.models.selection import Candidate,PairPolicy,assess_pairs

H="a"*64
S="b"*64
KEY="test-only-not-a-real-key"

def response(model=DEFAULT_MODEL,finish="stop",text="translation",fingerprint="fp-test"):
    return {"id":"test-response","model":model,"system_fingerprint":fingerprint,
            "choices":[{"finish_reason":finish,"message":{"role":"assistant","content":text}}],
            "usage":{"prompt_tokens":12,"completion_tokens":2,"total_tokens":14}}

class DeepSeekTests(unittest.TestCase):
    def adapter(self,send=None,**kw):
        return DeepSeekAdapter(api_key=KEY,allow_remote=True,send=send or (lambda *a:response()),**kw)
    def req(self,a):
        return GenerationRequest(a.identity,a.route_digest,"row","Translate only",8)
    def test_default_request_and_evidence(self):
        seen=[]
        a=self.adapter(lambda key,body,timeout:(seen.append((key,body,timeout)) or response()))
        r=a.generate(self.req(a))
        self.assertEqual(a.identity.model_id,"deepseek-flash")
        self.assertEqual(r["status"],"COMPLETE")
        self.assertEqual(r["generated_tokens"],2)
        self.assertEqual(r["version_evidence"],"FINGERPRINT_OBSERVED")
        self.assertEqual(r["provider_subject_digest"],model_subject_digest(a.identity))
        self.assertFalse(hasattr(a.identity,"content_digest"))
        self.assertFalse(hasattr(a.identity,"tokenizer_digest"))
        self.assertNotIn(KEY,json.dumps(r))
        self.assertEqual(seen[0][1],{"model":"deepseek-flash","messages":[{"role":"user","content":"Translate only"}],
            "thinking":{"type":"disabled"},"temperature":0,"max_tokens":8,"stream":False})
    def test_no_implicit_remote_call(self):
        f=Mock(side_effect=AssertionError("must not call"))
        a=DeepSeekAdapter(api_key=KEY,send=f)
        self.assertEqual(a.generate(self.req(a))["error"],"REMOTE_CALL_NOT_ALLOWED")
        a=DeepSeekAdapter(allow_remote=True,send=f)
        self.assertEqual(a.generate(self.req(a))["error"],"MISSING_CREDENTIAL")
        f.assert_not_called()
    def test_explicit_pro_and_model_drift(self):
        pro=teacher_ref("deepseek-v4-pro")
        a=self.adapter(lambda *a:response(model=pro.model_id),identity=pro)
        self.assertEqual(a.generate(self.req(a))["status"],"COMPLETE")
        self.assertNotEqual(a.route_digest,self.adapter().route_digest)
        b=self.adapter(lambda *a:response(model=pro.model_id))
        self.assertEqual(b.generate(self.req(b))["error"],"PROVIDER_IDENTITY_DRIFT")
        c=self.adapter(identity=teacher_ref(expected_fingerprint="different"))
        self.assertEqual(c.generate(self.req(c))["error"],"PROVIDER_IDENTITY_DRIFT")
        with self.assertRaises(ValueError):a.generate(self.req(b))
    def test_finish_and_missing_version(self):
        for finish,status in [("stop","COMPLETE"),("length","LENGTH"),("content_filter","BLOCKED"),("tool_calls","UNKNOWN")]:
            a=self.adapter(lambda *a:response(finish=finish,fingerprint=None))
            r=a.generate(self.req(a))
            self.assertEqual(r["status"],status)
            self.assertEqual(r["version_evidence"],"ALIAS_ONLY_VERSION_UNVERIFIED")
        a=self.adapter(lambda *a:response(text=" "))
        self.assertEqual(a.generate(self.req(a))["status"],"FAILED")
        def reasoning(*a):
            r=response();r["choices"][0]["message"]["reasoning_content"]="private reasoning";return r
        a=self.adapter(reasoning)
        r=a.generate(self.req(a))
        self.assertEqual(r["status"],"FAILED");self.assertNotIn("private reasoning",json.dumps(r))
    def test_errors_no_retry_or_secret(self):
        for exc,error in [(HTTPError(ENDPOINT,429,KEY,{},None),"HTTP_429"),(URLError(KEY),"TRANSPORT_ERROR"),(ValueError(KEY),"INVALID_PROVIDER_RESPONSE")]:
            f=Mock(side_effect=exc);a=self.adapter(f)
            r=a.generate(self.req(a))
            self.assertEqual(r["error"],error);self.assertNotIn(KEY,json.dumps(r))
            self.assertEqual(f.call_count,1)
    def test_real_http_request_shape_without_network(self):
        response_obj=Mock()
        response_obj.read.return_value=canonical(response())
        opener=MagicMock();opener.open.return_value.__enter__.return_value=response_obj
        with patch("xmodel_ext.data.generation.deepseek.build_opener",return_value=opener):
            self.assertEqual(_send(KEY,{"model":DEFAULT_MODEL},10)["id"],"test-response")
            req=opener.open.call_args.args[0]
            self.assertEqual(req.full_url,ENDPOINT)
            self.assertEqual(req.get_method(),"POST")
            self.assertEqual(req.get_header("Authorization"),"Bearer "+KEY)
            self.assertEqual(json.loads(req.data),{"model":DEFAULT_MODEL})
    def test_fit_teacher_evidence_and_recipe_binding(self):
        a=self.adapter()
        fit=DataView.create("engineering_fixture","FIT","FIT_SOURCE_MANIFEST",H,[
            {"id":"1","group":"g","role":"FIT","direction":"zh-my","source":"prompt only","target":"REFERENCE","origin":"fixture"}])
        dev=DatasetManifest(H,"DEV_SELECTION","DEV_SELECTION_EVAL_ONLY","engineering_fixture")
        proto=EvaluationProtocol(H,"DEV_SELECTION")
        selected=SelectionReceipt("engineering_fixture",model_subject_digest(a.identity),S,H,
                                  digest({"teacher":a.route_digest,"student":H}),H)
        q=TeacherQualificationReceipt(selected,H,True)
        receipt,rows=teacher_responses(fit_prompts(fit),a.identity,q,selected,teacher_route_digest=a.route_digest,
              student_route_digest=H,infer=a.generate,render_prompt=lambda row:row["source"],max_new_tokens=8)
        self.assertEqual(receipt.teacher_digest,model_subject_digest(a.identity))
        self.assertEqual(rows[0]["provider_evidence"]["response_id"],"test-response")
        self.assertEqual(receipt.artifact_digest,digest(rows))
        self.assertNotIn("REFERENCE",json.dumps(rows))
        raw=json.loads(teacher_assisted_lora().canonical_json)
        raw["inputs"]["teacher"]["type"]="ProviderModelRef"
        recipe=RecipeDefinition.from_json(json.dumps(raw))
        inputs={"teacher":a.identity,"student":ModelRef("student",S,H,"student"),"fit":fit.manifest,"dev":dev,
                "evaluation_protocol":proto,"selection":selected}
        plan=recipe.build_plan("p","engineering_fixture",inputs,{stage["capability"]:"1" for stage in json.loads(recipe.canonical_json)["stages"]},{"max_steps":4,"max_new_tokens":8})
        self.assertEqual(len(plan.identity),64)
        inputs["selection"]=replace(selected,teacher_digest=H)
        with self.assertRaises(ValueError):recipe.build_plan("p","engineering_fixture",inputs,{stage["capability"]:"1" for stage in json.loads(recipe.canonical_json)["stages"]},{"max_steps":4,"max_new_tokens":8})
        raw["inputs"]["student"]["type"]="ProviderModelRef"
        with self.assertRaises(ValueError):RecipeDefinition.from_json(json.dumps(raw))
    def test_mixed_candidate_subject(self):
        a=self.adapter()
        dev=DataView.create("engineering_fixture","DEV_SELECTION","DEV_SELECTION_EVAL_ONLY",H,[
          dict(id="1",group="g",role="DEV_SELECTION",direction="zh-my",source="x",target="translation"),
          dict(id="2",group="g",role="DEV_SELECTION",direction="my-zh",source="y",target="translation")])
        protocol=protocol_for("DEV_SELECTION",{"test":"controlled response"})
        outputs=[a.generate(GenerationRequest(a.identity,a.route_digest,r["id"],r["source"],8)) for r in dev.rows]
        labels={"1":"CLEAR","2":"CLEAR"}
        t=score(dev.manifest,dev.rows,H,protocol,model_subject_digest(a.identity),outputs,route_digest=a.route_digest,controls={"tokens":8},severe_labels=labels)
        student=ModelRef("student",S,H,"student")
        s=score(dev.manifest,dev.rows,H,protocol,S,[dict(id=r["id"],status="COMPLETE",text="z") for r in dev.rows],route_digest=H,controls={"tokens":8},severe_labels=labels)
        report=assess_pairs([Candidate(a.identity,a.route_digest,H,t),Candidate(student,H,H,s)],dev.manifest,protocol,
            PairPolicy(1,1,1,0),data_evidence_digest=H,verify_data=lambda *a:True,verify_inference=lambda *a:True,verify_score=lambda *a:True)
        self.assertEqual(report["state"],"PAIR_CONFIRMATION_REQUIRED")
        self.assertEqual(report["pairs"][0]["selection"]["teacher_digest"],model_subject_digest(a.identity))
        self.assertFalse(report["training_authorized"])
