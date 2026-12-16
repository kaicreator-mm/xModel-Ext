"""DeepSeek hosted teacher transport. No network call during construction/discovery.

The service must explicitly authorize the external request and provide a server-side
credential. This module never reads the secret store, logs a key, retries a billable
request, or grants data admission. Provider identity is not a local weight hash.
"""
from time import perf_counter
from urllib.request import Request, build_opener, HTTPRedirectHandler, ProxyHandler
from urllib.error import HTTPError, URLError
from socket import timeout as SocketTimeout
from ...contracts import ProviderModelRef, record_identity, digest, canonical, loads, require
from . import GenerationRequest

BASE_URL="https://api.deepseek.com"
ENDPOINT=BASE_URL+"/chat/completions"
MODELS={"deepseek-flash":"DeepSeek-V4.1-Flash-1214","deepseek-v4-pro":"DeepSeek-V4-Pro-0813"}
DEFAULT_MODEL="deepseek-flash"
VERSION="deepseek-chat-v1"
MAX_RESPONSE=2*1024*1024

class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):return None

def _send(key,body,timeout):
    # No redirects or implicit proxies: authorization only to the fixed HTTPS host.
    req=Request(ENDPOINT,data=canonical(body),method="POST",headers={
        "Authorization":"Bearer "+key,"Content-Type":"application/json","Accept":"application/json"})
    with build_opener(ProxyHandler({}),_NoRedirect()).open(req,timeout=timeout) as response:
        raw=response.read(MAX_RESPONSE+1)
        require(len(raw)<=MAX_RESPONSE,"provider response too large")
        return loads(raw.decode("utf-8"))

def teacher_ref(model=DEFAULT_MODEL,*,expected_fingerprint=None):
    require(model in MODELS,"unsupported DeepSeek teacher model")
    return ProviderModelRef("deepseek",model,MODELS[model],expected_fingerprint)

class DeepSeekAdapter:
    def __init__(self,identity=None,*,api_key=None,allow_remote=False,timeout=60,send=None):
        self.identity=identity if identity is not None else teacher_ref()
        require(isinstance(self.identity,ProviderModelRef) and self.identity.provider=="deepseek"
                and self.identity.model_id in MODELS
                and self.identity.deployment_label==MODELS[self.identity.model_id],"unsupported DeepSeek identity")
        require(type(allow_remote) is bool,"explicit remote permission required")
        require(type(timeout) is int and 1<=timeout<=180,"invalid timeout")
        require(api_key is None or isinstance(api_key,str) and api_key.strip()==api_key
                and bool(api_key) and "\n" not in api_key and "\r" not in api_key,"invalid credential")
        self._key=api_key;self._allowed=allow_remote;self._timeout=timeout
        self._send=send if send is not None else _send
        self.route_digest=digest({"provider_identity":record_identity(self.identity),"endpoint":ENDPOINT,
                                  "adapter":VERSION,"thinking":"disabled","temperature":0,
                                  "message_format":"single-user-v1","stream":False})
    @property
    def transport_timeout_seconds(self):
        return self._timeout

    def _request_body(self,request):
        require(isinstance(request,GenerationRequest) and request.model==self.identity
                and request.route_digest==self.route_digest,"provider generation route mismatch")
        require(request.max_new_tokens<=4096 and len(request.prompt.encode("utf-8"))<=65536,"bounded provider prompt required")
        return {"model":self.identity.model_id,"messages":[{"role":"user","content":request.prompt}],
                "thinking":{"type":"disabled"},"temperature":0,"max_tokens":request.max_new_tokens,"stream":False}

    def effective_request_digest(self,request):
        return digest(self._request_body(request))

    def generate(self,request):
        body=self._request_body(request)
        start=perf_counter()
        base={"id":request.row_id,"text":"","generated_tokens":None,"peak_vram_bytes":None,
              "provider":"deepseek","requested_model":self.identity.model_id,
              "documented_deployment":self.identity.deployment_label,
              "provider_subject_digest":record_identity(self.identity),"route_digest":self.route_digest,
              "request_digest":digest(body),"returned_model":None,"response_id":None,
              "system_fingerprint":None,"version_evidence":"NOT_OBSERVED","usage":None,
              "finish_reason":None,"response_digest":None}
        def result(status,**extra):
            return {**base,"status":status,"latency_ms":(perf_counter()-start)*1000,**extra}
        if not self._allowed:return result("BLOCKED",error="REMOTE_CALL_NOT_ALLOWED")
        if not self._key:return result("BLOCKED",error="MISSING_CREDENTIAL")
        try:
            response=self._send(self._key,body,self._timeout)
            require(type(response) is dict,"invalid provider response")
            # Retain only supported evidence fields; raw response digest binds
            # returned data without logging reasoning traces or arbitrary fields.
            base["response_digest"]=digest(response)
            mid=response.get("model");rid=response.get("id");fp=response.get("system_fingerprint")
            require(isinstance(mid,str) and isinstance(rid,str) and bool(rid.strip())
                    and (fp is None or isinstance(fp,str) and bool(fp.strip())),"missing provider identity")
            base.update(returned_model=mid,response_id=rid,system_fingerprint=fp,
                        version_evidence="FINGERPRINT_OBSERVED" if fp else "ALIAS_ONLY_VERSION_UNVERIFIED")
            if mid!=self.identity.model_id or (self.identity.expected_fingerprint is not None
                    and fp!=self.identity.expected_fingerprint):
                return result("FAILED",error="PROVIDER_IDENTITY_DRIFT")
            choices=response.get("choices")
            require(type(choices) is list and len(choices)==1 and type(choices[0]) is dict,"invalid choices")
            choice=choices[0];message=choice.get("message")
            require(type(message) is dict and message.get("role")=="assistant","invalid response message")
            finish=choice.get("finish_reason")
            require(isinstance(finish,str),"missing finish reason")
            base["finish_reason"]=finish
            text=message.get("content")
            require(text is None or isinstance(text,str),"invalid text content")
            usage=response.get("usage")
            if usage is not None:
                require(type(usage) is dict,"invalid token usage")
                counts={k:usage[k] for k in ("prompt_tokens","completion_tokens","total_tokens") if k in usage}
                require(all(type(x) is int and x>=0 for x in counts.values()),"invalid token count")
                base["usage"]=counts
                base["generated_tokens"]=counts.get("completion_tokens")
            status={"stop":"COMPLETE","length":"LENGTH","content_filter":"BLOCKED","insufficient_system_resource":"FAILED"}.get(finish,"UNKNOWN")
            if status=="COMPLETE" and not (text or "").strip():status="FAILED"
            if status=="COMPLETE" and base["generated_tokens"] is not None and base["generated_tokens"]>request.max_new_tokens:
                return result("FAILED",error="PROVIDER_TOKEN_LIMIT_MISMATCH")
            # Disabled thinking must not return a reasoning trace as supervision.
            if message.get("reasoning_content") not in (None,""):
                return result("FAILED",error="UNEXPECTED_REASONING_CONTENT")
            return result(status,text=text or "")
        except HTTPError as exc:
            # No raw HTTP body, URL, headers or exception text in the receipt.
            return result("FAILED",error="HTTP_"+str(exc.code))
        except (URLError,SocketTimeout,TimeoutError,OSError):
            return result("FAILED",error="TRANSPORT_ERROR")
        except (ValueError,TypeError,KeyError,UnicodeError,AttributeError):
            return result("FAILED",error="INVALID_PROVIDER_RESPONSE")
