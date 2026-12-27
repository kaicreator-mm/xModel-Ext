"""Local application service used by both HTTP and CLI."""
from contextlib import contextmanager
from pathlib import Path
from ..contracts import require, teacher_assisted_lora, RecipeDefinition, loads
from ..models.registry import register_local, discover_local
from ..data.inventory import import_jsonl, preview
from .state import StateStore


_STUDIO_LEDGER_DDL = """
CREATE TABLE IF NOT EXISTS studio_templates(
 project_id TEXT NOT NULL, template_id TEXT NOT NULL, revision INTEGER NOT NULL,
 digest TEXT NOT NULL, dag_digest TEXT NOT NULL, content_digest TEXT NOT NULL,
 template_json TEXT NOT NULL, source_json TEXT NOT NULL, created_at TEXT NOT NULL,
 PRIMARY KEY(project_id, template_id, revision), UNIQUE(project_id, digest)
);
CREATE TABLE IF NOT EXISTS studio_plan_requests(
 project_id TEXT NOT NULL, request_key TEXT NOT NULL, request_digest TEXT NOT NULL,
 response_json TEXT NOT NULL, created_at TEXT NOT NULL,
 PRIMARY KEY(project_id, request_key)
);
CREATE TABLE IF NOT EXISTS studio_run_requests(
 project_id TEXT NOT NULL, request_key TEXT NOT NULL, request_digest TEXT NOT NULL,
 run_key TEXT NOT NULL, response_json TEXT, created_at TEXT NOT NULL,
 PRIMARY KEY(project_id, request_key)
);
CREATE TABLE IF NOT EXISTS studio_runs_meta(
 project_id TEXT NOT NULL, run_key TEXT NOT NULL, last_mode TEXT NOT NULL,
 last_request_key TEXT NOT NULL, updated_at TEXT NOT NULL,
 PRIMARY KEY(project_id, run_key)
);
CREATE TRIGGER IF NOT EXISTS studio_templates_no_update BEFORE UPDATE ON studio_templates
BEGIN SELECT RAISE(ABORT,'generation studio templates are immutable'); END;
CREATE TRIGGER IF NOT EXISTS studio_templates_no_delete BEFORE DELETE ON studio_templates
BEGIN SELECT RAISE(ABORT,'generation studio templates are immutable'); END;
"""


class GenerationStudioRequestError(Exception):
    """Carries exact persisted HTTP status and JSON body for first and replayed failures."""

    def __init__(self, status_code, body):
        self.status_code = int(status_code)
        self.body = dict(body)
        super().__init__(str(self.body.get("detail", "generation request failed")))


class ApplicationService:
    def __init__(self, state_root, *, approved_roots=(), chat_provider=None, teacher_provider=None,
                 asset_sources=None):
        root=Path(state_root).expanduser().resolve()
        root.mkdir(parents=True,exist_ok=True)
        self.root=root
        self.chat_provider=chat_provider
        # Optional server-owned local ModelRef teacher provider for R6 03D GenerationStudio.
        # Never populated from DEEPSEEK_API_KEY; hosted/paid providers are rejected at dispatch.
        self.teacher_provider=teacher_provider
        self.approved_roots=tuple(Path(p).expanduser().resolve(strict=True) for p in approved_roots)
        require(all(p.is_dir() for p in self.approved_roots),"approved roots must be directories")
        self.store=StateStore(root/"workspace.sqlite3")
        from .environments import EnvironmentManager, PersistentEnvironmentRegistry
        self.environments=EnvironmentManager(PersistentEnvironmentRegistry(self.store))
        # Server-owned remote asset switches (Hugging Face / GitHub metadata, confirmed
        # acquisition, byte budget). Never populated from HTTP bodies. The acquisition
        # cache is application-owned and is the only directory a download may write to.
        from ..data.acquisition import AssetSources
        self.asset_sources=AssetSources.from_value(asset_sources)
        self.remote_cache_root=root/"remote-cache"
        # Server-owned native handler configuration and read-only probe injection point.
        # NEVER populated from HTTP bodies, plan facts or handler_bindings strings.
        # Default None/empty -> native CUDA handlers fail closed before probe/job/Popen.
        # native_handler_options: JSON-static per-handler options (digest-bound into
        # submission.json; secret-like keys are refused). native_handler_callables:
        # per-handler Python callables (probes, credential providers, reviewers,
        # loaders) that exist in process memory only and are never serialized.
        self.native_handler_options={}
        self.native_handler_callables={}
        self.queue_idle_probe=None

    def asset(self,path):
        require(isinstance(path,str) and bool(path.strip()),"local path required")
        p=Path(path).expanduser().resolve(strict=True)
        require(any(p.is_relative_to(root) for root in self.approved_roots),"path outside approved roots")
        return p

    def workspace(self):
        return {"projects":self.store.projects(),
                "resources":[{"device":"CPU","state":"BUSY" if self.store.busy() else "AVAILABLE",
                              "detail":"local service lease; native workflow qualification pending"},
                             {"device":"GPU","state":"UNKNOWN","detail":"selected route not qualified"}],
                "capabilities":{"projects":"SUPPORTED","models":"SUPPORTED","data":"SUPPORTED",
                                "recipes":"SUPPORTED","generation":"PENDING","runs":"CANDIDATE",
                                "evaluation":"PENDING","artifacts":"PENDING",
                                "pruning":"UNSUPPORTED","quantization":"UNSUPPORTED"}}

    def close(self):
        self.stop_run_supervisor(timeout=10.0)
        store=self.__dict__.get("_r6_eval_store")
        if store is not None:store.close()

    def create_project(self,name,domain):
        return self.store.create_project(name,domain)

    def objective(self,project_id,objective_id="default"):
        project=self.store.project(project_id)
        try:
            return {**self.store.objective(project_id,objective_id).to_dict(),"state":"FROZEN_REVISION"}
        except KeyError:
            if objective_id!="default": raise
            return {"project_id":project_id,"kind":"objective","id":objective_id,"revision":0,"digest":None,
                    "objective":{"languages":["zh","my"],"domain":project["domain"],"deployment":"offline-mobile",
                                 "quality_priorities":["domain_quality"],"comparator":None},"state":"DRAFT"}

    def save_objective(self,project_id,payload,*,objective_id="default",expected_revision=None):
        from ..contracts.studio import Objective
        self.store.project(project_id)
        objective=Objective.from_dict(payload)
        revision=self.store.save_objective(project_id,objective_id,objective,expected_revision=expected_revision)
        return {**revision.to_dict(),"state":"FROZEN_REVISION"}

    def objective_revisions(self,project_id,objective_id="default"):
        self.store.project(project_id)
        return [item.to_dict() for item in self.store.objective_revisions(project_id,objective_id)]

    def _chat_store(self):
        if self.__dict__.get("_r6_chat_store") is None:
            from .extension_sdk import ChatStore
            self.__dict__["_r6_chat_store"]=ChatStore(self.root/"chat.sqlite3")
        return self.__dict__["_r6_chat_store"]

    def chat_view(self,project_id,session_id):
        self.store.project(project_id)
        try:
            messages=self._chat_store().messages(project_id,session_id)
            draft=self._chat_store().current_draft(project_id,session_id)
        except KeyError:
            return {"project_id":project_id,"session_id":session_id,"messages":[],"draft":None,"warning":None,
                    "execution_started":False,"training_authorized":False}
        return {"project_id":project_id,"session_id":session_id,"messages":messages,"draft":draft,"warning":None,
                "execution_started":False,"training_authorized":False}

    def chat_post(self,project_id,session_id,intent,refs,text,request_key):
        self.store.project(project_id)
        return self._chat_store().post_message(project_id,session_id,intent,refs,text,request_key,provider=self.chat_provider)

    def chat_import(self,project_id,session_id,intent,refs,proposal,text,request_key):
        self.store.project(project_id)
        return self._chat_store().import_draft(project_id,session_id,intent,refs,proposal,text,request_key)

    def chat_edit(self,project_id,session_id,expected_revision,proposal):
        self.store.project(project_id)
        return self._chat_store().edit_draft(project_id,session_id,expected_revision,proposal)

    def chat_confirm(self,project_id,session_id,expected_revision):
        self.store.project(project_id)
        return self._chat_store().confirm_draft(project_id,session_id,expected_revision)

    def chat_cancel(self,project_id,session_id,request_key):
        self.store.project(project_id)
        return self._chat_store().cancel_request(project_id,session_id,request_key)

    def environment_list(self,project_id,*,cursor=None,limit=50,filter=None,transport=None):
        self.store.project(project_id)
        return self.environments.list_environments(project_id,cursor=cursor,limit=limit,filter=filter,transport=transport)

    def environment_register(self,project_id,payload,*,expected_revision=None):
        self.store.project(project_id)
        if payload.get("name") is None:payload={**payload,"name":payload["id"]}
        return self.environments.register_environment(project_id,payload,expected_revision=expected_revision).to_dict()

    def environment_get(self,project_id,environment_id,*,revision=None):
        self.store.project(project_id)
        return self.environments.get_environment(project_id,environment_id,revision=revision).to_dict()

    def environment_probe(self,project_id,environment_id,ref_payload=None):
        self.store.project(project_id)
        return self.environments.probe_for_route(project_id,environment_id,ref_payload).to_dict()

    def environment_snapshot(self,project_id,environment_id,*,revision=None):
        self.store.project(project_id)
        return self.environments.get_snapshot_by_id(project_id,environment_id,revision=revision).to_dict()

    def model_scan(self,project_id,path):
        self.store.project(project_id)
        return discover_local(self.asset(path))

    def model_inspect(self,project_id,path):
        self.store.project(project_id)
        return register_local(self.asset(path))

    def _candidate_source(self,project_id,path):
        self.store.project(project_id)
        p=Path(path).expanduser().resolve(strict=True)
        root=self.root/"dataset-candidates"/project_id
        if p.parent==root:
            from ..data.intake import candidate_asset
            return candidate_asset(p)
        return self.asset(path)

    def _remote_asset_options(self, *, kind):
        """Server-owned remote-source wiring for one registry kind.

        With metadata disabled (or offline mode) the registry is built exactly as before
        R6 delta: no provider, no cache roots, so every existing offline contract holds.
        """
        from ..data.hub import hf_metadata_provider, github_metadata_provider
        sources = self.asset_sources
        if not (sources.hf_metadata or sources.github_metadata or sources.acquire):
            return {}
        self.remote_cache_root.mkdir(parents=True, exist_ok=True)
        opts = {"cache_roots": [self.remote_cache_root], "max_acquire_bytes": sources.max_acquire_bytes}
        if sources.hf_metadata:
            opts["provider"] = hf_metadata_provider(kind)
        if sources.github_metadata:
            opts["github_provider"] = github_metadata_provider()
        return opts

    def _dataset_registry(self,project_id):
        self.store.project(project_id)
        registries=self.__dict__.setdefault("_r6_dataset_registries",{})
        if project_id not in registries:
            from ..data.registry import DatasetRegistry
            registries[project_id]=DatasetRegistry(self.root/"dataset-registry.sqlite3",self.root/"dataset-candidates",
                                                   **self._remote_asset_options(kind="dataset"))
        return registries[project_id]

    def candidate_model_service(self):
        """Shared 08B CandidateModelService (real adapter registration / merge / quantize)."""
        svc=self.__dict__.get("_candidate_model_service_08b")
        if svc is None:
            from ..models.registry.candidates import CandidateModelService
            registry=self._model_import_registry()
            approved=tuple(Path(p).resolve() for p in registry.approved_roots)+tuple(
                Path(p).resolve() for p in registry.cache_roots)
            output_root=(Path(self.root)/"candidate-assets").resolve()
            if approved and not any(output_root.is_relative_to(root) for root in approved):
                output_root=Path(approved[0])/"candidate-assets"
            def _project_ok(project_id):
                try:
                    self.store.project(project_id)
                except KeyError:
                    return False
                return True
            svc=CandidateModelService(registry,output_root,authorize_project=_project_ok)
            self.__dict__["_candidate_model_service_08b"]=svc
        return svc

    def _model_import_registry(self):
        if self.__dict__.get("_r6_model_imports") is None:
            from ..models.registry import ModelImportRegistry
            self.__dict__["_r6_model_imports"]=ModelImportRegistry(
                self.root/"model-import",approved_roots=self.approved_roots,
                **self._remote_asset_options(kind="model"))
        return self.__dict__["_r6_model_imports"]

    def _asset_acquirer(self):
        from ..data.acquisition import AssetAcquirer
        if self.__dict__.get("_r6_asset_acquirer") is None:
            self.remote_cache_root.mkdir(parents=True, exist_ok=True)
            self.__dict__["_r6_asset_acquirer"]=AssetAcquirer(
                self.root/"asset-acquisition", cache_root=self.remote_cache_root, sources=self.asset_sources)
        return self.__dict__["_r6_asset_acquirer"]

    def import_acquire(self, project_id, kind, preview_digest, *, confirm, request_key):
        """Start the confirmed acquisition of a persisted metadata preview (P1-01).

        Loads the preview the user saw (file list + sizes), re-checks ownership, and hands
        it to the acquirer. Nothing is transferred unless ``confirm`` is exactly True.
        """
        self.store.project(project_id)
        if kind not in ("model", "dataset"):
            raise ValueError("unsupported import kind")
        if kind == "model":
            registry = self._model_import_registry()
        else:
            registry = self._dataset_registry(project_id)
        pv = registry._load_preview(preview_digest, None, project_id)
        rec = pv if isinstance(pv, dict) else pv.to_dict()
        source = dict(rec["source"])
        role = rec.get("role") or "FIT"
        name = rec.get("name")
        license_ = rec.get("license") if rec.get("license_source") == "CALLER_DECLARED" else None

        def re_preview():
            if kind == "model":
                return registry.preview(source, project_id=project_id, kind="model", license=license_,
                                        selection=rec.get("selection") or None).to_dict()
            return registry.preview(source, project_id=project_id, kind="dataset", role=role, name=name,
                                    license=license_).to_dict()

        return self._asset_acquirer().acquire(project_id=project_id, kind=kind, preview=pv, confirm=confirm,
                                              request_key=request_key, re_preview=re_preview)

    def import_acquisition(self, project_id, acquisition_id):
        self.store.project(project_id)
        return self._asset_acquirer().get(project_id, acquisition_id)

    def import_acquisitions(self, project_id, *, limit=50):
        self.store.project(project_id)
        return {"items": self._asset_acquirer().list(project_id, limit=limit)}

    def import_preview(self,project_id,kind,source,**options):
        self.store.project(project_id)
        if kind=="model":
            return self._model_import_registry().preview(source,project_id=project_id,kind=kind,**options).to_dict()
        if kind=="dataset":
            return self._dataset_registry(project_id).preview(source,project_id=project_id,kind=kind,**options).to_dict()
        raise ValueError("unsupported import kind")

    def import_commit(self,project_id,kind,preview_digest,**options):
        self.store.project(project_id)
        if kind=="model":
            return self._model_import_registry().commit(project_id=project_id,preview_digest=preview_digest,kind=kind,**options).to_dict()
        if kind=="dataset":
            return self._dataset_registry(project_id).commit(project_id=project_id,preview_digest=preview_digest,kind=kind,**options).to_dict()
        raise ValueError("unsupported import kind")

    def model_revisions(self,project_id):
        self.store.project(project_id)
        return [item.to_dict() for item in self._model_import_registry().list_models(project_id)]

    def model_revision(self,project_id,model_id,revision=None,digest=None):
        self.store.project(project_id)
        from ..models.lineage import build_model_detail
        ref={"project_id":project_id,"kind":"model","id":model_id,"revision":revision}
        if digest is not None:ref["digest"]=digest
        return build_model_detail(ref,registry=self._model_import_registry())

    def dataset_revision_list(self,project_id,*,cursor=None,limit=50,filter=None):
        self.store.project(project_id)
        return self._dataset_registry(project_id).list_datasets(project_id,limit=limit,cursor=cursor,filter=filter)

    def dataset_revision_detail(self,project_id,dataset_id,revision=None):
        self.store.project(project_id)
        return self._dataset_registry(project_id).get_dataset_detail(project_id,dataset_id,revision=revision)

    def dataset_file_preview(self,project_id,dataset_id,file_id,*,revision=None,offset=0,limit=50):
        self.store.project(project_id)
        return self._dataset_registry(project_id).preview_file(project_id,dataset_id,file_id,revision=revision,offset=offset,limit=limit)

    def multilingual_project(self,project_id,dataset_rev,projection,role):
        self.store.project(project_id)
        return self._dataset_registry(project_id).project_multilingual_view(project_id,dataset_rev,projection,role).to_dict()

    def multilingual_admission(self,project_id,view_ref,**options):
        self.store.project(project_id)
        options={k:v for k,v in options.items() if v is not None}
        return self._dataset_registry(project_id).verify_multilingual_training_admission(project_id,view_ref,**options).to_dict()

    def multilingual_require(self,project_id,view_ref,**options):
        self.store.project(project_id)
        return self._dataset_registry(project_id).load_multilingual_for_training(project_id,view_ref,**options)

    def handoff_prompt(self,project_id,mode,schema,**options):
        self.store.project(project_id)
        from ..data.handoff import configure_prompt,import_prompt
        if mode=="configure":return configure_prompt(schema,**options)
        if mode=="import":
            text=options.pop("prompt_text")
            return import_prompt(text,schema=schema,**options)
        raise ValueError("unsupported handoff prompt mode")

    def handoff_export(self,project_id,prompt_spec,**options):
        self.store.project(project_id)
        from ..data.handoff import export_handoff
        return export_handoff(project_id,prompt_spec,state_root=self.root,**options)

    def handoff_preview(self,project_id,handoff_id,return_dir=None,**options):
        self.store.project(project_id)
        from ..data.handoff import preview_return
        return preview_return(project_id,handoff_id,return_dir,state_root=self.root,**options)

    def handoff_revise(self,project_id,handoff_id,**options):
        self.store.project(project_id)
        from ..data.handoff import revise_mapping_draft
        return revise_mapping_draft(project_id,handoff_id,state_root=self.root,**options)

    def handoff_accept(self,project_id,handoff_id,**options):
        self.store.project(project_id)
        from .data_factory import enforce_stock_exchange_accept_gate
        enforce_stock_exchange_accept_gate(
            self,project_id,handoff_id,
            manifest_digest=options.get("manifest_digest"),
            mapping_revision=options.get("mapping_revision"),
            confirmed=options.get("confirmed"),clock=options.get("clock"),
            request_key=options.get("request_key"),license=options.get("license"),
            name=options.get("name"))
        from ..data.handoff import accept_return
        return accept_return(project_id,handoff_id,state_root=self.root,
                             registry=self._dataset_registry(project_id),approved_roots=self.approved_roots,**options)

    def handoff_get(self,project_id,handoff_id):
        self.store.project(project_id)
        from ..data.handoff import get_handoff
        return get_handoff(project_id,handoff_id,state_root=self.root)

    def handoff_list(self,project_id,limit=50):
        self.store.project(project_id)
        from ..data.handoff import list_handoffs
        return list_handoffs(project_id,state_root=self.root,limit=limit)

    def data_factory_methods(self,project_id):
        self.store.project(project_id)
        from ..data.generation.typed_methods import catalog
        return {"methods":catalog(),"scope":"CANDIDATE_ONLY","training_authorized":False}

    def data_factory_import(self,project_id,path,*,name,kind,expected_sha256,mapping=None):
        """Explicit approved local text file, FIT candidate only."""
        from ..data.processing import load_local
        registry=self._dataset_registry(project_id)
        asset=load_local(project_id,"application",kind,"FIT",self.asset(path),
                         expected_sha256=expected_sha256,mapping=mapping)
        return registry.publish_typed(project_id,asset,name=name,provenance={"kind":"IMPORT"})

    def data_factory_assets(self,project_id):
        registry=self._dataset_registry(project_id)
        return [x for x in registry.list_typed(project_id) if x["asset"]["role"]=="FIT"]

    def data_factory_asset(self,project_id,version_id,*,view_name=None):
        registry=self._dataset_registry(project_id)
        from .data_factory import ref_for
        ref_for(project_id,registry,version_id)
        return registry.get_typed(project_id,version_id) if view_name is None else registry.export_typed(project_id,version_id,view_name)

    def data_factory_experiences(self,project_id,method=None,outcome=None):
        return self._dataset_registry(project_id).query_data_experiences(project_id,method=method,outcome=outcome)

    def data_factory_status(self,project_id,run_id,stage_id=None):
        self.store.project(project_id)
        from .data_factory import factory_recipe,ref_for
        from ..contracts.data_factory import TypedDatasetRef
        from ..contracts import digest
        self.store.reconcile()
        row=self.store.run(run_id)
        with self.store._db() as db:
            p=db.execute("SELECT project_id,spec_json FROM plans WHERE id=?",(row["plan_id"],)).fetchone()
        if p is None or p["project_id"]!=project_id:raise KeyError("factory run not found")
        spec=loads(p["spec_json"])
        recipes={factory_recipe(seeded=True).identity:factory_recipe(seeded=True),
                 factory_recipe(seeded=False).identity:factory_recipe(seeded=False)}
        require(spec["recipe_digest"] in recipes,"not a factory run")
        registry=self._dataset_registry(project_id)
        operations=[];matched=None;latest=None
        for stage in row["stages"]:
            receipt=stage["receipt"]
            for raw in receipt["outputs"].values():
                ref=TypedDatasetRef(**raw)
                require(ref_for(project_id,registry,ref.version_id)==ref,"factory stage artifact drift")
                latest=raw
            if stage["stage_id"]=="compose":
                baseline=receipt["evidence"]["baseline_version"]
                require(ref_for(project_id,registry,baseline).asset_id==receipt["evidence"]["baseline_id"],
                        "factory baseline artifact drift")
                matched={"version_id":baseline,"asset_id":receipt["evidence"]["baseline_id"]}
            operations.append({"stage_id":stage["stage_id"],"state":"COMMITTED",
                               "receipt_digest":digest(receipt),"outputs":receipt["outputs"]})
        for event in row["events"]:
            if event["kind"]=="STAGE_FAILED":
                detail=event["detail"];candidate=detail["evidence"].get("candidate")
                if candidate:
                    require(ref_for(project_id,registry,candidate["version_id"])==TypedDatasetRef(**candidate),
                            "factory partial artifact drift")
                    latest=candidate
                operations.append({"stage_id":detail["stage_id"],"state":"FAILED",
                                   "evidence_digest":detail["evidence_digest"],"candidate":candidate})
        if stage_id is not None:
            stage=next((s for s in row["stages"] if s["stage_id"]==stage_id),None)
            if stage is None:
                failed=next((e for e in reversed(row["events"]) if e["kind"]=="STAGE_FAILED" and
                             e["detail"]["stage_id"]==stage_id),None)
                if failed is None:raise KeyError("factory stage not found")
                return {"stage_id":stage_id,"state":"FAILED","evidence":failed["detail"]["evidence"],
                        "evidence_digest":failed["detail"]["evidence_digest"],"training_authorized":False}
            return {"stage_id":stage_id,"state":"COMMITTED","receipt":stage["receipt"],
                    "receipt_digest":digest(stage["receipt"]),"training_authorized":False}
        order=list(recipes[spec["recipe_digest"]].order)
        return {**row,"progress":{"completed":len(row["stages"]),"total":len(order),
                                  "next":order[len(row["stages"])] if len(row["stages"])<len(order) else None},
                "latest_candidate":latest,"matched_control":matched,"operations":operations,
                "retry_available":row["state"] in {"FAILED","CANCELLED"},"training_authorized":False}

    def _data_factory_context(self,project_id,settings,source_version):
        """Server-owned default teacher route and exact registered source."""
        from ..contracts import canonical
        from ..contracts.data_factory import DataFactoryConfig
        from ..data.generation.builder import configured_teacher
        from ..data.generation.deepseek import VERSION
        from ..teacher import TeacherSpec
        from .data_factory import ref_for,compile_factory_generation,build_factory_plan
        registry=self._dataset_registry(project_id)
        adapter,enabled=configured_teacher()
        teacher=TeacherSpec(adapter.identity,adapter.route_digest,VERSION,
                            ("structured_generation","text_generation"))
        source=ref_for(project_id,registry,source_version) if source_version is not None else None
        asset=registry.load_typed(project_id,source_version) if source is not None else None
        config=DataFactoryConfig(project_id,source.namespace if source else "application",
                                 teacher.subject,canonical(settings).decode())
        generation=compile_factory_generation(config,teacher,asset)
        from ..teacher.batch import BatchLimits
        limits=BatchLimits(**loads(config.settings_json)["limits"])
        require(all(len(r.generation.prompt.encode("utf-8"))+256<=limits.input_tokens for r in generation.requests),
                "input reservation too small for conservative prompt bound")
        require(limits.wall_seconds<=3540,"service lease exceeds planned limit")
        recipe,_,plan=build_factory_plan(source,config)
        return registry,adapter,enabled,teacher,source,config,generation,recipe,plan

    def data_factory_plan(self,project_id,settings,*,source_version=None):
        """Preview an exact candidate-only run; never invokes a teacher."""
        registry,adapter,enabled,teacher,source,config,generation,recipe,plan=self._data_factory_context(project_id,settings,source_version)
        return {"plan_id":plan.identity,"recipe_id":recipe.identity,"generation_plan_id":generation.identity,
                "order":recipe.order,"teacher_subject":teacher.subject,
                "source_version":source.version_id if source else None,
                "planned_requests":len(generation.requests),"remote_configured":enabled,
                "requires_explicit_approval":True,"training_authorized":False}

    def data_factory_run(self,project_id,settings,request_key,*,source_version=None,expected_plan_id,approved,retry=False,background=False,_on_start=None):
        """Execute inline or on one request worker using the existing durable lease."""
        require(approved is True,"explicit approval of exact generation plan required")
        require(type(retry) is bool and type(background) is bool,"explicit retry/background flags required")
        if background:
            from threading import Event,Thread
            started=Event();launched={}
            def ready(row):
                launched["run_id"]=row["id"];started.set()
            def target():
                try:
                    self.data_factory_run(project_id,settings,request_key,source_version=source_version,
                        expected_plan_id=expected_plan_id,approved=approved,retry=retry,background=False,_on_start=ready)
                except BaseException as exc:
                    if "run_id" not in launched:launched["error"]=exc
                    started.set()
            Thread(target=target,name="dataset-factory-request",daemon=True).start()
            if not started.wait(30):
                error=ValueError("factory dispatch is still pending; retry the same request key idempotently")
                error.factory_request_key=request_key
                raise error
            if "error" in launched:raise launched["error"]
            return {"run":self.data_factory_status(project_id,launched["run_id"]),"candidate":None,
                    "background":True,"training_authorized":False}
        from dataclasses import asdict
        from ..teacher.batch import TeacherBatchExecutor,BatchLimits
        from ..data.generation.builder import configured_teacher
        from .data_factory import preflight_run,ref_for
        registry,adapter,enabled,teacher,source,config,generation,recipe,plan=self._data_factory_context(project_id,settings,source_version)
        require(plan.identity==expected_plan_id,"factory plan changed")
        if not enabled:
            from ..contracts import digest
            evidence={"plan_id":plan.identity,"reason":"REMOTE_TEACHER_NOT_CONFIGURED",
                      "teacher_subject":teacher.subject,"route_digest":teacher.route_digest}
            registry.record_data_experience(project_id,method=loads(config.settings_json)["method"],outcome="BLOCKED",
                condition="approved factory run without configured teacher",lesson="configure the server-owned teacher route; no request was sent",
                evidence_digest=digest(evidence),versions=[source.version_id] if source else [])
        require(enabled is True,"remote teacher not configured")
        limits=BatchLimits(**loads(config.settings_json)["limits"])
        # Reserve the declared input ceiling, not a fake tokenizer estimate.
        # The byte+overhead check is a conservative local guard, not a
        # provider tokenizer proof; the executor stops on observed overrun.
        def bound(req):
            require(len(req.generation.prompt.encode("utf-8"))+256<=limits.input_tokens,
                    "input reservation too small for conservative prompt bound")
            return limits.input_tokens
        for req in generation.requests:bound(req)
        require(adapter.transport_timeout_seconds<=limits.call_seconds and limits.wall_seconds<=3540,"teacher timeout or service lease exceeds planned limit")
        def authorize(compiled,req):
            current,ok=configured_teacher()
            if not ok or current.identity!=teacher.identity or current.route_digest!=teacher.route_digest:return False
            if source is not None and ref_for(project_id,registry,source.version_id)!=source:return False
            return compiled.identity==generation.identity and req in generation.requests
        row,ref=preflight_run(self.store,registry,TeacherBatchExecutor(self.store.path),teacher,source,config,request_key,
                              provider_for=lambda req:adapter,authorize=authorize,token_bound=bound,
                              expected_plan_id=expected_plan_id,retry=retry,on_start=_on_start)
        return {"run":row,"candidate":asdict(ref) if ref else None,"training_authorized":False}

    # ------------------------------------------------------------------
    # R6 03D GenerationStudio integration: dataset Chat/form proposal ->
    # persisted GenerationTemplate -> pilot/batch candidate FIT versions.
    # Candidate-only, offline-first, project-scoped and request-idempotent.
    # ------------------------------------------------------------------

    @staticmethod
    def _studio_now():
        from datetime import datetime, timezone
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _studio_hex64(value):
        return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)

    @contextmanager
    def _studio_ledger_db(self, *, write=False):
        import sqlite3
        path = self.root / "generation-studio-ledger.sqlite3"
        db = sqlite3.connect(path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=10000")
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if write:
                db.commit()
        except BaseException:
            if write:
                db.rollback()
            raise
        finally:
            db.close()

    def _ensure_studio_ledger(self):
        if not self.__dict__.get("_r6_studio_ledger_ready"):
            with self._studio_ledger_db(write=True) as db:
                db.executescript(_STUDIO_LEDGER_DDL)
            self.__dict__["_r6_studio_ledger_ready"] = True

    def _studio_exec_lock(self):
        import threading
        if self.__dict__.get("_r6_studio_exec_lock") is None:
            self.__dict__["_r6_studio_exec_lock"] = threading.RLock()
        return self.__dict__["_r6_studio_exec_lock"]

    def _generation_studio_instance(self, project_id):
        self.store.project(project_id)
        instances = self.__dict__.setdefault("_r6_generation_studios", {})
        if project_id not in instances:
            # GenerationStudio runs idempotent DDL in its constructor. Serialize the
            # check/construct/publish section so concurrent first requests cannot
            # migrate the same SQLite file twice or expose different instances.
            import threading
            lock = self.__dict__.setdefault("_r6_generation_studio_init_lock", threading.RLock())
            with lock:
                if project_id not in instances:
                    from ..data.generation.studio import GenerationStudio
                    instances[project_id] = GenerationStudio(
                        self.root / "generation-studio.sqlite3", project_id=project_id,
                        registry=self._dataset_registry(project_id), namespace="application")
        return instances[project_id]

    @staticmethod
    def _studio_ro_query(studio, sql, params=()):
        import sqlite3
        db = sqlite3.connect(studio.path.as_uri() + "?mode=ro", uri=True, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            return db.execute(sql, params).fetchall()
        finally:
            db.close()

    def _studio_run_row_by_key(self, studio, project_id, run_key):
        rows = self._studio_ro_query(studio, "SELECT * FROM gen_runs WHERE project_id=? AND run_key=?",
                                     (project_id, run_key))
        return dict(rows[0]) if rows else None

    def _studio_run_row_by_id(self, studio, project_id, run_id):
        rows = self._studio_ro_query(studio, "SELECT * FROM gen_runs WHERE project_id=? AND run_id=?",
                                     (project_id, run_id))
        if not rows:
            raise KeyError("generation run not found")
        return dict(rows[0])

    def _generation_studio_teacher(self):
        from ..contracts import ModelRef, ProviderModelRef
        from ..data.generation.studio import teacher_spec_for
        provider = getattr(self, "teacher_provider", None)
        base = {"configured": False, "kind": None, "model_id": None, "subject": None,
                "route_digest": None, "adapter_version": None, "reason_code": None}
        if provider is None:
            return None, {**base, "reason_code": "LOCAL_TEACHER_NOT_CONFIGURED"}
        try:
            spec = teacher_spec_for(provider)
        except Exception:
            return None, {**base, "reason_code": "LOCAL_TEACHER_PROTOCOL_INVALID"}
        ident = spec.identity
        if isinstance(ident, ProviderModelRef) or not isinstance(ident, ModelRef) or ident.role != "teacher":
            return None, {**base, "kind": "hosted" if isinstance(ident, ProviderModelRef) else None,
                          "model_id": getattr(ident, "model_id", None), "subject": spec.subject,
                          "route_digest": getattr(provider, "route_digest", None),
                          "reason_code": "REMOTE_TEACHER_FORBIDDEN"}
        info = {"configured": True, "kind": "offline", "model_id": ident.model_id, "subject": spec.subject,
                "route_digest": provider.route_digest, "adapter_version": spec.adapter_version,
                "identity": {"model_id": ident.model_id, "content_digest": ident.content_digest,
                             "tokenizer_digest": ident.tokenizer_digest, "role": ident.role},
                "reason_code": None}
        return provider, info

    def generation_studio_overview(self, project_id):
        self.store.project(project_id)
        from ..data.generation.studio import VERSION, deepseek_teacher_config
        provider, teacher_info = self._generation_studio_teacher()
        registry = self._dataset_registry(project_id)
        sources = [{"version_id": x["version_id"], "name": x["name"], "kind": x["asset"]["kind"],
                    "rows": x["asset"]["rows"], "namespace": x["asset"]["namespace"]}
                   for x in registry.list_typed(project_id, 100)
                   if x["asset"]["role"] == "FIT" and x["asset"]["namespace"] == "application"]
        return {
            "scope": "GENERATION_STUDIO_OVERVIEW", "version": VERSION, "project_id": project_id,
            "namespace": "application", "local_teacher": teacher_info,
            "remote": {"allow_remote": False, "configured": False, "enabled": False,
                       "policy": "PAID_REMOTE_DISABLED_BY_DEFAULT"},
            "execution": {"status": "AVAILABLE" if provider is not None else "HOLD",
                          "planning_and_status": "SUPPORTED", "pilot_and_batch": "SUPPORTED" if provider is not None else "HOLD"},
            "default_teacher": deepseek_teacher_config(), "source_candidates": sources,
            "data_admission": "UNKNOWN", "training_authorized": False, "runnable": False, "autostart": False,
        }

    @staticmethod
    def _studio_content_digest(tpl):
        from ..contracts import digest
        skip = {"id", "digest", "ref", "batches", "execution_plan_digest",
                "runnable", "training_authorized", "autostart", "revision", "parent"}
        return digest({k: v for k, v in tpl.to_dict().items() if k not in skip})

    def _studio_template_validation(self, tpl):
        compiled = tpl.compile()
        diags = []
        for d in list(compiled.diagnostics or ())[:50]:
            if hasattr(d, "to_dict"):
                item = d.to_dict()
            elif isinstance(d, dict):
                item = d
            else:
                item = {"message": str(d)}
            diags.append(item)
        body = compiled.to_dict()
        return {
            "valid": bool(compiled.valid), "validation_scope": "GENERATION_TEMPLATE_DAG",
            "dag_digest": compiled.dag["digest"], "template_revision_digest": body.get("template_digest"),
            "execution_plan_digest": getattr(tpl, "execution_plan_digest", None),
            "diagnostics": diags, "errors": len(compiled.errors or ()), "warnings": len(compiled.warnings or ()),
            "order": list(compiled.order), "levels": body.get("levels"),
            "batch_count": len(tpl.batches), "pilot_batch_count": len(tpl.pilot_batches),
            "runnable": False, "training_authorized": False, "autostart": False,
        }

    def _studio_template_summary(self, tpl, *, created_at=None, source=None):
        return {
            "template_id": tpl.template_id, "revision": tpl.revision,
            "title": tpl.title or tpl.template_id, "kind": tpl.kind, "direction": tpl.direction,
            "total_count": tpl.total_count, "batch_count": len(tpl.batches), "pilot": tpl.pilot,
            "batching": tpl.batching,
            "teacher": {"kind": tpl.teacher.get("kind"), "provider": tpl.teacher.get("provider"),
                        "model": tpl.teacher.get("model"), "allow_remote": False,
                        "bound": tpl.teacher.get("bound")},
            "digest": tpl.digest, "template_digest": tpl.digest,
            "dag_digest": tpl.compile().dag["digest"], "execution_plan_digest": tpl.execution_plan_digest,
            "namespace": tpl.namespace, "ref": tpl.ref,
            "created_at": created_at, "source": source,
            "data_admission": "UNKNOWN", "training_authorized": False, "runnable": False, "autostart": False,
        }

    def _load_studio_template(self, project_id, template_id, revision=None):
        from ..data.generation.studio import GenerationTemplate
        self.store.project(project_id)
        self._ensure_studio_ledger()
        require(isinstance(template_id, str) and 1 <= len(template_id) <= 64, "invalid template_id")
        require(revision is None or (type(revision) is int and revision >= 1), "invalid revision")
        with self._studio_ledger_db() as db:
            if revision is None:
                row = db.execute("SELECT * FROM studio_templates WHERE project_id=? AND template_id=? "
                                 "ORDER BY revision DESC LIMIT 1", (project_id, template_id)).fetchone()
            else:
                row = db.execute("SELECT * FROM studio_templates WHERE project_id=? AND template_id=? AND revision=?",
                                 (project_id, template_id, revision)).fetchone()
        if row is None:
            raise KeyError("generation template not found")
        tpl = GenerationTemplate.from_json(row["template_json"])
        require(tpl.project_id == project_id and tpl.template_id == row["template_id"]
                and tpl.revision == row["revision"] and tpl.digest == row["digest"],
                "stored generation template binding mismatch")
        return tpl, {"created_at": row["created_at"], "source": loads(row["source_json"])}

    def _studio_template_response(self, project_id, tpl, *, source=None, created_at=None,
                                  source_version_id=None, extra=None):
        studio = self._generation_studio_instance(project_id)
        validation = self._studio_template_validation(tpl)
        preview_info = studio.preview(tpl, source=source_version_id)
        return {
            "scope": "GENERATION_TEMPLATE_DETAIL", "project_id": project_id,
            "template_id": tpl.template_id, "revision": tpl.revision,
            "digest": tpl.digest, "template_digest": tpl.digest, "dag_digest": validation["dag_digest"],
            "ref": tpl.ref, "template": tpl.to_dict(),
            "summary": self._studio_template_summary(tpl, created_at=created_at, source=source),
            "validation": validation, "preview": preview_info,
            "source": source, "source_version_id": source_version_id, "created_at": created_at,
            **(extra or {}),
            "data_admission": "UNKNOWN", "training_authorized": False, "runnable": False, "autostart": False,
        }

    def _validate_studio_source(self, project_id, tpl, source_version_id):
        if source_version_id is None:
            return None
        require(self._studio_hex64(source_version_id), "invalid source_version_id")
        asset = self._dataset_registry(project_id).load_typed(project_id, source_version_id)
        require(asset.role == "FIT" and asset.namespace == "application" and asset.kind == tpl.kind,
                "source version must be same-kind application FIT candidate")
        return source_version_id

    def generation_studio_plan(self, project_id, *, request_key, session_id=None, expected_draft_revision=None,
                               expected_draft_digest=None, proposal=None, template_id=None, title=None,
                               teacher=None, pilot=None, review=None, batching=None, dedup=None, repair=None,
                               terminology=None, source_version_id=None):
        from ..contracts import canonical, digest
        from .state import StateConflict
        from ..data.generation.studio import GenerationTemplate
        self.store.project(project_id)
        require(type(request_key) is str and 1 <= len(request_key) <= 128 and request_key == request_key.strip(),
                "invalid request_key")
        require((session_id is not None) != (proposal is not None),
                "select exactly one of session_id (Chat draft) or proposal (form)")
        plan_kwargs = {k: v for k, v in (("template_id", template_id), ("title", title), ("teacher", teacher),
                                         ("pilot", pilot), ("review", review), ("batching", batching),
                                         ("dedup", dedup), ("repair", repair), ("terminology", terminology))
                       if v is not None}
        if session_id is not None:
            require(expected_draft_revision is None or (type(expected_draft_revision) is int and expected_draft_revision >= 1),
                    "invalid expected_draft_revision")
            draft = self._chat_store().current_draft(project_id, session_id)
            require(draft.get("intent") in ("data", "generation"), "chat draft intent must be data or generation")
            require(draft.get("state") == "CONFIRMED",
                    "chat draft must be CONFIRMED before generation planning; confirm draft in Chat first")
            if expected_draft_revision is not None:
                require(draft["revision"] == expected_draft_revision,
                        "chat draft revision changed; reload draft before planning")
            if expected_draft_digest is not None:
                require(draft.get("digest") == expected_draft_digest,
                        "expected_draft_digest mismatch with current chat draft")
            draft_input = draft
            expected_draft_digest_value = draft["digest"]
            # ChatStore rows must carry explicit expected_draft_digest (and revision binding).
            plan_kwargs["expected_draft_digest"] = expected_draft_digest_value
            plan_kwargs["expected_revision"] = draft["revision"]
            source_desc = {"kind": "CHAT_DRAFT", "session_id": session_id, "draft_revision": draft["revision"],
                           "draft_digest": draft["digest"], "draft_state": draft["state"],
                           "proposal_digest": digest(draft["proposal"])}
        else:
            require(expected_draft_digest is None, "expected_draft_digest is only valid with session_id")
            require(type(proposal) is dict, "proposal must be an object")
            if proposal.get("project_id") is not None:
                require(proposal["project_id"] == project_id, "proposal project_id differs from path project")
            draft_input = proposal
            expected_draft_digest_value = None
            source_desc = {"kind": "FORM_PROPOSAL", "proposal_digest": digest(proposal)}
        studio = self._generation_studio_instance(project_id)
        base_tpl = studio.plan(draft_input, project_id=project_id, **plan_kwargs)
        require(base_tpl.teacher.get("allow_remote") is False, "template teacher allow_remote must be false")
        content_digest = self._studio_content_digest(base_tpl)
        request_digest = digest({"project_id": project_id, "content_digest": content_digest,
                                 "draft_digest": expected_draft_digest_value,
                                 "proposal": proposal if session_id is None else None,
                                 "source_version_id": source_version_id})
        self._ensure_studio_ledger()
        now = self._studio_now()
        with self._studio_ledger_db(write=True) as db:
            prior = db.execute("SELECT * FROM studio_plan_requests WHERE project_id=? AND request_key=?",
                               (project_id, request_key)).fetchone()
            if prior is not None:
                if prior["request_digest"] != request_digest:
                    raise StateConflict("plan request key bound to another payload")
                return loads(prior["response_json"])
            latest = db.execute("SELECT * FROM studio_templates WHERE project_id=? AND template_id=? "
                                "ORDER BY revision DESC LIMIT 1",
                                (project_id, base_tpl.template_id)).fetchone()
            reused = False
            if latest is not None and latest["content_digest"] == content_digest:
                tpl = GenerationTemplate.from_json(latest["template_json"])
                created_at = latest["created_at"]
                reused = True
            else:
                if latest is None:
                    revision, parent = 1, None
                else:
                    revision = latest["revision"] + 1
                    parent = {"project_id": project_id, "kind": "template", "id": base_tpl.template_id,
                              "revision": latest["revision"], "digest": latest["digest"]}
                tpl = studio.plan(draft_input, project_id=project_id, revision=revision, parent=parent, **plan_kwargs)
                require(tpl.teacher.get("allow_remote") is False, "template teacher allow_remote must be false")
                validation = self._studio_template_validation(tpl)
                require(validation["valid"] is True, "generation template DAG validation failed")
                created_at = now
                db.execute("INSERT INTO studio_templates(project_id,template_id,revision,digest,dag_digest,"
                           "content_digest,template_json,source_json,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                           (project_id, tpl.template_id, tpl.revision, tpl.digest, validation["dag_digest"],
                            content_digest, tpl.to_json(), canonical(source_desc).decode(), created_at))
            self._validate_studio_source(project_id, tpl, source_version_id)
            response = loads(canonical(self._studio_template_response(
                project_id, tpl, source=source_desc, created_at=created_at,
                source_version_id=source_version_id,
                extra={"request_key": request_key, "reused_revision": reused})).decode())
            db.execute("INSERT INTO studio_plan_requests VALUES(?,?,?,?,?)",
                       (project_id, request_key, request_digest, canonical(response).decode(), now))
        return response

    def generation_studio_templates(self, project_id, *, limit=50):
        self.store.project(project_id)
        require(type(limit) is int and 1 <= limit <= 100, "invalid limit")
        from ..data.generation.studio import GenerationTemplate
        self._ensure_studio_ledger()
        with self._studio_ledger_db() as db:
            rows = db.execute(
                "SELECT t.* FROM studio_templates t JOIN (SELECT template_id,MAX(revision) AS mr "
                "FROM studio_templates WHERE project_id=? GROUP BY template_id) m "
                "ON t.template_id=m.template_id AND t.revision=m.mr WHERE t.project_id=? "
                "ORDER BY t.created_at DESC,t.template_id DESC LIMIT ?",
                (project_id, project_id, limit)).fetchall()
            total = db.execute("SELECT COUNT(*) AS n FROM studio_templates WHERE project_id=?",
                               (project_id,)).fetchone()["n"]
        items = []
        for r in rows:
            tpl = GenerationTemplate.from_json(r["template_json"])
            require(tpl.project_id == project_id and tpl.digest == r["digest"], "template digest drift")
            items.append(self._studio_template_summary(tpl, created_at=r["created_at"], source=loads(r["source_json"])))
        return {"scope": "GENERATION_TEMPLATE_LIST", "project_id": project_id, "templates": items,
                "total_revisions": total, "data_admission": "UNKNOWN", "training_authorized": False, "runnable": False}

    def generation_studio_template(self, project_id, template_id, *, revision=None):
        tpl, meta = self._load_studio_template(project_id, template_id, revision)
        return self._studio_template_response(project_id, tpl, source=meta["source"], created_at=meta["created_at"])

    def generation_studio_validate(self, project_id, template):
        from ..data.generation.studio import GenerationTemplate
        self.store.project(project_id)
        require(type(template) is dict, "template must be an object")
        tpl = GenerationTemplate.from_dict(template, verify_digest=True)
        require(tpl.project_id == project_id, "template project_id differs from path project")
        require(tpl.teacher.get("allow_remote") is False, "template teacher allow_remote must be false")
        validation = self._studio_template_validation(tpl)
        preview_info = self._generation_studio_instance(project_id).preview(tpl)
        return {"scope": "GENERATION_TEMPLATE_VALIDATION", "project_id": project_id,
                "template_id": tpl.template_id, "revision": tpl.revision,
                "digest": tpl.digest, "template_digest": tpl.digest, "dag_digest": validation["dag_digest"],
                "valid": validation["valid"], "validation": validation, "preview": preview_info,
                "data_admission": "UNKNOWN", "training_authorized": False, "runnable": False, "autostart": False}

    @staticmethod
    def _studio_public_state(result, mode_hint):
        raw_state = result.get("state") or "UNKNOWN"
        if raw_state == "PAUSED_AFTER_PILOT":
            return "PAUSED_AFTER_PILOT", True
        if raw_state == "FAILED" and result.get("failed_stage") == "pilot":
            return "PILOT_FAILED", False
        return str(raw_state), False

    def _studio_run_view(self, project_id, studio, result, row, *, mode_hint=None, executed=False, teacher_info=None):
        from ..data.generation.studio import GenerationTemplate
        from ..contracts import digest
        run_id = row["run_id"]
        tpl = GenerationTemplate.from_json(row["template_json"])
        public_state, deferred = self._studio_public_state(result, mode_hint)
        attempts = studio.attempts(run_id, project_id=project_id)
        compact_ba = []
        for ba in studio.batch_attempts(run_id, project_id=project_id):
            review = ba.get("review") or {}
            compact_ba.append({
                **{k: ba[k] for k in ("batch_attempt_id", "run_id", "batch_id", "seq", "run_attempt",
                                      "stage", "state", "prompt_digest", "request_digest",
                                      "result_digest", "created_at") if k in ba},
                "row_count": len(ba.get("rows") or []),
                "rejected_count": len(ba.get("rejected_items") or []),
                "findings_count": len(ba.get("findings") or []),
                "finding_codes": sorted({f.get("code") for f in (ba.get("findings") or [])[:100]
                                         if isinstance(f, dict) and isinstance(f.get("code"), str)})[:50],
                "review": {k: v for k, v in review.items()
                           if v is None or isinstance(v, (int, float, str, bool))},
                "provider_evidence_digest": digest(ba.get("provider_evidence") or {}),
            })
        return {
            "scope": "GENERATION_STUDIO_RUN", "project_id": project_id,
            "run_id": run_id, "run_key": row["run_key"], "mode": mode_hint,
            "state": public_state, "studio_state": result.get("state"), "hold": False,
            "paused_after_pilot": result.get("paused_after_pilot", public_state == "PAUSED_AFTER_PILOT"),
            "executed": bool(executed), "replayed": bool(result.get("replayed", False)),
            "production_deferred": deferred, "failed_stage": result.get("failed_stage"),
            "failed_batches": result.get("failed_batches") or [], "cancel_reason": result.get("cancel_reason"),
            "template_id": tpl.template_id, "template_revision": tpl.revision,
            "template_digest": tpl.digest, "dag_digest": row["dag_digest"],
            "execution_plan_digest": result.get("execution_plan_digest") or row.get("execution_plan_digest"),
            "orchestration": result.get("orchestration"), "namespace": row.get("namespace") or tpl.namespace,
            "attempt": result.get("attempt", row["current_attempt"]),
            "pilot": result.get("pilot"), "batches": result.get("batches") or [],
            "review": result.get("review"), "candidate": result.get("candidate"),
            "version_id": result.get("version_id"), "typed_ref": result.get("typed_ref"),
            "provenance": result.get("provenance"),
            "local_teacher": teacher_info if teacher_info is not None else self._generation_studio_teacher()[1],
            "attempts": attempts, "batch_attempts": compact_ba,
            "candidates": studio.candidates(run_id, project_id=project_id),
            "data_admission": "UNKNOWN", "training_authorized": False, "runnable": False, "autostart": False,
        }

    @staticmethod
    def _studio_error_envelope(exc):
        from .state import StateConflict
        if isinstance(exc, StateConflict):
            status_code, body = 409, {"detail": str(exc)}
        elif isinstance(exc, KeyError):
            status_code, body = 404, {"detail": "record not found"}
        elif isinstance(exc, FileNotFoundError):
            status_code, body = 404, {"detail": "local asset not found"}
        elif isinstance(exc, ValueError):
            body = {"detail": str(exc)}
            if getattr(exc, "factory_run_id", None) is not None:
                body["run_id"] = exc.factory_run_id
            if getattr(exc, "factory_request_key", None) is not None:
                body["request_key"] = exc.factory_request_key
            status_code = 400
        else:
            status_code = 500
            body = {"detail": str(exc) if str(exc) else type(exc).__name__}
        return {"__studio_error__": True, "status_code": status_code, "body": body,
                "error_type": type(exc).__name__}

    @staticmethod
    def _raise_studio_error_envelope(envelope):
        code = envelope.get("status_code", 500)
        body = envelope.get("body") or {"detail": envelope.get("detail") or "generation request failed previously"}
        raise GenerationStudioRequestError(code, body)

    def _studio_hold_response(self, project_id, studio, tpl, *, mode, run_key, teacher_info, reason_code,
                              source_version_id=None):
        validation = self._studio_template_validation(tpl)
        return {
            "scope": "GENERATION_STUDIO_RUN", "project_id": project_id, "run_id": None, "run_key": run_key,
            "mode": mode, "state": "HOLD", "studio_state": None, "hold": True, "paused_after_pilot": False,
            "execution_capability": "DISABLED", "hold_reason": reason_code, "reason_code": reason_code,
            "executed": False, "replayed": False, "production_deferred": False,
            "failed_stage": None, "failed_batches": [], "cancel_reason": reason_code,
            "template_id": tpl.template_id, "template_revision": tpl.revision,
            "template_digest": tpl.digest, "dag_digest": validation["dag_digest"],
            "attempt": 0, "pilot": None, "batches": [], "review": None, "candidate": None,
            "version_id": None, "typed_ref": None, "provenance": None, "source_version_id": source_version_id,
            "local_teacher": teacher_info, "attempts": [], "batch_attempts": [], "candidates": [],
            "data_admission": "UNKNOWN", "training_authorized": False, "runnable": False, "autostart": False,
        }

    def generation_studio_execute(self, project_id, *, template_id, expected_template_digest, run_key,
                                  request_key, mode, approved=False, allow_remote=False,
                                  template_revision=None, batch_ids=None, instructions=None,
                                  repair_mode=None, source_version_id=None):
        from ..contracts import canonical, digest
        from .state import StateConflict
        self.store.project(project_id)
        require(approved is True, "explicit approval required for generation execution")
        require(type(allow_remote) is bool, "allow_remote must be bool")
        require(mode in ("pilot", "batch"), "mode must be pilot or batch")
        require(type(run_key) is str and 1 <= len(run_key) <= 128 and run_key == run_key.strip(), "invalid run_key")
        require(type(request_key) is str and 1 <= len(request_key) <= 128 and request_key == request_key.strip(),
                "invalid request_key")
        require(self._studio_hex64(expected_template_digest), "expected_template_digest must be sha256 hex")
        require(batch_ids is None or (type(batch_ids) is list and 1 <= len(batch_ids) <= 80
                                      and len(set(batch_ids)) == len(batch_ids)
                                      and all(type(x) is str for x in batch_ids)), "invalid batch_ids")
        require(not batch_ids or mode == "batch", "batch_ids targeting requires batch mode")
        require(instructions is None or (type(instructions) is str and len(instructions) <= 2000),
                "invalid repair instructions")
        require(repair_mode is None or repair_mode in ("fill_failed", "regenerate_batch"), "invalid repair mode")
        tpl, _ = self._load_studio_template(project_id, template_id, template_revision)
        require(tpl.digest == expected_template_digest, "generation template changed; expected digest mismatch")
        if mode == "pilot":
            require(tpl.pilot["enabled"], "pilot is disabled in this GenerationTemplate")
        studio = self._generation_studio_instance(project_id)
        registry = self._dataset_registry(project_id)
        existing = self._studio_run_row_by_key(studio, project_id, run_key)
        bound_source = None
        if existing is not None:
            require(existing["template_digest"] == tpl.digest,
                    "run_key is bound to a different generation template digest")
            source_store = loads(existing["source_json"])
            bound_source = (source_store.get("info") or {}).get("version_id")
            require(source_version_id is None or source_version_id == bound_source,
                    "source_version_id differs from existing run binding")
        if batch_ids is not None:
            require(existing is not None, "targeted batch replay requires an existing run_key")
        source_arg = self._validate_studio_source(project_id, tpl, source_version_id)
        request_digest = digest({
            "project_id": project_id, "template_digest": tpl.digest, "run_key": run_key, "mode": mode,
            "batch_ids": batch_ids, "instructions": instructions, "repair_mode": repair_mode,
            "source_version_id": source_version_id, "allow_remote": allow_remote,
        })
        self._ensure_studio_ledger()
        _, teacher_info = self._generation_studio_teacher()
        with self._studio_exec_lock():
            now = self._studio_now()
            reconcile = None
            with self._studio_ledger_db(write=True) as db:
                prior = db.execute("SELECT * FROM studio_run_requests WHERE project_id=? AND request_key=?",
                                   (project_id, request_key)).fetchone()
                if prior is not None:
                    if prior["request_digest"] != request_digest or prior["run_key"] != run_key:
                        raise StateConflict("generation request_key bound to another payload")
                    if prior["response_json"] is not None:
                        stored = loads(prior["response_json"])
                        if isinstance(stored, dict) and stored.get("__studio_error__"):
                            self._raise_studio_error_envelope(stored)
                        return stored
                    # Never re-dispatch a previously claimed request_key with no recorded response.
                    ex = self._studio_run_row_by_key(studio, project_id, run_key)
                    if ex is not None and ex["state"] in {"COMPLETE", "FAILED", "CANCELLED", "PAUSED_AFTER_PILOT"}:
                        reconcile = ex
                    else:
                        raise StateConflict("prior generation request was interrupted or is still running; "
                                            "read run status before submitting a new request_key")
                else:
                    db.execute("INSERT INTO studio_run_requests VALUES(?,?,?,?,NULL,?)",
                               (project_id, request_key, request_digest, run_key, now))
            if reconcile is not None:
                result = studio.status(reconcile["run_id"], project_id=project_id)
                response = self._studio_run_view(project_id, studio, result, reconcile, mode_hint=mode,
                                                executed=False, teacher_info=teacher_info)
                response = loads(canonical(response).decode())
                with self._studio_ledger_db(write=True) as db:
                    db.execute("UPDATE studio_run_requests SET response_json=? WHERE project_id=? AND request_key=?",
                               (canonical(response).decode(), project_id, request_key))
                return response
            try:
                if allow_remote:
                    response = self._studio_hold_response(
                        project_id, studio, tpl, mode=mode, run_key=run_key, teacher_info=teacher_info,
                        reason_code="REMOTE_EXECUTION_DISABLED", source_version_id=source_version_id)
                else:
                    provider, teacher_info = self._generation_studio_teacher()
                    if provider is None:
                        reason = teacher_info.get("reason_code") or "LOCAL_TEACHER_NOT_CONFIGURED"
                        response = self._studio_hold_response(
                            project_id, studio, tpl, mode=mode, run_key=run_key, teacher_info=teacher_info,
                            reason_code=reason, source_version_id=source_version_id)
                        evidence = {"reason_code": reason, "template_digest": tpl.digest,
                                    "run_key": run_key, "request_key": request_key}
                        registry.record_data_experience(
                            project_id, method="generation_studio", outcome="BLOCKED",
                            condition=f"{mode} held before dispatch template={tpl.template_id}",
                            lesson="bind a real local ModelRef teacher provider; paid remote calls stay disabled and nothing was generated",
                            evidence_digest=digest(evidence), versions=[])
                    else:
                        if mode == "pilot":
                            # Official public pilot-only API; replays return zero new teacher calls.
                            if existing is None:
                                result = studio.run_pilot_only(
                                    tpl, run_key, project_id=project_id, provider=provider, approved=True,
                                    allow_remote=False, source=source_arg, registry=registry)
                            else:
                                result = studio.retry(existing["run_id"], project_id=project_id, provider=provider,
                                                      approved=True, allow_remote=False, registry=registry,
                                                      pilot_only=True)
                        else:
                            if batch_ids is not None:
                                result = studio.repair(existing["run_id"], project_id=project_id,
                                                       batch_ids=batch_ids, instructions=instructions,
                                                       mode=repair_mode, provider=provider, approved=True,
                                                       allow_remote=False, registry=registry)
                            elif existing is None:
                                result = studio.run(tpl, run_key, project_id=project_id, provider=provider,
                                                    approved=True, allow_remote=False, source=source_arg,
                                                    registry=registry, retry=False)
                            elif existing["state"] == "PAUSED_AFTER_PILOT":
                                result = studio.resume_after_pilot(
                                    existing["run_id"], project_id=project_id, provider=provider,
                                    approved=True, allow_remote=False, registry=registry)
                            else:
                                result = studio.retry(existing["run_id"], project_id=project_id, provider=provider,
                                                      approved=True, allow_remote=False, registry=registry)
                        executed = not bool(result.get("replayed", False))
                        run_id = result["run_id"]
                        row = self._studio_run_row_by_id(studio, project_id, run_id)
                        response = self._studio_run_view(project_id, studio, result, row, mode_hint=mode,
                                                        executed=executed, teacher_info=teacher_info)
                        response["source_version_id"] = source_version_id or bound_source
                response = loads(canonical(response).decode())
                with self._studio_ledger_db(write=True) as db:
                    db.execute("UPDATE studio_run_requests SET response_json=? WHERE project_id=? AND request_key=?",
                               (canonical(response).decode(), project_id, request_key))
                    if response.get("run_id") is not None:
                        db.execute("INSERT INTO studio_runs_meta VALUES(?,?,?,?,?) "
                                   "ON CONFLICT(project_id,run_key) DO UPDATE SET last_mode=excluded.last_mode,"
                                   "last_request_key=excluded.last_request_key,updated_at=excluded.updated_at",
                                   (project_id, run_key, mode, request_key, now))
                return response
            except Exception as exc:
                # Persist exact HTTP status + body against request_key; replay never re-executes.
                envelope = self._studio_error_envelope(exc)
                with self._studio_ledger_db(write=True) as db:
                    db.execute("UPDATE studio_run_requests SET response_json=? WHERE project_id=? AND request_key=?",
                               (canonical(envelope).decode(), project_id, request_key))
                raise GenerationStudioRequestError(envelope["status_code"], envelope["body"]) from exc

    def generation_studio_runs(self, project_id, *, limit=20):
        self.store.project(project_id)
        require(type(limit) is int and 1 <= limit <= 100, "invalid limit")
        studio = self._generation_studio_instance(project_id)
        rows = self._studio_ro_query(studio, "SELECT * FROM gen_runs WHERE project_id=? "
                                            "ORDER BY created_at DESC,run_key DESC LIMIT ?", (project_id, limit))
        self._ensure_studio_ledger()
        views = []
        for r in rows:
            with self._studio_ledger_db() as db:
                meta = db.execute("SELECT last_mode FROM studio_runs_meta WHERE project_id=? AND run_key=?",
                                  (project_id, r["run_key"])).fetchone()
            mode_hint = meta["last_mode"] if meta is not None else None
            result = studio.status(r["run_id"], project_id=project_id)
            views.append(self._studio_run_view(project_id, studio, result, dict(r),
                                               mode_hint=mode_hint, executed=False))
        return {"scope": "GENERATION_STUDIO_RUN_LIST", "project_id": project_id, "runs": views,
                "local_teacher": self._generation_studio_teacher()[1],
                "data_admission": "UNKNOWN", "training_authorized": False, "runnable": False}

    def generation_studio_run_detail(self, project_id, run_id):
        self.store.project(project_id)
        studio = self._generation_studio_instance(project_id)
        row = self._studio_run_row_by_id(studio, project_id, run_id)
        self._ensure_studio_ledger()
        with self._studio_ledger_db() as db:
            meta = db.execute("SELECT last_mode FROM studio_runs_meta WHERE project_id=? AND run_key=?",
                              (project_id, row["run_key"])).fetchone()
        result = studio.status(run_id, project_id=project_id)
        return self._studio_run_view(project_id, studio, result, row,
                                     mode_hint=meta["last_mode"] if meta else None, executed=False)

    def _studio_candidate_link_map(self, project_id, studio):
        # Reconcile PENDING journal entries via official public API before reading gen_publications.
        studio.reconcile(project_id=project_id)
        journals = self._studio_ro_query(
            studio, "SELECT run_id,state,version_id,attempt_no,updated_at FROM gen_publications WHERE project_id=?",
            (project_id,))
        run_keys = {r["run_id"]: r["run_key"] for r in
                    self._studio_ro_query(studio, "SELECT run_id,run_key FROM gen_runs WHERE project_id=?", (project_id,))}
        refs_by_vid = {}
        for run_id, run_key in run_keys.items():
            for c in studio.candidates(run_id, project_id=project_id):
                if c.get("version_id"):
                    refs_by_vid.setdefault(c["version_id"], []).append({
                        "run_id": run_id, "run_key": run_key, "attempt": c.get("attempt"),
                        "run_state": c.get("run_state"), "candidate_state": c.get("state"),
                        "complete": c.get("complete"), "published": c.get("published"),
                    })
        journals_by_vid = {}
        for j in journals:
            if j["version_id"]:
                journals_by_vid.setdefault(j["version_id"], []).append(j)

        def meta_for(vid):
            refs = refs_by_vid.get(vid, [])
            js = journals_by_vid.get(vid, [])
            states = sorted({j["state"] for j in js})
            # Green COMPLETE requires a PUBLISHED journal row AND a matching COMPLETE attempt candidate
            # on the very same run_id for this exact version_id. Physical registry records are never hidden.
            linked_complete = any(
                j["state"] == "PUBLISHED" and any(
                    r["run_id"] == j["run_id"] and r.get("run_state") == "COMPLETE" and r.get("complete")
                    for r in refs)
                for j in js)
            if linked_complete:
                publication_state = "PUBLISHED"
                complete, published, orphaned = True, True, False
            else:
                if "ORPHANED" in states or not states:
                    publication_state = "ORPHANED"
                elif "PENDING" in states:
                    publication_state = "PENDING"
                else:
                    publication_state = "ABANDONED" if "ABANDONED" in states else "ORPHANED"
                complete, published, orphaned = False, False, True
            return {
                "publication_state": publication_state, "complete": complete,
                "published": published, "orphaned": orphaned, "in_registry": True,
                "journal_states": states, "attempt_refs": refs,
                "journal_refs": [{"run_id": j["run_id"], "run_key": run_keys.get(j["run_id"]),
                                  "state": j["state"], "publication_state": j["state"],
                                  "attempt_no": j["attempt_no"], "updated_at": j["updated_at"]} for j in js],
            }

        return meta_for

    def generation_studio_candidates(self, project_id):
        self.store.project(project_id)
        registry = self._dataset_registry(project_id)
        studio = self._generation_studio_instance(project_id)
        meta_for = self._studio_candidate_link_map(project_id, studio)
        items = []
        for x in registry.list_typed(project_id, 100):
            if x["asset"]["role"] != "FIT" or "generation-studio" not in (x.get("tags") or ()):
                continue
            items.append({**x, **meta_for(x["version_id"])})
        return {"scope": "GENERATION_STUDIO_CANDIDATE_LIST", "project_id": project_id,
                "candidates": items, "count": len(items),
                "data_admission": "UNKNOWN", "training_authorized": False, "runnable": False}

    def generation_studio_candidate(self, project_id, version_id):
        require(self._studio_hex64(version_id), "invalid version_id")
        registry = self._dataset_registry(project_id)
        studio = self._generation_studio_instance(project_id)
        asset = registry.load_typed(project_id, version_id)
        require(asset.role == "FIT", "candidate must be FIT")
        meta_for = self._studio_candidate_link_map(project_id, studio)
        return {**registry.get_typed(project_id, version_id, limit=10), **meta_for(version_id)}

    def generation_studio_candidate_export(self, project_id, version_id, view="FIT_SUPERVISION"):
        require(self._studio_hex64(version_id), "invalid version_id")
        require(view in ("FIT_SUPERVISION", "FIT_PROMPTS_ONLY"), "invalid candidate export view")
        registry = self._dataset_registry(project_id)
        asset = registry.load_typed(project_id, version_id)
        require(asset.role == "FIT", "candidate must be FIT")
        return registry.export_typed(project_id, version_id, view)

    def dataset_register(self,project_id,name,schema,*,path=None,plan_id=None,tags=None,parents=None):
        from ..data.quality import parse_fit
        require(bool(path)!=bool(plan_id),"select exactly one file or generation plan")
        registry=self._dataset_registry(project_id)
        opts=dict(name=name,schema=schema,tags=tags,parents=parents)
        if path:return registry.register_file(project_id,self._candidate_source(project_id,path),**opts)
        source=self._dataset_builder(project_id).export(project_id,plan_id)
        require(source["schema"]==schema,"generation schema mismatch")
        return registry.register(project_id,parse_fit(source["jsonl"].encode()),source={"kind":"GENERATION_PLAN","plan_id":plan_id,"source_sha256":source["sha256"]},**opts)

    def data_columns(self,project_id,path):
        from ..data.intake import describe
        return describe(self._candidate_source(project_id,path))

    def data_map(self,project_id,path,**options):
        from ..data.intake import mapped
        return mapped(self._candidate_source(project_id,path),**options)[0]

    def data_convert(self,project_id,path,**options):
        from ..data.intake import convert
        return convert(self._candidate_source(project_id,path),self.root/"dataset-candidates"/project_id,**options)

    def knowledge_search(self,project_id,path,query,limit=5):
        self.store.project(project_id)
        from ..data.knowledge import search_document
        return search_document(self.asset(path),query,limit)

    def data_quality(self,project_id,schema,*,path=None,plan_id=None,near_threshold=.85,check_language=True,repairs=None,expected_report=None,expected_source=None):
        from ..data.quality import read_fit,parse_fit,assess,save_screened
        require(bool(path)!=bool(plan_id),"select exactly one FIT file or generation plan")
        if plan_id:
            source=self._dataset_builder(project_id).export(project_id,plan_id)
            require(source["schema"]==schema,"generation schema mismatch")
            rows,sha=parse_fit(source["jsonl"].encode()),source["sha256"]
        else:
            rows,sha=read_fit(self._candidate_source(project_id,path))
        require(not repairs or expected_source is not None,"bind repair to a screened source")
        require(expected_source is None or expected_source==sha,"quality source changed; screen again")
        report,clean=assess(rows,schema,source_sha256=sha,near_threshold=near_threshold,check_language=check_language,repairs=repairs)
        if expected_report is not None:
            return save_screened(report,clean,self.root/"dataset-candidates"/project_id,expected_report)
        return report

    def data_preview(self,project_id,path,role=None,limit=20):
        self.store.project(project_id)
        # Only explicitly chosen approved local file. No background corpus discovery.
        inventory=import_jsonl(self._candidate_source(project_id,path),namespace_id="application")
        return {"preview":preview(inventory,role,limit),"report":inventory["report"],
                "duplicates":inventory["duplicates"],"groups":inventory["groups"],
                "data_admission":"UNKNOWN"}

    def _dataset_builder(self,project_id):
        self.store.project(project_id)
        from ..data.generation.builder import DatasetBuilder
        return DatasetBuilder(self.root/"dataset-builder.sqlite3")

    def dataset_plan(self,project_id,domain,brief,schema,direction,count,batch_size,max_tokens):
        from ..data.generation.builder import configured_teacher
        adapter,enabled=configured_teacher()
        r=self._dataset_builder(project_id).plan(project_id,domain,brief,schema,direction,count,batch_size,max_tokens,adapter)
        return {**r,"remote_configured":enabled}

    def dataset_demand_plan(self,project_id,domain,brief,schema,recipe,strata,budget,batch_size,max_tokens,existing_path=None,*,methods=None,seed_path=None,knowledge_path=None,knowledge_query=None,include_context=False):
        from ..data.generation.builder import configured_teacher
        adapter,enabled=configured_teacher()
        builder=self._dataset_builder(project_id)
        existing=self._candidate_source(project_id,existing_path) if existing_path else None
        seed=self._candidate_source(project_id,seed_path) if seed_path else None
        knowledge=self.asset(knowledge_path) if knowledge_path else None
        r=builder.plan_demand(project_id,domain,brief,schema,recipe,strata,budget,batch_size,max_tokens,adapter,existing,methods=methods,seed_path=seed,knowledge_path=knowledge,knowledge_query=knowledge_query,include_context=include_context)
        return {**r,"remote_configured":enabled}

    def dataset_feedback(self,project_id,plan_id,*,existing_path=None,budget=20,near_threshold=.85,check_language=True,repairs=None,expected_source=None,expected_feedback=None,retry=False,stop=False):
        from ..data.generation.builder import configured_teacher
        from ..data.generation.iteration import feedback,commit,committed_feedback
        adapter,enabled=configured_teacher()
        builder=self._dataset_builder(project_id)
        root=self.root/"dataset-candidates"/project_id
        saved=committed_feedback(builder,project_id,plan_id,root)
        if saved is not None:
            if expected_feedback is None:return saved
            require(expected_feedback==saved["feedback_id"],"iteration feedback changed")
            return commit(builder,project_id,plan_id,adapter,root,expected_feedback=expected_feedback,retry=retry,stop=stop)
        existing=self._candidate_source(project_id,existing_path) if existing_path else None
        opts=dict(existing=existing,budget=budget,near_threshold=near_threshold,check_language=check_language,repairs=repairs,expected_source=expected_source)
        if expected_feedback is None:return feedback(builder,project_id,plan_id,adapter,**opts)
        return commit(builder,project_id,plan_id,adapter,self.root/"dataset-candidates"/project_id,expected_feedback=expected_feedback,retry=retry,stop=stop,**opts)

    def dataset_window(self,project_id,plan_id,start,max_batches,approved):
        from ..data.generation.builder import configured_teacher
        adapter,enabled=configured_teacher()
        r=self._dataset_builder(project_id).advance_window(project_id,plan_id,start,max_batches,adapter,approved=approved,remote_configured=enabled)
        return {**r,"remote_configured":enabled}

    def dataset_status(self,project_id,plan_id):
        from ..data.generation.builder import configured_teacher
        _,enabled=configured_teacher()
        return {**self._dataset_builder(project_id).status(project_id,plan_id),"remote_configured":enabled}

    def dataset_advance(self,project_id,plan_id,index,approved):
        from ..data.generation.builder import configured_teacher
        adapter,enabled=configured_teacher()
        r=self._dataset_builder(project_id).advance(project_id,plan_id,index,adapter,approved=approved,remote_configured=enabled)
        return {**r,"remote_configured":enabled}

    def dataset_export(self,project_id,plan_id):
        return self._dataset_builder(project_id).export(project_id,plan_id)

    def discover_data_sources(self,project_id,provider,query="",source="zh",target="my",limit=10):
        self.store.project(project_id)
        from ..data.sources import discover
        return discover(provider,query,source,target,limit)

    def data_search(self,project_id,path,query,direction,limit=5,exclude_group=None):
        self.store.project(project_id)
        from ..data.retrieval import search_fit
        return search_fit(self._candidate_source(project_id,path),query,direction,limit=limit,exclude_group=exclude_group)

    def experience_library(self,project_id,method=None,outcome=None):
        self.store.project(project_id)
        from ..contracts.experience import query_experiences
        from ..contracts.extension_sdk import extension_catalog
        return {"experience":query_experiences(method=method,outcome=outcome),"sdk":extension_catalog(),
                "runnable":False,"training_authorized":False}

    def studio_experience(self,project_id,domain,goals,*,model_path=None,**constraints):
        from ..contracts.experience import experiences_for_proposal
        proposal=self.studio_proposal(project_id,domain,goals,**constraints)
        report={"proposal":proposal,"advice":experiences_for_proposal(proposal),"runnable":False}
        if model_path is not None:
            from ..contracts.advisor import advise_goal
            import importlib.util
            inspection=self.model_structure(project_id,model_path,constraints.get("available_bytes"))
            if importlib.util.find_spec("torch") is not None:
                from ..adapters.quantization.backends import backend_matrix
                backend=backend_matrix()
            else:
                backend={"scope":"BACKEND_METADATA_ONLY","cpu_engine":None,"native_runtime":"UNAVAILABLE"}
            report["model_advice"]=advise_goal(domain,goals,inspection=inspection,backend=backend,
                                                teacher_available=None,**constraints)
            report["inspection"]=inspection
        return report

    def _artifact_index(self,project_id,root):
        self.store.project(project_id)
        from ..models.registry.artifacts import ArtifactRegistry
        return ArtifactRegistry(self.root/"artifact-index.sqlite3",self.asset(root))

    def artifact_catalog(self,project_id,root):
        return self._artifact_index(project_id,root).catalog(project_id)

    def artifact_register(self,project_id,root,path,kind,**lineage):
        reg=self._artifact_index(project_id,root)
        record=reg.register(project_id,self.asset(path),kind,**lineage)
        return {"scope":"ARTIFACT_REGISTRATION","record":record,"runnable":False}

    def artifact_status(self,project_id,root,asset_id):
        reg=self._artifact_index(project_id,root)
        # Enforce selected root also for metadata lookups.
        require(any(r["asset_id"]==asset_id for r in reg.catalog(project_id)["records"]),
                "asset outside selected root")
        return {"scope":"ARTIFACT_STATUS","record":reg.status(project_id,asset_id),
                "lineage":reg.lineage(project_id,asset_id),"runnable":False}

    def method_catalog(self,project_id):
        self.store.project(project_id)
        from ..contracts.method_pool import catalog
        return catalog()

    def method_form_contract(self,project_id):
        self.store.project(project_id)
        from ..contracts.methods import form_contract
        return form_contract()

    def method_presets(self,project_id,method_id=None):
        self.store.project(project_id)
        from ..contracts.methods import builtin_presets
        return {"items":[item.to_dict() for item in builtin_presets(project_id,method_id)],
                "runnable":False,"training_authorized":False}

    def method_schema(self,project_id,method_revision,preset=None,overrides=None,context=None):
        self.store.project(project_id)
        from ..contracts.methods import method_schema
        return method_schema(method_revision,preset,overrides=overrides,project_id=project_id,context=context)

    def effective_config(self,project_id,recipe,device,**options):
        self.store.project(project_id)
        from ..adapters.training.config import compile_effective_config
        return compile_effective_config(recipe,device,project_id=project_id,**options).to_dict()

    def verify_consumption(self,effective_config,**options):
        from .extension_sdk import verify_backend_consumption
        return verify_backend_consumption(effective_config,**options).to_dict()

    def _evaluation_store(self):
        if self.__dict__.get("_r6_eval_store") is None:
            from ..evaluation.protocol import EvaluationProtocolStore
            self.__dict__["_r6_eval_store"]=EvaluationProtocolStore(self.root/"evaluation-protocols.sqlite3")
        return self.__dict__["_r6_eval_store"]

    def eval_form_contract(self,project_id):
        self.store.project(project_id)
        from ..evaluation.protocol import eval_form_contract
        return eval_form_contract()

    def eval_schema(self,project_id,eval_method,selection_policy=None):
        self.store.project(project_id)
        from ..evaluation.protocol import eval_method_schema
        return eval_method_schema(eval_method,selection_policy,project_id=project_id)

    def eval_source_draft(self,project_id,source,**options):
        self.store.project(project_id)
        from ..evaluation.protocol import draft_eval_method_from_source
        return draft_eval_method_from_source(source,project_id=project_id,**options)

    def eval_save_protocol(self,project_id,eval_method,selection_policy=None,**options):
        self.store.project(project_id)
        from ..evaluation.protocol import eval_method_from_draft,selection_policy_from_draft
        method=eval_method_from_draft(eval_method,project_id=project_id)
        policy=selection_policy_from_draft(selection_policy,project_id=project_id) if selection_policy is not None else None
        return self._evaluation_store().save_protocol(method,policy,**options)

    def eval_protocols(self,project_id,cursor=None,limit=50):
        self.store.project(project_id)
        return self._evaluation_store().list_protocols(project_id,cursor=cursor,limit=limit)

    def template_validate(self,project_id,template,strict=True):
        self.store.project(project_id)
        from ..contracts.template_graph import validate_template
        return validate_template(template,strict=strict)

    def r41_template_preview(self,project_id):
        self.store.project(project_id)
        import json
        from ..contracts.template_graph import template_from_r41,compile_template
        path=Path(__file__).resolve().parents[3]/"docs"/"implementation"/"0.1.0"/"R6"/"r41.json"
        fixture=json.loads(path.read_text(encoding="utf-8"))
        template=template_from_r41(fixture)
        return {"template":template.to_dict(),"compiled":compile_template(template).to_dict(),
                "autostart":False,"training_admitted":False,"scope":"PLANNING_FIXTURE_ONLY"}

    def _revision_store(self):
        if self.__dict__.get("_r6_revision_store") is None:
            from ..contracts.revisions import RevisionStore
            self.__dict__["_r6_revision_store"]=RevisionStore(self.root/"r6-revisions.sqlite3")
        return self.__dict__["_r6_revision_store"]

    def template_save(self,project_id,template,expected_revision=None):
        self.store.project(project_id)
        # Independent review (R4 05B P3): the server is the authoritative gate, so a template
        # with error-level diagnostics is refused at save time, not only at compile time.
        from ..contracts.recipe import FieldError
        from ..contracts.template_graph import validate_template
        verdict=validate_template(template)
        if verdict.get("valid") is not True:
            errors=verdict.get("errors") or verdict.get("diagnostics") or [
                {"field":"template","reason":"template failed validation","code":"TEMPLATE_INVALID"}]
            raise FieldError("template","模板校验未通过，拒绝保存；请先修正错误",
                             code="TEMPLATE_VALIDATION_FAILED",details=errors)
        return self._revision_store().save("template",project_id,template,expected_revision=expected_revision).to_dict()

    def template_list(self,project_id,cursor=None,limit=50,filter=None):
        self.store.project(project_id)
        return self._revision_store().list("template",project_id,cursor=cursor,limit=limit,filter=filter)

    def template_get(self,project_id,template_id,revision=None):
        self.store.project(project_id)
        return self._revision_store().get("template",project_id,template_id,revision=revision)

    def method_save(self,project_id,method_revision,expected_revision=None):
        self.store.project(project_id)
        return self._revision_store().save("method",project_id,method_revision,expected_revision=expected_revision).to_dict()

    def method_list(self,project_id,cursor=None,limit=50,filter=None):
        self.store.project(project_id)
        return self._revision_store().list("method",project_id,cursor=cursor,limit=limit,filter=filter)

    def method_get(self,project_id,method_id,revision=None):
        self.store.project(project_id)
        return self._revision_store().get("method",project_id,method_id,revision=revision)

    def preset_save(self,project_id,preset,expected_revision=None):
        self.store.project(project_id)
        return self._revision_store().save("preset",project_id,preset,expected_revision=expected_revision).to_dict()

    def preset_list(self,project_id,cursor=None,limit=50,filter=None):
        self.store.project(project_id)
        return self._revision_store().list("preset",project_id,cursor=cursor,limit=limit,filter=filter)

    def preset_get(self,project_id,preset_id,revision=None):
        self.store.project(project_id)
        return self._revision_store().get("preset",project_id,preset_id,revision=revision)

    def method_source_draft(self,project_id,source,**options):
        self.store.project(project_id)
        from ..contracts.methods import draft_method_from_source
        return draft_method_from_source(source,project_id=project_id,**options)

    def method_preflight(self,project_id,method_id,**options):
        self.store.project(project_id)
        from ..contracts.method_pool import preflight
        return preflight(method_id,**options)

    def demand_templates(self,project_id):
        self.store.project(project_id)
        from ..contracts.demand import templates,requirement_catalog
        return {"templates":templates(),"requirements":requirement_catalog(),"training_authorized":False}

    def derive_demand(self,project_id,domain,preset,directions,scale=1,brief=None,proposal=None,recipe_raw=None):
        self.store.project(project_id)
        from ..contracts.demand import derive_requirements,derive_proposal
        require(proposal is None or recipe_raw is None,"choose one demand source")
        args=dict(domain=domain,preset=preset,directions=directions,scale=scale,brief=brief)
        if proposal is not None:return derive_proposal(proposal,**args)
        recipe=teacher_assisted_lora() if recipe_raw is None else RecipeDefinition.from_json(recipe_raw)
        return derive_requirements(recipe,**args)

    def studio_proposal(self,project_id,domain,goals,**constraints):
        self.store.project(project_id)
        from ..contracts.studio import plan_goal
        return plan_goal(domain,goals,**constraints)

    # ------------------------------------------------------------------
    # R4.5 T05A Studio template catalog / resolve / plan-preflight wrappers.
    # Additive, stateless and observation-only: never starts a run, calls a
    # teacher, allocates a GPU or grants execution/training authority.
    # ------------------------------------------------------------------

    def studio_templates(self,project_id):
        self.store.project(project_id)
        from ..contracts import digest
        from ..contracts.studio import list_templates,TEMPLATE_VERSION
        body={"scope":"STUDIO_TEMPLATES","template_format_version":TEMPLATE_VERSION,
              "templates":list_templates(),"runnable":False,"training_authorized":False}
        return {**body,"catalog_digest":digest(body)}

    def studio_resolve_template(self,project_id,template_id="teacher-assisted-lora",
                                overrides=None,*,version=None,model_ref=None,data_refs=None):
        self.store.project(project_id)
        _studio_validate_bindings(self,project_id,model_ref=model_ref,data_refs=data_refs)
        from ..contracts.studio import resolve_template
        resolved=resolve_template(template_id,{} if overrides is None else overrides,
                                  version=version,model_ref=model_ref,data_refs=data_refs)
        return {**resolved.to_dict(),"scope":"STUDIO_TEMPLATE_RESOLUTION","project_id":project_id}

    def studio_plan_preflight(self,project_id,template_id="teacher-assisted-lora",
                              overrides=None,*,version=None,model_ref=None,data_refs=None,
                              expected_snapshot_digest=None,expected_plan_digest=None):
        self.store.project(project_id)
        _studio_validate_bindings(self,project_id,model_ref=model_ref,data_refs=data_refs)
        receipt=self.plan_preflight(template_id=template_id,
            overrides={} if overrides is None else overrides,project_id=project_id,
            version=version,model_ref=model_ref,data_refs=data_refs,
            expected_snapshot_digest=expected_snapshot_digest,
            expected_plan_digest=expected_plan_digest)
        binding={"kind":"studio","template_id":template_id,
                 "version":version,"overrides":_jsonable({} if overrides is None else overrides),
                 "model_ref":_jsonable(model_ref),"data_refs":_jsonable(data_refs),
                 "plan_digest":receipt.get("plan_digest"),
                 "model_path":(receipt.get("bindings") or {}).get("model_path"),
                 "route":(receipt.get("bindings") or {}).get("route"),
                 "dtype":(receipt.get("bindings") or {}).get("dtype")}
        _persist_issued_preflight(self,project_id,receipt,binding)
        return receipt

    # ------------------------------------------------------------------
    # R4.5 T06B project-scoped evidence-bounded parameter advice & apply.
    # Structured records, query-condition defaults and trusted_receipts are
    # derived ONLY from this service's persisted project receipts; client
    # trusted_receipts / raw structured_records / authority flags never accepted.
    # Observation / new T01 snapshot only: never executes training or grants
    # run authority, never mutates the original proposal.
    # ------------------------------------------------------------------

    def studio_parameter_advice(self,project_id,*,conditions=None,model=None,directions=None,
                                backend=None,data_distribution=None,budget=None,proposal=None,
                                template_id="teacher-assisted-lora",base_overrides=None,overrides=None,
                                version=None,model_ref=None,data_refs=None,run_id=None,**extra):
        return _studio_parameter_advice(self,project_id,conditions=conditions,model=model,
            directions=directions,backend=backend,data_distribution=data_distribution,
            budget=budget,proposal=proposal,template_id=template_id,base_overrides=base_overrides,
            overrides=overrides,version=version,model_ref=model_ref,data_refs=data_refs,
            run_id=run_id,_extra=extra)

    def studio_parameter_suggestion_apply(self,project_id,*,accepted=False,suggestion_ids=None,
                                          suggestion_id=None,advice_digest=None,advice=None,
                                          advice_context=None,proposal=None,conditions=None,
                                          model=None,directions=None,backend=None,data_distribution=None,
                                          budget=None,template_id="teacher-assisted-lora",
                                          base_overrides=None,overrides=None,version=None,
                                          model_ref=None,data_refs=None,run_id=None,
                                          edited_overrides=None,prior_preflight_digest=None,
                                          run_preflight=False,**extra):
        return _studio_parameter_suggestion_apply(self,project_id,accepted=accepted,
            suggestion_ids=suggestion_ids,suggestion_id=suggestion_id,advice_digest=advice_digest,
            advice=advice,advice_context=advice_context,proposal=proposal,conditions=conditions,
            model=model,directions=directions,backend=backend,data_distribution=data_distribution,
            budget=budget,template_id=template_id,base_overrides=base_overrides,overrides=overrides,
            version=version,model_ref=model_ref,data_refs=data_refs,run_id=run_id,
            edited_overrides=edited_overrides,prior_preflight_digest=prior_preflight_digest,
            run_preflight=run_preflight,_extra=extra)

    def persist_parameter_evidence_receipt(self,project_id,receipt):
        """Python-only immutable persistence of a verified run/evaluation evidence envelope.

        Never exposed via HTTP: trust comes from server-side persisted storage only.
        """
        self.store.project(project_id)
        _,_,_=_t06b_validate_evidence_envelope(receipt,project_id)
        ev_dir=_t06b_evidence_dir(self,project_id)
        ev_dir.mkdir(parents=True,exist_ok=True)
        path=ev_dir/(receipt["evidence_receipt_digest"]+".json")
        raw=canonical(_jsonable(receipt))
        if path.exists():
            existing=_read_canonical_json(path,max_bytes=2*1024*1024,inside=ev_dir)
            require(canonical(existing)==raw,"persisted parameter evidence collision")
        else:
            _atomic_write_json(path,receipt,exclusive=True)
        return _jsonable(receipt)

    def recipe(self,raw=None,*,revision=None,overrides=None):
        recipe=teacher_assisted_lora() if raw is None else RecipeDefinition.from_json(raw)
        if revision is not None: recipe=recipe.clone(revision,overrides or {})
        return {"recipe":loads(recipe.canonical_json),"identity":recipe.identity,
                "order":recipe.order,"runnable":False,"qualification":"PENDING"}

    @staticmethod
    def _check_native_runtime():
        import importlib.util
        from .state import StateConflict
        if any(importlib.util.find_spec(n) is None for n in ("torch","transformers","trl","peft")):
            raise StateConflict("native CPU runtime unavailable")

    def fixture_plan(self,project_id,raw=None,overrides=None,selection_id=None):
        self._check_native_runtime()
        from .fixture import prepare_fixture
        return prepare_fixture(self,project_id,raw,overrides,selection_id)

    def run_fixture(self,project_id,request_key,raw=None,overrides=None,expected_plan_id=None,selection_id=None):
        self._check_native_runtime()
        from .fixture import execute_fixture
        return execute_fixture(self,project_id,request_key,raw,overrides,expected_plan_id,selection_id)

    def stage_result(self,run_id,stage_id):
        import hashlib
        row=self.store.run(run_id)
        receipt=next((s["receipt"] for s in row["stages"] if s["stage_id"]==stage_id),None)
        if receipt is None:raise KeyError("stage not found")
        is_dag=self.store.dag_run(run_id,required=False) is not None
        if not is_dag:
            # Legacy runs (test_worker / fixture / df13 / native_fixture): exact original path.
            root=(self.root/"runs"/row["id"]).resolve(strict=True)
            require(root.is_relative_to(self.root),"run root drift")
            path=(root/receipt["path"]).resolve(strict=True)
            require(path.is_relative_to(root) and path.is_file(),"stage artifact unavailable")
            raw=path.read_bytes()
            require(len(raw)==receipt["bytes"] and hashlib.sha256(raw).hexdigest()==receipt["sha256"],"stage artifact changed")
            return {"stage_id":stage_id,"receipt":receipt,"result":loads(raw.decode())}
        from .state import verify_task_receipt_artifact
        art=receipt.get("artifact") if isinstance(receipt.get("artifact"),dict) else {}
        has_file_path=isinstance(art.get("path"),str) and bool(art.get("path"))
        if not has_file_path:
            # DAG external/human task receipts have no local artifact file: return
            # verified outputs directly (never KeyError->404 on artifact.path).
            if not verify_task_receipt_artifact(self.root/"runs"/row["id"],run_id,row["plan_id"],
                                                stage_id,receipt):
                raise StateConflict("task receipt integrity verification failed")
            return {"stage_id":stage_id,"receipt":receipt,"result":receipt.get("outputs"),
                    "outputs":receipt.get("outputs"),"source":receipt.get("source")}
        root=(self.root/"runs"/row["id"]).resolve(strict=True)
        require(root.is_relative_to(self.root),"run root drift")
        path=(root/art["path"]).resolve(strict=True)
        require(path.is_relative_to(root) and path.is_file(),"stage artifact unavailable")
        raw=path.read_bytes()
        require(len(raw)==art["bytes"] and hashlib.sha256(raw).hexdigest()==art["sha256"],"stage artifact changed")
        return {"stage_id":stage_id,"receipt":receipt,"result":loads(raw.decode())}

    def run_status(self,run_id):
        self.store.reconcile()
        if self.store.dag_run(run_id,required=False) is not None:
            return _dag_run_view(self,run_id)
        return self.store.run(run_id)

    def cancel_run(self,run_id):
        if self.store.dag_run(run_id,required=False) is not None:
            self.store.cancel_dag_run(run_id)
            return _dag_run_view(self,run_id)
        self.store.request_cancel(run_id)
        return self.store.run(run_id)

    def evaluate_fixture_candidates(self,project_id,max_new_tokens):
        self._check_native_runtime()
        from .selection import evaluate_fixture_candidates
        return evaluate_fixture_candidates(self,project_id,max_new_tokens)

    def confirm_fixture_pair(self,project_id,assessment_digest,teacher_id,student_id,approved):
        require(approved is True,"explicit pair confirmation required")
        return self.store.save_confirmed_selection(project_id,assessment_digest,teacher_id,student_id)

    def model_structure(self,project_id,path,available_bytes=None):
        self.store.project(project_id)
        from ..models.inspector import inspect_structure
        return inspect_structure(self.asset(path),available_bytes=available_bytes)

    def model_preflight(self,project_id,path,role):
        self.store.project(project_id)
        from ..models.selection.local_runtime import preflight
        return preflight(self.asset(path),role)

    def local_dev_plan(self,project_id,teacher,student,dev,max_new_tokens):
        from .local_dev import prepare_local_dev
        return prepare_local_dev(self,project_id,teacher,student,dev,max_new_tokens)

    def run_local_dev(self,project_id,teacher,student,dev,max_new_tokens,expected_plan_id,request_key,approved):
        from .local_dev import execute_local_dev
        return execute_local_dev(self,project_id,teacher,student,dev,max_new_tokens,expected_plan_id,request_key,approved)

    # ------------------------------------------------------------------
    # R4.5 T02B unified model & backend preflight (CPU-cold-start safe).
    # Observation only: never downloads, calls a teacher, allocates a GPU,
    # persists run authority or executes any training backend.
    # ------------------------------------------------------------------

    def plan_preflight(self,plan=None,*,project_id=None,model_path=None,template_id=None,
                       overrides=None,dtype=None,route=None,renderer=None,target_modules=None,
                       max_length=None,tokenizer=None,sample_rows=None,output_dir=None,
                       environment=None,expected_plan_digest=None,expected_preflight_digest=None,
                       inputs=None,adapters=None,namespace=None,available_ram_bytes=None,
                       available_vram_bytes=None,free_disk_bytes=None,version=None,model_ref=None,
                       data_refs=None,expected_snapshot_digest=None,snapshot=None):
        if project_id is not None:
            self.store.project(project_id)
        guard=None
        if self.approved_roots:
            def guard(path):
                return str(self.asset(str(path)))
        env=dict(environment) if isinstance(environment,dict) else environment
        overrides_env={}
        if available_ram_bytes is not None:overrides_env["available_ram_bytes"]=available_ram_bytes
        if available_vram_bytes is not None:
            overrides_env["available_vram_bytes"]=available_vram_bytes
            overrides_env["free_vram_bytes"]=available_vram_bytes
        if free_disk_bytes is not None:overrides_env["free_disk_bytes"]=free_disk_bytes
        if overrides_env:
            env=dict(env) if isinstance(env,dict) else {}
            env.update(overrides_env)
        return evaluate_plan_preflight(plan,project_id=project_id,model_path=model_path,
            template_id=template_id,overrides=overrides,dtype=dtype,route=route,renderer=renderer,
            target_modules=target_modules,max_length=max_length,tokenizer=tokenizer,
            sample_rows=sample_rows,output_dir=output_dir or str(self.root),environment=env,
            expected_plan_digest=expected_plan_digest,
            expected_preflight_digest=expected_preflight_digest,inputs=inputs,adapters=adapters,
            namespace=namespace,path_guard=guard,version=version,model_ref=model_ref,
            data_refs=data_refs,expected_snapshot_digest=expected_snapshot_digest,snapshot=snapshot)

    def verify_plan_preflight(self,receipt,*,plan=None,project_id=None,model_path=None,
                              template_id=None,overrides=None,dtype=None,route=None,renderer=None,
                              target_modules=None,max_length=None,environment=None,
                              expected_plan_digest=None,inputs=None,adapters=None,namespace=None,
                              available_ram_bytes=None,available_vram_bytes=None,free_disk_bytes=None):
        if project_id is not None:
            self.store.project(project_id)
        guard=None
        if self.approved_roots:
            def guard(path):
                return str(self.asset(str(path)))
        env=dict(environment) if isinstance(environment,dict) else environment
        overrides_env={}
        if available_ram_bytes is not None:overrides_env["available_ram_bytes"]=available_ram_bytes
        if available_vram_bytes is not None:
            overrides_env["available_vram_bytes"]=available_vram_bytes
            overrides_env["free_vram_bytes"]=available_vram_bytes
        if free_disk_bytes is not None:overrides_env["free_disk_bytes"]=free_disk_bytes
        if overrides_env:
            env=dict(env) if isinstance(env,dict) else {}
            env.update(overrides_env)
        return evaluate_preflight_freshness(receipt,plan=plan,project_id=project_id,
            model_path=model_path,template_id=template_id,overrides=overrides,dtype=dtype,
            route=route,renderer=renderer,target_modules=target_modules,max_length=max_length,
            environment=env,expected_plan_digest=expected_plan_digest,inputs=inputs,
            adapters=adapters,namespace=namespace,path_guard=guard)

    # ------------------------------------------------------------------
    # R4.5 T03A candidate run submit / supervision / recovery wrappers.
    # Additive: candidate-only; T05B reports workspace capabilities.runs as
    # CANDIDATE (candidate-only local runs, never SUPPORTED and never grants
    # training authority; application-studio execution stays fail-closed).
    # ------------------------------------------------------------------

    def run_plan_preflight(self,project_id,kind="fixture",template_id="teacher-assisted-lora",
                           overrides=None,*,version=None,model_ref=None,data_refs=None,
                           environment=None,expected_plan_digest=None,expected_preflight_digest=None,
                           selection_id=None,_test_binding=None):
        return _run_plan_preflight(self,project_id,kind,template_id=template_id,
            overrides=overrides,version=version,model_ref=model_ref,data_refs=data_refs,
            environment=environment,expected_plan_digest=expected_plan_digest,
            expected_preflight_digest=expected_preflight_digest,
            selection_id=selection_id,_test_binding=_test_binding)

    def submit_run(self,project_id,request_key,expected_plan_digest=None,expected_preflight_digest=None,
                   *,expected_plan_id=None,confirmed=False,background=True):
        return _submit_run(self,project_id,request_key,expected_plan_digest,
            expected_preflight_digest,expected_plan_id=expected_plan_id,
            confirmed=confirmed,background=background)

    def project_run_status(self,project_id,run_id):
        return _project_run_status(self,project_id,run_id)

    def list_project_runs(self,project_id):
        return _list_project_runs(self,project_id)

    def cancel_project_run(self,project_id,run_id):
        return _cancel_project_run(self,project_id,run_id)

    def resume_project_run(self,project_id,run_id,*,expected_plan_id=None,expected_plan_digest=None,background=True):
        return _resume_or_retry_project_run(self,project_id,run_id,"resume",
            expected_plan_id=expected_plan_id,expected_plan_digest=expected_plan_digest,background=background)

    def retry_project_run(self,project_id,run_id,*,expected_plan_id=None,expected_plan_digest=None,background=True):
        return _resume_or_retry_project_run(self,project_id,run_id,"retry",
            expected_plan_id=expected_plan_id,expected_plan_digest=expected_plan_digest,background=background)

    def supervise_run(self,run_id,*,expected_plan_id=None,owner=None,lease_ttl=60,timeout=None):
        return RunSupervisor(self).supervise_run(run_id,expected_plan_id=expected_plan_id,
            owner=owner,lease_ttl=lease_ttl,timeout=timeout)

    def supervise_next_run(self,*,owner=None,lease_ttl=60,timeout=None):
        return RunSupervisor(self).supervise_next(owner=owner,lease_ttl=lease_ttl,timeout=timeout)

    def run_supervisor(self):
        return _shared_run_supervisor(self)

    def start_run_supervisor(self):
        sup=_shared_run_supervisor(self)
        sup.start()
        return sup

    def stop_run_supervisor(self,timeout=20.0):
        sup=self.__dict__.get("_r45_run_supervisor")
        if sup is not None:
            return sup.stop(timeout=timeout)
        return True

    def reap_orphans(self):
        return _reap_verified_dead_orphans(self)

    def reconcile_project_runs(self):
        self.store.reconcile()
        return self.reap_orphans()

    # Python-only controlled fault-injection test harness hook; NEVER called by HTTP routes.
    def _set_test_faults(self,run_id,faults):
        return _set_test_faults(self,run_id,faults)

    # ------------------------------------------------------------------
    # R4.5 T05B workbench delivery: verified comparison, archive/export
    # without base replacement and artifact reload probes.
    # ------------------------------------------------------------------

    def project_run_comparison(self,project_id,run_id,*,direction_contract=None):
        return _project_run_comparison(self,project_id,run_id,direction_contract=direction_contract)

    # ------------------------------------------------------------------
    # R4.5 T07B scoped six-direction controlled validation (candidate-only).
    # Explicit zh/en/X DirectionSetContract required; never widens legacy
    # DIRECTIONS, never enters legacy training admission, never starts GPU.
    # ------------------------------------------------------------------

    def six_direction_contract(self,project_id,*,x_language=None,version="1.0.0",
                               directions=None,languages=None):
        self.store.project(project_id)
        from .six_direction import resolve_direction_contract_response
        return resolve_direction_contract_response(
            x_language=x_language,version=version,directions=directions,languages=languages)

    def six_direction_plan(self,project_id,*,direction_contract,weights=None,budget=None,
                          data_ref=None,model_ref=None,specialist_directions=None,
                          namespace="engineering_fixture"):
        self.store.project(project_id)
        from .six_direction import build_bundle_plan,coerce_direction_contract
        return build_bundle_plan(self,project_id,contract=coerce_direction_contract(direction_contract),
            data_ref=data_ref,model_ref=model_ref,weights=weights,budget=budget,
            specialist_directions=specialist_directions,namespace=namespace)

    def six_direction_admission(self,project_id,*,direction_contract,data_ref,
                               namespace="engineering_fixture",record_ledger=True):
        self.store.project(project_id)
        from .six_direction import verify_scoped_training_admission,coerce_direction_contract
        return verify_scoped_training_admission(self,project_id,
            contract=coerce_direction_contract(direction_contract),bundle_dir=data_ref,
            namespace=namespace,record_ledger=record_ledger)

    def six_direction_admission_receipts(self,project_id):
        from .six_direction import list_directional_admission_receipts
        return list_directional_admission_receipts(self,project_id)

    def six_direction_comparison(self,project_id,*,direction_contract,data_ref,
                                 namespace="engineering_fixture"):
        self.store.project(project_id)
        from .six_direction import run_scoped_comparison,coerce_direction_contract
        return run_scoped_comparison(self,project_id,
            contract=coerce_direction_contract(direction_contract),data_ref=data_ref,
            namespace=namespace)

    def project_run_archives(self,project_id,run_id):
        return _project_run_archives(self,project_id,run_id)

    def archive_project_run_artifact(self,project_id,run_id,*,root,arm="teacher",
                                     expected_artifact_digest,expected_plan_digest,
                                     confirmed=False,note=None):
        return _archive_project_run_artifact(self,project_id,run_id,root=root,arm=arm,
            expected_artifact_digest=expected_artifact_digest,
            expected_plan_digest=expected_plan_digest,confirmed=confirmed,note=note)

    def artifact_reload_probe(self,project_id,root,asset_id,prompt,*,mode="new_process",
                              expected_artifact_digest=None):
        return _artifact_reload_probe(self,project_id,root,asset_id,prompt,mode=mode,
                                      expected_artifact_digest=expected_artifact_digest)

    # ------------------------------------------------------------------
    # R6 05C compiler_for_service plan preview / save / confirm / run-intent
    # wrappers (CPU-only, observation & intent only; never executes GPU).
    # ------------------------------------------------------------------

    def execution_coverage(self,project_id,graph,*,preflight=None,execution_mode="native_hf",
                           handler_bindings=None,facts=None):
        """P1-02 full execution-path preflight for a template/plan graph (read-only)."""
        return _05c_coverage(self,graph,preflight=preflight,execution_mode=execution_mode,
                             handler_bindings=handler_bindings,facts=facts)

    def plan_compiler_preview(self,project_id,bindings=None,overrides=None,*,prior_plan_digest=None,
                              credential=None):
        return _05c_plan_preview(self,project_id,bindings,overrides,
                                 prior_plan_digest=prior_plan_digest,credential=credential)

    def plan_compiler_save(self,project_id,bindings=None,overrides=None,*,preview_digest=None,
                           prior_plan_digest=None,credential=None):
        return _05c_plan_save(self,project_id,bindings,overrides,preview_digest=preview_digest,
                              prior_plan_digest=prior_plan_digest,credential=credential)

    def plan_compiler_confirm(self,project_id,plan_id,*,plan_digest,preflight_digest,
                              confirmed=False,overrides=None,request_key=None,credential=None):
        return _05c_plan_confirm(self,project_id,plan_id,plan_digest=plan_digest,
            preflight_digest=preflight_digest,confirmed=confirmed,
            overrides=overrides,request_key=request_key,credential=credential)

    def plan_compiler_run_submit(self,project_id,plan_id,*,plan_digest,preflight_digest,
                                 confirmed=False,request_key,confirmation_id,credential=None):
        return _05c_plan_run_submit(self,project_id,plan_id,plan_digest=plan_digest,
            preflight_digest=preflight_digest,confirmed=confirmed,request_key=request_key,
            confirmation_id=confirmation_id,credential=credential)

    def plan_compiler_list(self,project_id,*,limit=50,cursor=None):
        return _05c_plan_list(self,project_id,limit=limit,cursor=cursor)

    def plan_compiler_get(self,project_id,plan_id,*,revision=None):
        return _05c_plan_get(self,project_id,plan_id,revision=revision)

    # R6 06A durable execution engine (reuses StateStore, RunSupervisor and 07B leases).
    def plan_compiler_dispatch(self,project_id,plan_id,*,plan_digest=None,preflight_digest=None,
                               confirmation_id=None,confirmed=False,request_key=None,run_id=None,
                               execution_mode="cpu_engineering",background=False,facts=None,
                               handler_bindings=None,credential=None):
        return _06a_plan_dispatch(self,project_id,plan_id,plan_digest=plan_digest,
            preflight_digest=preflight_digest,confirmation_id=confirmation_id,
            confirmed=confirmed,request_key=request_key,run_id=run_id,
            execution_mode=execution_mode,background=background,facts=facts,
            handler_bindings=handler_bindings,credential=credential)

    def native_dag_handlers(self,*,native_bindings=None,launch_fn=None):
        """Build server-registered native handler callables bound to this service.

        ``native_bindings`` is server-owned per-handler static configuration (never
        taken from HTTP handler_bindings strings). ``launch_fn`` is an optional
        server-side launch seam; callables are never accepted from request JSON.
        """
        return _build_native_dag_handlers_for_service(
            self,native_bindings=native_bindings,launch_fn=launch_fn,store=self.store)

    def native_handler_registry_view(self):
        return {
            "native_handlers":registered_native_dag_handler_names(),
            "execution_modes":sorted(_DAG_EXECUTION_MODES),
            "builtin_native_handlers":sorted(_BUILTIN_NATIVE_HANDLER_NAMES),
            "server_configuration_required":sorted(_NATIVE_SERVER_CONFIGURATION_KEYS),
            "in_process_configurators":len(_NATIVE_SERVICE_CONFIGURATORS),
            "worker_bootstrap_env":_NATIVE_WORKER_CONFIG_ENV,
            "training_authorized":False,"autostart":False,
        }

    def configure_native_handlers(self):
        """Apply in-process server configurators to this service (server bootstrap only).

        Never called from HTTP. Worker subprocesses apply the same configurators plus
        the server-process-owned bootstrap module when they build their own service.
        """
        return _apply_native_service_configurators(self)

    def plan_dag_list(self,project_id,*,plan_id=None,plan_digest=None,limit=50,cursor=None):
        return _06a_plan_dag_list(self,project_id,plan_id=plan_id,plan_digest=plan_digest,
                                  limit=limit,cursor=cursor)

    def dag_run_status(self,project_id,run_id):
        return _project_run_status(self,project_id,run_id)

    def dag_run_task_detail(self,project_id,run_id,task_id,*,attempt=None,after=0,limit=50,redact=True):
        return _06a_task_detail(self,project_id,run_id,task_id,attempt=attempt,after=after,limit=limit,
                                redact=redact)

    def dag_run_logs(self,project_id,run_id,*,after=0,limit=100,task_id=None,attempt=None):
        return _06a_run_logs(self,project_id,run_id,after=after,limit=limit,task_id=task_id,attempt=attempt)

    def dag_run_action(self,project_id,run_id,action,*,expected_generation=None,background=True,
                       task_id=None,facts=None,decision=None):
        return _06a_run_action(self,project_id,run_id,action,expected_generation=expected_generation,
            background=background,task_id=task_id,facts=facts,decision=decision)

    def dag_handoff_preview(self,project_id,run_id,task_id,*,manifest_digest,
                            mapping_revision=None,payload=None):
        return _06a_handoff_preview(self,project_id,run_id,task_id,manifest_digest=manifest_digest,
                                    mapping_revision=mapping_revision,payload=payload)

    def dag_handoff_accept(self,project_id,run_id,task_id,*,preview_digest=None,manifest_digest=None,
                           mapping_revision=None,payload=None,background=True):
        return _06a_handoff_accept(self,project_id,run_id,task_id,preview_digest=preview_digest,
            manifest_digest=manifest_digest,mapping_revision=mapping_revision,payload=payload,
            background=background)

    def dag_handoff_detail(self,project_id,handoff_id):
        h=self.store.dag_handoff(handoff_id)
        if h is None or h["project_id"]!=project_id:
            raise KeyError("handoff not found")
        t=next((x for x in self.store.dag_tasks(h["run_id"]) if x["task_id"]==h["task_id"]),None)
        # Same payload redaction as the task-detail handoff rows (return/preview carriers).
        return {**_jsonable(_redact_handoff_row(h)),"task_status":t["status"] if t else None,
                "training_authorized":False,"autostart":False}

    def supervise_dag_run(self,run_id,*,expected_plan_id=None,owner=None,lease_ttl=60,timeout=None):
        row=self.store.run(run_id)
        if self.store.dag_run(run_id,required=False) is None:
            raise KeyError("not a durable DAG run")
        sup=RunSupervisor(self)
        try:
            sup.supervise_run(run_id,expected_plan_id=expected_plan_id or row["plan_id"],
                              owner=owner,lease_ttl=lease_ttl,timeout=timeout)
        finally:
            self.store.reconcile_dag_after_exit(run_id)
        return _dag_run_view(self,run_id)

    # Python-only controlled fault-injection harness hook; never exposed over HTTP.
    def set_dag_test_faults(self,run_id,faults):
        return _set_dag_test_faults(self,run_id,faults)


class PlanCompilerGateError(Exception):
    """05C plan API gate rejection carrying exact HTTP status and machine-readable reasons."""

    def __init__(self,status_code,detail,reasons=(),field_errors=None,extra=None):
        clean=[r for r in reasons if isinstance(r,str) and r]
        body={"detail":str(detail),"reasons":clean,"blockers":list(clean),
              "code":clean[0] if clean else "PREFLIGHT_NOT_READY",
              "runnable":False,"training_authorized":False,"autostart":False}
        if field_errors:
            body["field_errors"]=[dict(f) for f in field_errors if isinstance(f,dict)]
        if isinstance(extra,dict) and extra:
            body.update(extra)
        self.status_code=int(status_code)
        self.body=body
        super().__init__(str(detail))


_PLAN_CONFIRM_SERVER_ACTOR="HUMAN"
_PLAN_RUN_INTENT_DDL="""
CREATE TABLE IF NOT EXISTS plan_run_intents(
 project_id TEXT NOT NULL, request_key TEXT NOT NULL, request_digest TEXT NOT NULL,
 run_id TEXT NOT NULL, plan_id TEXT NOT NULL, plan_digest TEXT NOT NULL,
 preflight_digest TEXT NOT NULL, confirmation_id TEXT, state TEXT NOT NULL,
 body_json TEXT NOT NULL, created_at REAL NOT NULL,
 PRIMARY KEY(project_id, request_key), UNIQUE(project_id, run_id)
);
CREATE TRIGGER IF NOT EXISTS plan_run_intents_no_update BEFORE UPDATE ON plan_run_intents
BEGIN SELECT RAISE(ABORT,'05C plan run intents are append-only'); END;
CREATE TRIGGER IF NOT EXISTS plan_run_intents_no_delete BEFORE DELETE ON plan_run_intents
BEGIN SELECT RAISE(ABORT,'05C plan run intents are append-only'); END;
"""


def _05c_clock_now(service):
    import time
    clock=service.__dict__.get("_r6_05c_clock")
    return float(clock()) if callable(clock) else time.time()


def _05c_authority_store(service):
    store=service.__dict__.get("_r6_05c_plan_authority")
    if store is None:
        from .plan_authority import PlanAuthorityStore
        store=PlanAuthorityStore(service.root/"plan-authority.sqlite3",
                                 clock=lambda:_05c_clock_now(service))
        service.__dict__["_r6_05c_plan_authority"]=store
    return store


def _05c_compiler(service,*,credential=None):
    from .plan_compiler import compiler_for_service
    # `credential` lives only on this short-lived per-request PlanCompiler instance
    # and is passed to live registry verification; never written to store/plan.
    return compiler_for_service(service,store=_05c_authority_store(service),
                                credential=credential,
                                clock=lambda:_05c_clock_now(service))


def _05c_validate_credential_input(credential):
    """Validate outer JSON shape of request-scoped FIT credential without logging it.

    Cryptographic signature / authority / project / view binding checks are ALWAYS
    performed by the server DatasetRegistry TrainingAdmissionVerifier downstream.
    """
    if credential is None:
        return
    from collections.abc import Mapping
    from ..contracts import canonical
    if not isinstance(credential,Mapping):
        raise ValueError("credential must be a JSON object")
    try:
        raw=canonical(dict(credential))
    except Exception:
        raise ValueError("credential must be a canonical JSON object") from None
    if len(raw)>262144:
        raise ValueError("credential JSON payload too large")


def _05c_ensure_run_intents(service):
    if service.__dict__.get("_r6_05c_run_intent_ready"):
        return
    import sqlite3, threading
    lock=service.__dict__.get("_r6_05c_run_intent_lock")
    if lock is None:
        lock=threading.RLock()
        service.__dict__["_r6_05c_run_intent_lock"]=lock
    with lock:
        if service.__dict__.get("_r6_05c_run_intent_ready"):
            return
        db=sqlite3.connect(str(service.root/"plan-run-intents.sqlite3"),timeout=10,isolation_level=None)
        try:
            db.executescript(_PLAN_RUN_INTENT_DDL)
        finally:
            db.close()
        service.__dict__["_r6_05c_run_intent_ready"]=True


@contextmanager
def _05c_run_intent_db(service,*,write=False):
    import sqlite3
    _05c_ensure_run_intents(service)
    db=sqlite3.connect(str(service.root/"plan-run-intents.sqlite3"),timeout=10,
                       isolation_level=None)
    db.row_factory=sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA busy_timeout=10000")
    try:
        if write:
            db.execute("BEGIN IMMEDIATE")
        yield db
        if write:
            db.commit()
    except BaseException:
        if write:
            db.rollback()
        raise
    finally:
        db.close()


def _05c_check_mapping(value,label):
    from collections.abc import Mapping
    if value is not None and not isinstance(value,Mapping):
        raise ValueError(f"{label} must be a JSON object")


def _05c_prior_plan(service,store,project_id,bindings,prior_plan_digest=None):
    """Load prior plan ONLY from explicit same-project digest or explicit same plan_id lineage.

    Never guesses a project-wide latest plan row (different templates/lineages must not
    share revision lineage). With neither hint returns None; revision CAS for explicit
    plan_id is enforced by PlanAuthorityStore uniqueness on (project_id, plan_id, revision).
    """
    explicit_id=bindings.get("plan_id") if isinstance(bindings,dict) else None
    explicit_id=explicit_id if isinstance(explicit_id,str) and explicit_id.strip() else None
    if prior_plan_digest is not None:
        if not _is_hex64(prior_plan_digest):
            raise ValueError("prior_plan_digest must be 64-hex")
        try:
            prior=store.get_plan(project_id,prior_plan_digest)
        except KeyError:
            raise PlanCompilerGateError(404,"prior_plan_digest 不在本项目已固定计划存储中",
                                        ["PLAN_NOT_FOUND_IN_STORE"])
        if explicit_id is not None and prior.get("plan_id")!=explicit_id:
            raise ValueError("prior_plan_digest plan_id differs from explicit bindings.plan_id")
        return prior
    if explicit_id is not None:
        try:
            with store._db() as db:
                row=db.execute(
                    "SELECT plan_digest FROM plan_records WHERE project_id=? AND plan_id=? "
                    "ORDER BY revision DESC, rowid DESC LIMIT 1",
                    (project_id,explicit_id)).fetchone()
            return store.get_plan(project_id,row["plan_digest"]) if row is not None else None
        except KeyError:
            return None
    return None


def _05c_pure_compile(service,project_id,bindings,overrides,*,prior_plan_digest=None,credential=None):
    """Stateless compile_plan preview: NEVER writes plan_records/preflight_records."""
    from .plan_compiler import compile_plan
    _05c_check_mapping(bindings,"bindings")
    _05c_check_mapping(overrides,"overrides")
    _05c_validate_credential_input(credential)
    store=_05c_authority_store(service)
    prior_plan=_05c_prior_plan(service,store,project_id,bindings or {},prior_plan_digest)
    pc=_05c_compiler(service,credential=credential)
    return compile_plan(
        project_id,dict(bindings or {}),dict(overrides or {}),
        now=_05c_clock_now(service),prior_plan=prior_plan,
        catalog=pc.catalog,loaders=pc.loaders,
        fit_admission_verifier=pc.fit_admission_verifier,credential=pc.credential)


def _05c_with_execution_coverage(service,out):
    """Attach the P1-02 execution-path coverage to a plan preview/save/get body."""
    plan=out.get("plan") if isinstance(out,dict) else None
    if isinstance(plan,dict) and isinstance(plan.get("graph"),dict) and plan["graph"].get("nodes"):
        out["execution_coverage"]=_05c_coverage(service,plan["graph"],preflight=out.get("preflight"))
    return out


def _05c_plan_preview(service,project_id,bindings,overrides,*,prior_plan_digest=None,credential=None):
    service.store.project(project_id)
    comp=_05c_pure_compile(service,project_id,bindings,overrides,
                           prior_plan_digest=prior_plan_digest,credential=credential)
    return _05c_with_execution_coverage(service,comp.to_dict())


def _05c_plan_save(service,project_id,bindings,overrides,*,preview_digest=None,prior_plan_digest=None,
                   credential=None):
    from ..contracts.recipe import FieldError
    from .state import StateConflict
    service.store.project(project_id)
    if not _is_hex64(preview_digest):
        raise FieldError("preview_digest","preview_digest must be 64-hex",None,code="INVALID_PLAN_DIGEST")
    comp=_05c_pure_compile(service,project_id,bindings,overrides,
                           prior_plan_digest=prior_plan_digest,credential=credential)
    if preview_digest!=comp.plan.digest:
        raise PlanCompilerGateError(
            409,"preview_digest 与当前 bindings/overrides 重算的 plan_digest 不一致（改种子/绑定/快照后须重新预检）",
            ["PLAN_DIGEST_MISMATCH"],
            field_errors=[{"field":"preview_digest",
                           "reason":"preview_digest does not match current plan_digest",
                           "code":"PLAN_DIGEST_MISMATCH"}])
    store=_05c_authority_store(service)
    evidence={"fit_admission":{
        k:{"admitted":v.get("admitted"),"receipt_digest":v.get("receipt_digest")}
        for k,v in comp.preflight.fit_admission.items() if isinstance(v,dict)
    }}
    try:
        store.save_plan(project_id,comp.plan.to_storage_dict(),plan_digest=comp.plan.digest,
                        expected_plan_digest=None)
        store.save_preflight(project_id,comp.preflight.to_storage_dict(),
            preflight_digest=comp.preflight.preflight_digest,plan_digest=comp.preflight.plan_digest,
            state=comp.preflight.state,blockers=list(comp.preflight.blockers),verifier_evidence=evidence)
    except StateConflict as exc:
        raise PlanCompilerGateError(409,str(exc),["PLAN_REVISION_CONFLICT"]) from exc
    out=comp.to_dict()
    out["pinned_revision"]=True
    return _05c_with_execution_coverage(service,out)


def _05c_is_state_gate_code(code):
    return code in {
        "SNAPSHOT_STALE","PLAN_DIGEST_MISMATCH","PREFLIGHT_DIGEST_MISMATCH","PREFLIGHT_NOT_READY",
        "OVERRIDES_CHANGED","ENVIRONMENT_CAPABILITY_HOLD","ENVIRONMENT_SNAPSHOT_MISSING",
        "CONFIRMATION_STORE_CONFLICT","PLAN_NOT_FOUND_IN_STORE","PREFLIGHT_NOT_FOUND_IN_STORE",
        "PREFLIGHT_PLAN_MISMATCH_OR_STORE_INTEGRITY","PREFLIGHT_INVALID_OR_DIGEST_MISMATCH",
        "PLAN_INVALID_OR_DIGEST_MISMATCH","PLAN_STORE_INTEGRITY_OR_MISMATCH",
        "FIT_ADMISSION_REJECTED","FIT_ADMISSION_MISMATCH","FIT_ADMISSION_CHECK_FAILED",
        "FIT_ADMISSION_REQUIRED","FIT_ADMISSION_UNVERIFIED","FIT_CREDENTIAL_MISSING",
        "MODEL_REQUIRED","MODEL_NOT_FOUND",
        "BASE_MODEL_MISSING","BASE_MODEL_REQUIRED","WRONG_START_J","PREFLIGHT_REQUIRED",
    }


def _05c_field_error_reasons(exc):
    code=getattr(exc,"code",None) or "PREFLIGHT_NOT_READY"
    reasons=[code]
    if code in {"PREFLIGHT_PLAN_MISMATCH_OR_STORE_INTEGRITY","PREFLIGHT_INVALID_OR_DIGEST_MISMATCH"}:
        reasons.append("PREFLIGHT_DIGEST_MISMATCH")
    elif code in {"PLAN_INVALID_OR_DIGEST_MISMATCH","PLAN_STORE_INTEGRITY_OR_MISMATCH","OVERRIDES_CHANGED"}:
        reasons.append("PLAN_DIGEST_MISMATCH")
    elif "SNAPSHOT_STALE" in str(exc) and "SNAPSHOT_STALE" not in reasons:
        reasons.append("SNAPSHOT_STALE")
    return list(dict.fromkeys(reasons))


def _05c_load_stored_plan_preflight(store,project_id,plan_id,plan_digest,preflight_digest):
    try:
        stored_plan=store.get_plan(project_id,plan_digest)
    except KeyError:
        raise PlanCompilerGateError(404,
            "plan_digest 不在本项目已固定计划存储中（预览未固定不可确认/运行，请先 POST /plans 固定）",
            ["PLAN_NOT_FOUND_IN_STORE"])
    except Exception as exc:
        raise PlanCompilerGateError(409,"服务端计划记录完整性校验失败",
                                    ["PLAN_STORE_INTEGRITY_OR_MISMATCH"]) from exc
    if stored_plan.get("plan_id")!=plan_id:
        raise PlanCompilerGateError(409,"路径 plan_id 与服务端 plan_digest 对应的计划不一致",
                                    ["PLAN_ID_MISMATCH","PLAN_DIGEST_MISMATCH"])
    try:
        store.get_preflight(project_id,preflight_digest,expected_plan_digest=plan_digest)
    except KeyError:
        raise PlanCompilerGateError(404,"preflight_digest 不在本项目已固定预检存储中",
                                    ["PREFLIGHT_NOT_FOUND_IN_STORE"])
    except Exception as exc:
        raise PlanCompilerGateError(409,"preflight_digest 与 plan_digest 不匹配或记录损坏",
                                    ["PREFLIGHT_DIGEST_MISMATCH"]) from exc


def _05c_plan_confirm(service,project_id,plan_id,*,plan_digest,preflight_digest,
                      confirmed=False,overrides=None,request_key=None,credential=None):
    from ..contracts.recipe import FieldError
    from .state import StateConflict
    service.store.project(project_id)
    _05c_validate_credential_input(credential)
    if not _is_hex64(plan_digest) or not _is_hex64(preflight_digest):
        raise FieldError("plan_digest","plan_digest and preflight_digest must be 64-hex",
                         None,code="INVALID_PLAN_DIGEST")
    store=_05c_authority_store(service)
    _05c_load_stored_plan_preflight(store,project_id,plan_id,plan_digest,preflight_digest)
    if confirmed is not True:
        raise FieldError("confirmed","explicit confirmed=True is required to confirm a plan",
                         None,code="CONFIRMATION_REQUIRED")
    if request_key is not None and (not isinstance(request_key,str) or not request_key.strip()
                                    or len(request_key)>128 or request_key!=request_key.strip()):
        raise ValueError("invalid request_key")
    _05c_check_mapping(overrides,"overrides")
    compiler=_05c_compiler(service,credential=credential)
    try:
        receipt=compiler.confirm(project_id=project_id,plan_digest=plan_digest,
            preflight_digest=preflight_digest,confirmed=True,actor=_PLAN_CONFIRM_SERVER_ACTOR,
            overrides=overrides,request_key=request_key)
    except FieldError as exc:
        code=getattr(exc,"code",None) or "PREFLIGHT_NOT_READY"
        if _05c_is_state_gate_code(code):
            raise PlanCompilerGateError(409,str(exc),_05c_field_error_reasons(exc),
                                        field_errors=exc.field_errors) from exc
        raise

    # PlanAuthorityStore.issue_confirmation request_key replay does not filter revoked/expired
    # prior receipts, so ALWAYS read back via get_confirmation(now) and never hardcode validity.
    cid=receipt.get("confirmation_id") if isinstance(receipt,dict) else None
    current_now=_05c_clock_now(service)
    current_conf=None
    if isinstance(cid,str) and cid:
        try:
            current_conf=store.get_confirmation(
                project_id,confirmation_id=cid,plan_digest=plan_digest,
                preflight_digest=preflight_digest,expected_plan_digest=plan_digest,
                expected_preflight_digest=preflight_digest,now=current_now)
        except Exception:
            current_conf=None
    if (current_conf is None or current_conf.get("revoked") is True
            or current_conf.get("confirmed") is not True
            or current_conf.get("project_id")!=project_id
            or current_conf.get("plan_digest")!=plan_digest
            or current_conf.get("preflight_digest")!=preflight_digest
            or not isinstance(current_conf.get("expires_at"),(int,float))
            or float(current_conf["expires_at"])<=current_now):
        raise StateConflict("confirmation 已撤销或已过期；失效 request_key 重放拒绝（请使用新 request_key 重新确认）")
    conf_valid=bool(
        current_conf["confirmation_id"]==cid and current_conf["project_id"]==project_id
        and current_conf["plan_digest"]==plan_digest
        and current_conf["preflight_digest"]==preflight_digest
        and current_conf.get("confirmed") is True and current_conf.get("revoked") is False
        and float(current_conf["expires_at"])>current_now)
    return {
        "project_id":project_id,"plan_id":current_conf.get("plan_id"),"plan_digest":plan_digest,
        "preflight_digest":preflight_digest,"confirmed":True,"confirmation_id":current_conf["confirmation_id"],
        "confirmation":dict(current_conf),"confirmation_valid":conf_valid,"actor":current_conf.get("actor"),
        "issued_at":current_conf.get("issued_at"),"expires_at":current_conf.get("expires_at"),
        "runnable":False,"training_authorized":False,"autostart":False,
        "cuda_context_resident":False,"gpu_allocated":False,
    }


def _05c_run_intent_view(row,replayed):
    body=loads(row["body_json"])
    body["replayed"]=bool(replayed)
    body["run"]={k:v for k,v in body.items() if k!="run"}
    return body


def _05c_current_valid_confirmation(store,service,project_id,plan_digest,preflight_digest,confirmation_id):
    current_now=_05c_clock_now(service)
    try:
        conf_row=store.get_confirmation(
            project_id,confirmation_id=confirmation_id,plan_digest=plan_digest,
            preflight_digest=preflight_digest,expected_plan_digest=plan_digest,
            expected_preflight_digest=preflight_digest,now=current_now)
    except Exception:
        conf_row=None
    if (conf_row is None or conf_row.get("revoked") is not False
            or conf_row.get("confirmed") is not True
            or conf_row.get("confirmation_id")!=confirmation_id
            or not isinstance(conf_row.get("expires_at"),(int,float))
            or float(conf_row["expires_at"])<=current_now):
        raise PlanCompilerGateError(409,"confirmation_id 当前无效（不存在、跨项目、已撤销、已过期或摘要/计划不匹配）",
                                    ["CONFIRMATION_REQUIRED"])
    return conf_row


def _05c_recheck_run_submission(service,project_id,plan_digest,preflight_digest,
                                confirmation_id,credential,*,detail):
    """Live server run-submission verification with request-scoped FIT credential."""
    compiler=_05c_compiler(service,credential=credential)
    vs=compiler.verify_run_submission(
        project_id=project_id,plan_digest=plan_digest,preflight_digest=preflight_digest,
        confirmed=True,confirmation_id=confirmation_id,credential=credential)
    if not vs.get("ok") or not vs.get("accepted_for_dispatch") \
            or (vs.get("confirmation") or {}).get("confirmation_id")!=confirmation_id:
        reasons=[r for r in (vs.get("reasons") or []) if isinstance(r,str) and r]
        if not reasons:
            reasons=["PREFLIGHT_NOT_READY"]
        raise PlanCompilerGateError(409,detail,reasons)
    return vs


def _05c_preflight_has_fit_admission(store,project_id,plan_digest,preflight_digest):
    try:
        pf=store.get_preflight(project_id,preflight_digest,expected_plan_digest=plan_digest)
    except Exception:
        return True
    fa=pf.get("fit_admission") if isinstance(pf,dict) else None
    return bool(isinstance(fa,dict) and any(
        isinstance(v,dict) and v.get("role")=="FIT" for v in fa.values()))


def _05c_plan_run_submit(service,project_id,plan_id,*,plan_digest,preflight_digest,
                         confirmed=False,request_key,confirmation_id,credential=None):
    import sqlite3
    from .state import StateConflict
    from ..contracts import canonical,digest
    service.store.project(project_id)
    _05c_validate_credential_input(credential)
    if not isinstance(request_key,str) or not request_key.strip() or request_key!=request_key.strip() \
            or len(request_key)>128 or "\x00" in request_key:
        raise ValueError("invalid request_key")
    if not _is_hex64(plan_digest) or not _is_hex64(preflight_digest):
        raise PlanCompilerGateError(400,"plan_digest/preflight_digest 必须为 64 位十六进制摘要",
                                    ["INVALID_PLAN_DIGEST"])
    if not isinstance(confirmation_id,str) or not confirmation_id.strip() \
            or confirmation_id!=confirmation_id.strip() or len(confirmation_id)>128:
        raise PlanCompilerGateError(400,"必须提供有效的显式 confirmation_id（/runs 不自行签发确认）",
                                    ["CONFIRMATION_REQUIRED"])
    if confirmed is not True:
        raise PlanCompilerGateError(409,"计划运行提交必须显式 confirmed=True（确认仅表达意愿，不授予训练权限）",
                                    ["CONFIRMATION_REQUIRED"])
    # request_digest binds non-secret plan/preflight/confirmation identity only; the
    # presented FIT credential is never hashed into or persisted with the intent.
    request_digest=digest({"scope":"r6-05c-plan-run-intent","project_id":project_id,
        "plan_id":plan_id,"plan_digest":plan_digest,"preflight_digest":preflight_digest,
        "confirmed":confirmed,"confirmation_id":confirmation_id})
    store=_05c_authority_store(service)

    # Idempotent replay requires BOTH still-valid confirmation AND fresh live FIT/run
    # admission using THIS request's credential (wrong/missing credential fails closed).
    with _05c_run_intent_db(service) as db:
        prior=db.execute("SELECT * FROM plan_run_intents WHERE project_id=? AND request_key=?",
                         (project_id,request_key)).fetchone()
    if prior is not None:
        if prior["request_digest"]!=request_digest:
            raise PlanCompilerGateError(409,"request_key 已绑定到另一计划运行请求（异内容冲突）",
                                        ["IDEMPOTENCY_KEY_CONFLICT"])
        _05c_current_valid_confirmation(store,service,project_id,plan_digest,preflight_digest,confirmation_id)
        _05c_recheck_run_submission(
            service,project_id,plan_digest,preflight_digest,confirmation_id,credential,
            detail="运行意向幂等重放的实时准入复核未通过（须重新提供有效 FIT credential）")
        return _05c_run_intent_view(prior,replayed=True)

    _05c_load_stored_plan_preflight(store,project_id,plan_id,plan_digest,preflight_digest)
    _05c_current_valid_confirmation(store,service,project_id,plan_digest,preflight_digest,confirmation_id)

    _05c_recheck_run_submission(
        service,project_id,plan_digest,preflight_digest,confirmation_id,credential,
        detail="计划运行服务端准入复核未通过（须重新预检并显式确认）")

    now=_05c_clock_now(service)
    run_id=digest({"r6-05c-plan-run-intent-id":True,"project_id":project_id,
                   "request_key":request_key})[:32]
    record={
        "scope":"R6_05C_PLAN_RUN_INTENT","project_id":project_id,"run_id":run_id,"id":run_id,
        "plan_id":plan_id,"plan_digest":plan_digest,"preflight_digest":preflight_digest,
        "confirmation_id":confirmation_id,"request_key":request_key,"state":"HOLD","status":"HOLD",
        "preflight_gate_passed":True,"dispatch_state":"HOLD","execution_started":False,
        "auto_executed":False,"autostart":False,"runnable":False,"training_authorized":False,
        "run_authorized":False,"execution_authorized":False,"candidate_only":True,
        "cuda_allocated":False,"cuda_context_resident":False,
        "hold_reasons":["05C 仅登记通过实时预检/FIT/环境复核的运行意向；未启动执行引擎、未分配 CUDA/GPU。执行前须由 06A/训练准入与设备租约重新核验。"],
        "created_at":now,
    }
    body_json=canonical(record).decode("utf-8")
    with _05c_run_intent_db(service,write=True) as db:
        # Atomic double-check under BEGIN IMMEDIATE handles concurrent requests with same key.
        concurrent=db.execute("SELECT * FROM plan_run_intents WHERE project_id=? AND request_key=?",
                              (project_id,request_key)).fetchone()
        if concurrent is not None:
            if concurrent["request_digest"]!=request_digest:
                raise PlanCompilerGateError(409,"request_key 已绑定到另一计划运行请求（异内容冲突）",
                                            ["IDEMPOTENCY_KEY_CONFLICT"])
            _05c_current_valid_confirmation(store,service,project_id,plan_digest,
                                            preflight_digest,confirmation_id)
            # Live credential/admission already re-verified above in this request.
            return _05c_run_intent_view(concurrent,replayed=True)
        try:
            db.execute("INSERT INTO plan_run_intents(project_id,request_key,request_digest,run_id,"
                       "plan_id,plan_digest,preflight_digest,confirmation_id,state,body_json,created_at) "
                       "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                       (project_id,request_key,request_digest,run_id,plan_id,plan_digest,
                        preflight_digest,confirmation_id,"HOLD",body_json,now))
        except sqlite3.IntegrityError as exc:
            raise StateConflict("plan run intent persistence conflict") from exc
    return _05c_run_intent_view({"body_json":body_json},replayed=False)


def _05c_plan_list(service,project_id,*,limit=50,cursor=None):
    service.store.project(project_id)
    store=_05c_authority_store(service)
    if type(limit) is not int or not 1<=limit<=200:
        raise ValueError("limit must be between 1 and 200")
    after_rowid=0
    if cursor is not None:
        try:
            after_rowid=int(cursor)
        except (TypeError,ValueError):
            raise ValueError("invalid cursor")
        if after_rowid<0:
            raise ValueError("invalid cursor")
    with store._db() as db:
        rows=db.execute(
            "SELECT rowid AS rid, plan_digest, plan_id, revision FROM plan_records "
            "WHERE project_id=? AND rowid<? ORDER BY rowid DESC LIMIT ?",
            (project_id,after_rowid or (1<<62),limit+1)).fetchall()
    page=rows[:limit]
    items=[]
    for r in page:
        body=store.get_plan(project_id,r["plan_digest"])
        items.append({"plan_id":r["plan_id"],"plan_digest":r["plan_digest"],
                      "revision":r["revision"],
                      "state":_05c_latest_preflight_state(store,project_id,r["plan_digest"]),
                      "task_type":body.get("task_type"),"project_id":project_id,
                      "runnable":False,"training_authorized":False})
    next_cursor=str(page[-1]["rid"]) if len(rows)>limit and page else None
    return {"items":items,"next":next_cursor,"project_id":project_id,
            "runnable":False,"training_authorized":False}


def _05c_plan_get(service,project_id,plan_id,*,revision=None):
    service.store.project(project_id)
    store=_05c_authority_store(service)
    with store._db() as db:
        if revision is not None:
            row=db.execute("SELECT plan_digest, plan_id, revision FROM plan_records "
                           "WHERE project_id=? AND plan_id=? AND revision=?",
                           (project_id,plan_id,revision)).fetchone()
        else:
            row=db.execute("SELECT plan_digest, plan_id, revision FROM plan_records "
                           "WHERE project_id=? AND plan_id=? ORDER BY revision DESC, rowid DESC LIMIT 1",
                           (project_id,plan_id)).fetchone()
    if row is None:
        raise KeyError("plan not found")
    body=store.get_plan(project_id,row["plan_digest"])
    body["state"]=_05c_latest_preflight_state(store,project_id,row["plan_digest"])
    body["runnable"]=False
    body["training_authorized"]=False
    body["autostart"]=False
    return _05c_with_execution_coverage(service,{"project_id":project_id,"plan_id":plan_id,
            "plan_digest":row["plan_digest"],
            "plan":body,"preflight":_05c_latest_preflight(store,project_id,row["plan_digest"]),
            "runnable":False,"training_authorized":False,"autostart":False})


def _05c_latest_preflight_state(store,project_id,plan_digest):
    with store._db() as db:
        row=db.execute("SELECT state FROM preflight_records WHERE project_id=? AND plan_digest=? "
                       "ORDER BY rowid DESC LIMIT 1",(project_id,plan_digest)).fetchone()
    return row["state"] if row is not None else "DRAFT"


def _05c_latest_preflight(store,project_id,plan_digest):
    with store._db() as db:
        row=db.execute("SELECT preflight_digest FROM preflight_records WHERE project_id=? AND plan_digest=? "
                       "ORDER BY rowid DESC LIMIT 1",(project_id,plan_digest)).fetchone()
    return store.get_preflight(project_id,row["preflight_digest"]) if row is not None else None


# ---------------------------------------------------------------------------
# R6 06A durable execution engine service helpers.
# Reuses StateStore runs/events/stage_receipts, RunSupervisor (kind="plan_dag"
# internal worker), 07B CPU leases and 05C PlanAuthorityStore + HOLD intents.
# Never auto-starts training or GPU; default execution is CPU engineering only.
# ---------------------------------------------------------------------------

_DAG_WORKER_KIND="plan_dag"
_DAG_SCOPE="R6_06A_PLAN_DAG"
_DAG_ADAPTER="r6-06a-dag-engine-v1"
_DAG_EXECUTION_MODES=frozenset({"cpu_engineering","native_hf"})
_DAG_FAULT_KEYS=frozenset({"kill_task","kill_after_task","kill_before_commit","half_write_task",
                           "exit_zero_without_terminal"})
# Key names whose whole value is redacted: the client's SENSITIVE_KEY_PARTS plus its
# exact matches (apps/web/src/api.ts sensitiveDagKey), so both layers agree on every key.
_REDACT_SUBSTRINGS=("password","passwd","secret","private_key","privatekey","passphrase","api_key","apikey",
                    "credential","hmac","token","authorization","cookie","client_secret","access_key")
_REDACT_EXACT_KEYS=frozenset({"auth","pwd","bearer"})
_DAG_REDACTED="***REDACTED***"
# Server-side value redaction, pattern-for-pattern the client's redactLogText (apps/web/src/api.ts):
# a detail string may embed a secret (key=value, JSON pair, Bearer, known vendor
# prefixes, URL userinfo, PEM) under an innocuous key such as "text" or "note".
# The server is the authoritative layer: scripts, exports and non-browser consumers
# read these endpoints without the client-side second pass.
import re as _redact_re
_REDACT_LOG_KEY=(r"(?:password|passwd|pwd|secret|api[_-]?key|apikey|access[_-]?token|refresh[_-]?token|"
                 r"auth[_-]?token|token|authorization|credential|client[_-]?secret|private[_-]?key|passphrase)")
_REDACT_LOG_PATTERNS=tuple(
    (_redact_re.compile(pattern,_redact_re.IGNORECASE),replacement) for pattern,replacement in (
        (r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",_DAG_REDACTED),
        (r"\b(Bearer)\s+[A-Za-z0-9._~+/=-]{4,}",r"\1 "+_DAG_REDACTED),
        (r"((?:[\"']?)"+_REDACT_LOG_KEY+r"(?:[\"']?)\s*[=:]\s*)(?:[\"'])([^\"']*)(?:[\"'])",
         "\\1\""+_DAG_REDACTED+"\""),
        (r"((?:[\"']?)"+_REDACT_LOG_KEY+r"(?:[\"']?)\s*[=:]\s*)([^\"'\s,;}&\]]+)",r"\1"+_DAG_REDACTED),
        (r"\bsk-[A-Za-z0-9_-]{8,}\b",_DAG_REDACTED),
        (r"\bgh[pousr]_[A-Za-z0-9]{16,}\b",_DAG_REDACTED),
        (r"\bAKIA[0-9A-Z]{16}\b",_DAG_REDACTED),
        (r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b",_DAG_REDACTED),
        (r"([a-zA-Z][a-zA-Z0-9+.-]*:\/\/[^:/\s@]+:)[^@\s/]+(@)",r"\1"+_DAG_REDACTED+r"\2"),
    ))


def _redact_log_text(text):
    for pattern,replacement in _REDACT_LOG_PATTERNS:
        text=pattern.sub(lambda match,repl=replacement: match.expand(repl),text)
    return text


def _dag_canonical(value):
    from ..contracts import canonical
    return canonical(value)


def _dag_digest(value):
    from ..contracts import digest
    return digest(value)


def _redact_sensitive_key(key):
    kl=str(key).lower()
    return kl in _REDACT_EXACT_KEYS or any(s in kl for s in _REDACT_SUBSTRINGS)


def _redact_dag_detail(value,depth=0):
    if depth>20: return None
    if isinstance(value,dict):
        out={}
        for k,v in value.items():
            kl=str(k).lower()
            # Token-count COUNTERS keep their numeric values (the client's safeTokenCountKey
            # exemption); anything else under a sensitive key name is redacted whole.
            if _redact_sensitive_key(k) and not (
                    kl in _DAG_SAFE_TOKEN_COUNT_KEYS and (v is None or type(v) in (int,float))):
                out[str(k)]="***REDACTED***"
            else:
                out[str(k)]=_redact_dag_detail(v,depth+1)
        return out
    if isinstance(value,(list,tuple)):
        return [_redact_dag_detail(v,depth+1) for v in value]
    if isinstance(value,str):
        return _redact_log_text(value)
    return value


_DAG_SAFE_TOKEN_COUNT_KEYS=frozenset({"supervised_tokens","max_tokens","token_count","tokens",
                                      "n_tokens","num_tokens","tokens_used","total_tokens"})


# ---------------------------------------------------------------------------
# Controlled server-side native DAG handler registry (R6 native + future D1/D2).
#
# Only server Python code calls register_native_dag_handler (callable factories).
# HTTP/browser callers may ONLY reference registered string names via
# handler_bindings under execution_mode="native_hf". Arbitrary strings, module
# paths, "module:fn" strings, import paths and callables in JSON are rejected.
# CPU engineering mode (execution_mode="cpu_engineering") never exposes native
# handlers and default_cpu_engineering_handlers() stays unchanged.
# ---------------------------------------------------------------------------

import re as _native_re
import threading as _native_threading

_NATIVE_HANDLER_NAME_RE=_native_re.compile(r"^[a-z][a-z0-9_]{0,63}(\.[a-z][a-z0-9_]{0,63})+$")
_BUILTIN_NATIVE_HANDLER_NAMES=frozenset({"native_hf.train"})
# Privileged inputs that may only arrive through server-owned configuration.
_NATIVE_SERVER_CONFIGURATION_KEYS=(
    "approve_gpu","allow_cpu_fixture","queue_idle_probe","queue_idle_receipt","queue_id",
    "fit_credentials","fit_credential_provider","fit_rows","model_dir","adapter_dir",
    "effective_config","start_ref","reviewer","student_model_loader","registry",
    "preference_view_loader","base_loader","live_admission_fn","gpu_admission",
)
# Node parameters accepted when compiling an R41 EffectiveConfig for native_hf.train
# (fixture setting names plus their plan-parameter aliases); anything else is refused.
_NATIVE_R41_NODE_PARAM_KEYS=frozenset({
    "rank","alpha","learning_rate","peak_lr","max_steps","steps","warmup_steps",
    "lr_scheduler_type","decay","max_grad_norm","clip","dropout","weight_decay","max_length",
    "seed","end_lr","loss_weights","per_direction_per_step","projections","dtype","adapter",
    "snapshots",
})
_NATIVE_DAG_HANDLER_FACTORIES={}
_NATIVE_DAG_HANDLER_LOCK=_native_threading.RLock()

_HYMT_PASSTHRU_BINDING_KEYS=frozenset({
    "adapter_dir","resume_from","zero_update","adapter_mode","expected_base_digest",
    "device_uuid","job_id","owner","capability_snapshot","snapshot_steps",
    "snapshot_every","stop_after_steps","max_repeats_per_row","stratum_key",
    "namespace","queue_id","queue_probe_max_age_seconds",
})


class NativeHandlerGateError(ValueError):
    """Fail-closed native handler pre-gate rejection (no job dir / probe / Popen)."""

    def __init__(self,code,message):
        self.code=str(code)
        super().__init__(f"{self.code}: {message}")


def _valid_native_handler_name(name):
    return (isinstance(name,str) and len(name)<=160 and bool(_NATIVE_HANDLER_NAME_RE.fullmatch(name))
            and not name.startswith("engineering."))


def register_native_dag_handler(name,factory,*,replace=False):
    """Register a server-owned native DAG handler factory (controlled seam for D1/D2).

    ``factory(service, bindings, *, store=None, launch_fn=None) -> handler(ctx)->dict``.
    Never accepts string module paths or import specs; ``engineering.*`` names are
    reserved for CPU engineering and can never be registered here.
    """
    if not _valid_native_handler_name(name):
        raise ValueError("invalid native handler name (expected safe dotted name, not engineering.*)")
    if isinstance(factory,str) or not callable(factory):
        raise ValueError("native handler factory must be a server callable, never a string path")
    if type(replace) is not bool:
        raise ValueError("replace must be bool")
    with _NATIVE_DAG_HANDLER_LOCK:
        if name in _NATIVE_DAG_HANDLER_FACTORIES and not replace:
            raise ValueError("native handler already registered: "+name)
        _NATIVE_DAG_HANDLER_FACTORIES[name]=factory
    return name


def unregister_native_dag_handler(name):
    """Remove a dynamically registered native handler (built-ins are protected)."""
    if name in _BUILTIN_NATIVE_HANDLER_NAMES:
        raise ValueError("cannot unregister builtin native handler: "+str(name))
    with _NATIVE_DAG_HANDLER_LOCK:
        if name not in _NATIVE_DAG_HANDLER_FACTORIES:
            return False
        _NATIVE_DAG_HANDLER_FACTORIES.pop(name,None)
        return True


def registered_native_dag_handler_names():
    with _NATIVE_DAG_HANDLER_LOCK:
        return sorted(_NATIVE_DAG_HANDLER_FACTORIES)


def _native_dag_handler_factory(name):
    with _NATIVE_DAG_HANDLER_LOCK:
        fac=_NATIVE_DAG_HANDLER_FACTORIES.get(name)
    if fac is None:
        raise ValueError("native handler is not registered: "+str(name))
    return fac


def _make_native_hf_train_handler(service,bindings,*,store=None,launch_fn=None):
    """Server-owned native_hf.train DAG handler wrapping hymt.make_dag_handler.

    Reuses 06C training/admission logic and 06C subprocess launcher without copying
    training code. All privileged flags/credentials/probe come from server-owned
    ``bindings`` (b) or ``service`` attributes, NEVER from task parameters/inputs.
    Pre-gates run BEFORE hymt's handler body so missing gates create zero native
    directories, zero job.json files, and never spawn a worker process.
    """
    b=dict(bindings or {})
    if service is None:
        raise ValueError("native_hf.train handler requires server ApplicationService")

    def _ctx_get(ctx,name,default=None):
        if isinstance(ctx,dict):
            return ctx.get(name,default)
        return getattr(ctx,name,default)

    def handler(ctx):
        ctx_check=_ctx_get(ctx,"check")
        if callable(ctx_check):
            ctx_check()
        ctx_inputs=_ctx_get(ctx,"inputs",{}) or {}
        ctx_params=_ctx_get(ctx,"parameters",{}) or {}
        if not isinstance(ctx_inputs,dict): ctx_inputs=dict(ctx_inputs)
        if not isinstance(ctx_params,dict): ctx_params=dict(ctx_params)

        # Privileged options strictly server-owned (b), never task params/inputs/facts.
        allow_cpu_fixture=b.get("allow_cpu_fixture",False) is True
        approve_gpu=b.get("approve_gpu",False) is True
        probe_fn=b.get("queue_idle_probe") if callable(b.get("queue_idle_probe")) else None
        if probe_fn is None:
            svc_probe=getattr(service,"queue_idle_probe",None)
            if callable(svc_probe):
                probe_fn=svc_probe

        # Outermost execution permission gates before touching paths or creating dirs.
        if not allow_cpu_fixture:
            if not approve_gpu:
                raise NativeHandlerGateError("EXPLICIT_GPU_APPROVAL_REQUIRED",
                    "native CUDA training requires explicit server-side approve_gpu=True")
            if not callable(probe_fn):
                raise NativeHandlerGateError("QUEUE_IDLE_PROBE_REQUIRED",
                    "native CUDA training requires a callable server queue_idle_probe")

        model_dir_raw=b.get("model_dir") if b.get("model_dir") is not None else ctx_inputs.get("model_dir")
        if not isinstance(model_dir_raw,str) or not model_dir_raw.strip():
            raise NativeHandlerGateError("MODEL_DIR_REQUIRED","model_dir required for native_hf.train")
        try:
            resolved_model=service.asset(model_dir_raw)
        except Exception as exc:
            raise NativeHandlerGateError("MODEL_DIR_UNAPPROVED",
                "model_dir must exist inside server approved_roots") from exc
        if not resolved_model.is_dir():
            raise NativeHandlerGateError("MODEL_DIR_UNAPPROVED","model_dir is not a directory")

        fit_credentials=b.get("fit_credentials")
        credential_provider_used=False
        if fit_credentials is None and callable(b.get("fit_credential_provider")):
            # Server-owned in-memory provider (e.g. configured inside the worker process):
            # credentials are fetched at handler time and only ever travel to the 06C
            # worker over the parent-owned stdin pipe, never through job.json.
            try:
                fit_credentials=b["fit_credential_provider"]()
            except Exception as exc:
                raise NativeHandlerGateError("FIT_CREDENTIAL_PROVIDER_FAILED",
                    "server fit_credential_provider raised "+type(exc).__name__) from exc
            credential_provider_used=True
        if not allow_cpu_fixture:
            if not isinstance(fit_credentials,list) or not fit_credentials:
                raise NativeHandlerGateError("FIT_CREDENTIALS_REQUIRED",
                    "native CUDA training requires non-empty server-admitted fit_credentials")
            if any(not isinstance(x,dict) or not x.get("vid") for x in fit_credentials):
                raise NativeHandlerGateError("FIT_CREDENTIAL_INVALID",
                    "each fit_credentials item must be an object carrying vid")

        eff_raw=b.get("effective_config") or ctx_inputs.get("effective_config") or ctx_params.get("effective_config")
        from ..contracts.studio import EffectiveConfig
        from .r41_preference import R41_ENGINEERING_MAX_STEPS, compile_r41_effective_config
        eff_compiled_from_parameters=False
        if eff_raw is None:
            # No precompiled config: compile the plan node's R41 settings with the
            # server-owned device. Browser facts/parameters never choose the device.
            device=b.get("device")
            if device is None:
                raise NativeHandlerGateError("DEVICE_REQUIRED",
                    "native_hf.train requires a server-owned device to compile node parameters")
            settings=ctx_params.get("r41_settings") if isinstance(ctx_params.get("r41_settings"),dict) else ctx_params
            if not isinstance(settings,dict) or not settings:
                raise NativeHandlerGateError("EFFECTIVE_CONFIG_REQUIRED",
                    "effective_config or R41 node parameters required for native_hf.train")
            unknown=sorted(set(settings)-_NATIVE_R41_NODE_PARAM_KEYS)
            if unknown:
                raise NativeHandlerGateError("UNKNOWN_NODE_PARAMETER",
                    "node parameters outside the R41 setting set are refused: "+", ".join(unknown))
            if not (set(settings)&{"max_steps","steps","rank","learning_rate","peak_lr"}):
                raise NativeHandlerGateError("EFFECTIVE_CONFIG_REQUIRED",
                    "node parameters carry no R41 training settings")
            norm=dict(settings)
            for param_key,setting_key in (("learning_rate","peak_lr"),("max_steps","steps"),
                                          ("lr_scheduler_type","decay"),("max_grad_norm","clip")):
                if param_key in settings:
                    if setting_key in settings and \
                            _dag_canonical(settings[setting_key])!=_dag_canonical(settings[param_key]):
                        raise NativeHandlerGateError("AMBIGUOUS_PARAMETER",
                            f"node parameters {param_key} and {setting_key} disagree")
                    norm[setting_key]=settings[param_key]
            if type(norm.get("steps")) is not int or norm["steps"]<1:
                raise NativeHandlerGateError("EFFECTIVE_CONFIG_REQUIRED",
                    "node parameters must carry an explicit integer max_steps")
            try:
                eff=compile_r41_effective_config(
                    norm,device,max_steps=norm["steps"],warmup_steps=norm.get("warmup_steps"),
                    project_id=b.get("project_id"))
            except Exception as exc:
                raise NativeHandlerGateError("EFFECTIVE_CONFIG_COMPILE_FAILED",
                    "node parameters do not compile to an R41 EffectiveConfig: "+type(exc).__name__) from exc
            eff_compiled_from_parameters=True
        else:
            eff=EffectiveConfig.from_dict(eff_raw.to_dict() if hasattr(eff_raw,"to_dict") else dict(eff_raw))
        # Small engineering budgets only: the frozen 800-step research run is never
        # executable through the stock service (server may tighten, not exceed 64).
        max_steps_cap=b.get("max_engineering_steps",R41_ENGINEERING_MAX_STEPS)
        if type(max_steps_cap) is not int or not (1<=max_steps_cap<=64):
            raise NativeHandlerGateError("INVALID_SERVER_OPTION",
                "max_engineering_steps must be an int in 1..64")
        steps=eff.parameters.get("max_steps")
        if isinstance(steps,int) and steps>max_steps_cap:
            raise NativeHandlerGateError("LONG_TRAINING_BUDGET_REFUSED",
                f"max_steps={steps} exceeds the server engineering budget cap {max_steps_cap}")

        # Tokenizer identity bridge: verify pinned identity against verified local
        # tokenizer files and canonicalize to 06C semantic object digest for 06C.
        sr_raw=b["start_ref"] if "start_ref" in b else ctx_inputs.get("start_ref",ctx_params.get("start_ref"))
        sr_for_hymt=sr_raw
        tok_bridge_info=None
        if sr_raw is not None:
            from .plan_compiler import canonicalize_start_ref_tokenizer_pin,TokenizerIdentityMismatchError
            try:
                sr_for_hymt,bridge_info=canonicalize_start_ref_tokenizer_pin(
                    sr_raw,model_dir=str(resolved_model),project_id=eff.project_id)
            except TokenizerIdentityMismatchError as exc:
                raise NativeHandlerGateError("WRONG_START_J",
                    "start_ref tokenizer_digest does not match bound model tokenizer") from exc
            except Exception as exc:
                raise NativeHandlerGateError("WRONG_START_J",
                    "start_ref tokenizer pin verification failed: "+type(exc).__name__) from exc
            tok_bridge_info={
                "algorithm":bridge_info.get("algorithm"),
                "original_tokenizer_digest":bridge_info.get("bridged_from_tokenizer_digest"),
                "canonical_tokenizer_digest":sr_for_hymt.get("tokenizer_digest"),
                "verified_local_files":bool(bridge_info.get("verified_local_files")),
            }

        b_hymt={k:b[k] for k in _HYMT_PASSTHRU_BINDING_KEYS if k in b}
        if eff_compiled_from_parameters:
            # R41 non-training settings travel explicitly instead of being dropped.
            non_training=eff.non_training_parameters or {}
            if "adapter_mode" not in b_hymt and non_training.get("adapter"):
                b_hymt["adapter_mode"]=non_training["adapter"]
            if "snapshot_steps" not in b_hymt and non_training.get("snapshots"):
                b_hymt["snapshot_steps"]=list(non_training["snapshots"])
        b_hymt["model_dir"]=str(resolved_model)
        b_hymt["effective_config"]=eff.to_dict()
        b_hymt["allow_cpu_fixture"]=allow_cpu_fixture
        b_hymt["approve_gpu"]=approve_gpu
        if sr_raw is not None:
            b_hymt["start_ref"]=sr_for_hymt
        if allow_cpu_fixture:
            if "fit_rows" in b: b_hymt["fit_rows"]=b["fit_rows"]
            if fit_credentials is not None: b_hymt["fit_credentials"]=fit_credentials
            if callable(probe_fn): b_hymt["queue_idle_probe"]=probe_fn
        else:
            b_hymt["queue_idle_probe"]=probe_fn
            b_hymt["fit_credentials"]=fit_credentials

        from .hymt import make_dag_handler
        inner=make_dag_handler(b_hymt,service=service,
                               store=store or getattr(service,"store",None),launch_fn=launch_fn)
        out=inner(ctx)
        if isinstance(out,dict):
            out=dict(out)
            if tok_bridge_info is not None:
                out["tokenizer_identity_bridge"]=tok_bridge_info
            if not allow_cpu_fixture:
                out["fit_credentials_channel"]="STDIN_PIPE_NOT_PERSISTED"
                out["fit_credential_provider_used"]=credential_provider_used
        return out

    handler.__name__="native_hf.train"
    return handler


register_native_dag_handler("native_hf.train",_make_native_hf_train_handler)


def _make_r41_preference_handler(which):
    """Builtin factory adapter for the R41 D1/D2 handlers (server-owned bindings only)."""
    from . import r41_preference
    maker = r41_preference.make_d1_handler if which == "d1" else r41_preference.make_d2_handler

    def factory(service,bindings,*,store=None,launch_fn=None):
        return maker(dict(bindings or {}),service=service,
                     store=store or getattr(service,"store",None))
    factory.__name__ = "r41_" + which + "_factory"
    return factory


def _register_builtin_r41_preference_handlers():
    from . import r41_preference
    for name, which in ((r41_preference.D1_HANDLER_NAME, "d1"),
                        (r41_preference.D2_HANDLER_NAME, "d2")):
        if name not in _NATIVE_DAG_HANDLER_FACTORIES:
            register_native_dag_handler(name, _make_r41_preference_handler(which))


_register_builtin_r41_preference_handlers()
# R6 delta P1-02: real default handlers named after their template capabilities, so a
# node resolves them without explicit bindings (node id -> capability binding -> capability).
# Registered through THIS module's registry functions on purpose: the worker runs this
# module twice (package import + ``__main__``), and each copy owns its own registry.
from .handlers import EXECUTION_FACTORIES as _EXECUTION_HANDLER_FACTORIES
for _name,_factory in _EXECUTION_HANDLER_FACTORIES:
    if _name not in _NATIVE_DAG_HANDLER_FACTORIES:
        register_native_dag_handler(_name,_factory)
_EXECUTION_HANDLER_NAMES=tuple(name for name,_ in _EXECUTION_HANDLER_FACTORIES)
_BUILTIN_NATIVE_HANDLER_NAMES=frozenset(
    {"native_hf.train", *(name for name in _NATIVE_DAG_HANDLER_FACTORIES if name.startswith("r41.")),
     *_EXECUTION_HANDLER_NAMES})


# ---------------------------------------------------------------------------
# Server-owned native configuration for fresh ApplicationService instances.
#
# Worker subprocesses build their own ApplicationService from the state root, so
# server callables (queue probes, credential providers, reviewers, loaders) do not
# cross the process boundary by themselves. Server Python registers configurators
# in-process; a worker additionally loads ONE server-process-owned bootstrap module
# named by the environment variable below. Neither path is reachable from HTTP,
# worker spec files, submission.json, plan facts or handler_bindings strings.
# ---------------------------------------------------------------------------

_NATIVE_SERVICE_CONFIGURATORS=[]
_NATIVE_SERVICE_CONFIGURATOR_LOCK=_native_threading.RLock()
_NATIVE_WORKER_CONFIG_ENV="XMODEL_EXT_NATIVE_WORKER_CONFIG"
_NATIVE_WORKER_CONFIG_SPEC_RE=_native_re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$")


def register_native_service_configurator(fn,*,replace=False):
    """Register an in-process server configurator ``fn(service)`` (server Python only)."""
    if isinstance(fn,str) or not callable(fn):
        raise ValueError("native service configurator must be a server callable, never a string path")
    if type(replace) is not bool:
        raise ValueError("replace must be bool")
    with _NATIVE_SERVICE_CONFIGURATOR_LOCK:
        for i,existing in enumerate(_NATIVE_SERVICE_CONFIGURATORS):
            if existing is fn:
                if replace:
                    _NATIVE_SERVICE_CONFIGURATORS[i]=fn
                return
        _NATIVE_SERVICE_CONFIGURATORS.append(fn)


def unregister_native_service_configurators():
    with _NATIVE_SERVICE_CONFIGURATOR_LOCK:
        _NATIVE_SERVICE_CONFIGURATORS.clear()


def _native_worker_bootstrap_spec():
    """Validate the server-process-owned worker bootstrap spec (``module:function``)."""
    spec=os.environ.get(_NATIVE_WORKER_CONFIG_ENV,"").strip()
    if not spec:
        return None
    if len(spec)>200 or not _NATIVE_WORKER_CONFIG_SPEC_RE.fullmatch(spec):
        raise ValueError(_NATIVE_WORKER_CONFIG_ENV+" must be a 'module:function' import spec")
    return spec


def _apply_native_service_configurators(service,*,worker_bootstrap=False):
    """Apply server-owned native configuration to a fresh ApplicationService."""
    with _NATIVE_SERVICE_CONFIGURATOR_LOCK:
        configurators=list(_NATIVE_SERVICE_CONFIGURATORS)
    for fn in configurators:
        fn(service)
    if worker_bootstrap:
        spec=_native_worker_bootstrap_spec()
        if spec is not None:
            from importlib import import_module
            module_name,function_name=spec.rsplit(":",1)
            fn=getattr(import_module(module_name),function_name)
            if not callable(fn):
                raise ValueError(_NATIVE_WORKER_CONFIG_ENV+" does not name a callable")
            fn(service)
    return service


def _native_handler_callables_for(service,name):
    """Per-handler server callables held in process memory (never serialized)."""
    raw=getattr(service,"native_handler_callables",None) or {}
    if not isinstance(raw,dict):
        raise ValueError("service.native_handler_callables must be a dict keyed by registered native handler name")
    entry=raw.get(name,{})
    if not isinstance(entry,dict):
        raise ValueError("native handler callables entry must be a dict for "+str(name))
    return dict(entry)


import unicodedata as _native_unicodedata

_NATIVE_STATIC_SECRET_KEY_HINTS=(
    "credential","secret","password","passphrase","privatekey","apikey","hmac",
    "signature","authorization","accesstoken","refreshtoken","authtoken","cookie",
)


def _normalized_native_static_key(key):
    """Separator-free, Unicode-folded key text so camelCase / dotted / accented
    spellings (``PrivateKey``, ``credİential``, ``passwÖrd``) still match hints."""
    text=_native_unicodedata.normalize("NFKD",str(key)).casefold()
    return "".join(ch for ch in text if ch.isalnum())


def _reject_secret_native_static_keys(key,value,*,path="",depth=0):
    """Refuse secret-bearing keys anywhere inside options that will be persisted.

    Recurses through dicts and lists of any nesting so a credential wrapped in
    ``[[{...}]]`` is rejected just like a top-level ``credential`` key.
    """
    lowered=_normalized_native_static_key(key)
    if any(hint in lowered for hint in _NATIVE_STATIC_SECRET_KEY_HINTS):
        raise ValueError("secret-like key not allowed in persisted native static options: "
                         +(path+str(key)))
    if isinstance(value,dict):
        if depth>=8:
            raise ValueError("native static options nested too deeply")
        for k,v in value.items():
            _reject_secret_native_static_keys(k,v,path=path+str(key)+".",depth=depth+1)
    elif isinstance(value,(list,tuple)):
        if depth>=8:
            raise ValueError("native static options nested too deeply")
        for item in value:
            _reject_secret_native_static_keys(key,item,path=path+str(key)+".",depth=depth+1)


def _native_static_bindings_for_persist(service):
    """Extract JSON-safe static server options for digest-bound submission.json.

    Callables (queue_idle_probe / launch_fn) are NEVER serialized; they only come
    from server-owned ApplicationService attributes at runtime.
    """
    raw=getattr(service,"native_handler_options",None)
    if raw is None: return {}
    if not isinstance(raw,dict):
        raise ValueError("service.native_handler_options must be a dict keyed by registered native handler name")
    clean={}
    for name,opts in raw.items():
        if name not in registered_native_dag_handler_names():
            raise ValueError("native_handler_options references unregistered handler: "+str(name))
        if opts is None: continue
        if not isinstance(opts,dict):
            raise ValueError("native_handler_options entry must be a dict for "+str(name))
        sub={}
        for k,v in opts.items():
            if not isinstance(k,str) or not k or len(k)>120:
                raise ValueError("native static option keys must be non-empty strings <=120 chars")
            # Static options are digest-bound into submission.json on disk: credentials
            # and other secrets must never be supplied here (use in-memory callables).
            _reject_secret_native_static_keys(k,v)
            if callable(v):
                raise ValueError("callable value not allowed in native static options: "+str(k))
            try:
                sub[k]=loads(_dag_canonical(v).decode("utf-8"))
            except Exception as exc:
                raise ValueError("native static option must be canonical JSON: "+str(k)) from exc
        clean[name]=sub
    return clean


def _build_native_dag_handlers_for_service(service,*,native_bindings=None,launch_fn=None,
                                          only_names=None,store=None):
    names=list(registered_native_dag_handler_names())
    if only_names is not None:
        want=set(only_names)
        names=[n for n in names if n in want]
    handlers={}
    for name in names:
        b_for={}
        if native_bindings is not None:
            if not isinstance(native_bindings,dict):
                raise ValueError("native_bindings must be a JSON object keyed by handler name")
            cand=native_bindings.get(name)
            if cand is not None:
                if not isinstance(cand,dict):
                    raise ValueError("native handler bindings entry must be an object for "+name)
                b_for=dict(cand)
        # In-memory server callables/configuration for this handler (never serialized).
        # A key must come from static options OR in-memory configuration, never both.
        for k,v in _native_handler_callables_for(service,name).items():
            if k in b_for:
                raise ValueError("native handler option "+name+"."+k+
                                 " is defined by both static options and in-memory configuration")
            b_for[k]=v
        fac=_native_dag_handler_factory(name)
        h=fac(service,b_for,store=store or getattr(service,"store",None),launch_fn=launch_fn)
        if not callable(h):
            raise ValueError("native handler factory did not return callable: "+name)
        handlers[name]=h
    return handlers


def _06a_run_spec(project_id,plan_digest,graph_digest,namespace="engineering_fixture"):
    from ..contracts import RunSpec
    return RunSpec.create(project_id,namespace,_dag_digest({"r6-06a-recipe":1}),
                          {"plan_digest":plan_digest},{"dag.engine":_DAG_ADAPTER},
                          {"plan_digest":plan_digest,"graph_digest":graph_digest,
                           "scope":"R6_06A_DAG"})


def _06a_validate_handler_bindings(handler_bindings,execution_mode="cpu_engineering"):
    from .engine import default_cpu_engineering_handlers
    if handler_bindings is None: return {}
    if not isinstance(handler_bindings,dict):
        raise ValueError("handler_bindings must be a JSON object")
    if execution_mode=="native_hf":
        allowed=set(registered_native_dag_handler_names())
        err_msg="handler_bindings only allow registered server native handlers: "
    else:
        # CPU engineering mode (and any non-native call with default arguments)
        # stays strictly on the three server CPU engineering handlers.
        allowed=set(default_cpu_engineering_handlers())
        err_msg="handler_bindings only allow server CPU engineering handlers: "
    clean={}
    for k,v in handler_bindings.items():
        if not isinstance(k,str) or not k.strip() or len(k)>200:
            raise ValueError("invalid handler_bindings key")
        if not isinstance(v,str) or v not in allowed:
            raise ValueError(err_msg+str(v))
        clean[k]=v
    return clean


def _06a_load_intent(service,project_id,plan_id,run_id):
    with _05c_run_intent_db(service) as db:
        row=db.execute("SELECT * FROM plan_run_intents WHERE project_id=? AND run_id=?",
                       (project_id,run_id)).fetchone()
    if row is None:
        raise PlanCompilerGateError(404,"运行意向不存在或不属于该项目",["RUN_INTENT_NOT_FOUND"])
    if row["plan_id"]!=plan_id:
        raise PlanCompilerGateError(404,"运行意向不属于路径指定的 plan_id",["RUN_INTENT_PLAN_MISMATCH"])
    if row["state"]!="HOLD":
        raise PlanCompilerGateError(409,"运行意向当前不是可派发的 HOLD 状态",["RUN_INTENT_NOT_HOLD"])
    return dict(row)


def _06a_live_admission(service,intent,*,full_recheck,credential=None):
    """Live confirmation + optional full live FIT/environment/input re-validation.

    Replay (full_recheck=False) still re-verifies live admission whenever a request
    credential is presented or the preflight involves FIT admission, so replay with a
    missing/wrong/cross-view credential can never bypass admission.
    """
    from ..contracts.studio import PlanRevision
    store=_05c_authority_store(service)
    _05c_current_valid_confirmation(store,service,intent["project_id"],intent["plan_digest"],
                                    intent["preflight_digest"],intent["confirmation_id"])
    need_recheck=bool(full_recheck or credential is not None or _05c_preflight_has_fit_admission(
        store,intent["project_id"],intent["plan_digest"],intent["preflight_digest"]))
    if need_recheck:
        compiler=_05c_compiler(service,credential=credential)
        vs=compiler.verify_run_submission(
            project_id=intent["project_id"],plan_digest=intent["plan_digest"],
            preflight_digest=intent["preflight_digest"],confirmed=True,
            confirmation_id=intent["confirmation_id"],credential=credential)
        if not vs.get("ok") or not vs.get("accepted_for_dispatch"):
            reasons=[r for r in (vs.get("reasons") or []) if isinstance(r,str) and r]
            reasons=reasons or ["PREFLIGHT_NOT_READY"]
            raise PlanCompilerGateError(409,"06A 派发前实时准入复核未通过（live FIT/环境/确认复核）",reasons)
    try:
        body=store.get_plan(intent["project_id"],intent["plan_digest"])
        pobj=PlanRevision.from_dict(body)
    except Exception as exc:
        raise PlanCompilerGateError(409,"服务端计划记录完整性校验失败",
                                    ["PLAN_INVALID_OR_DIGEST_MISMATCH"]) from exc
    if pobj.digest!=intent["plan_digest"] or pobj.project_id!=intent["project_id"] or \
            pobj.plan_id!=intent["plan_id"] or not isinstance(pobj.graph,dict):
        raise PlanCompilerGateError(409,"计划摘要、项目或 plan_id 与运行意向不一致",
                                    ["PLAN_ID_MISMATCH"])
    return pobj


def _06a_plan_dispatch(service,project_id,plan_id,*,plan_digest=None,preflight_digest=None,
                       confirmation_id=None,confirmed=False,request_key=None,run_id=None,
                       execution_mode="cpu_engineering",background=False,facts=None,
                       handler_bindings=None,credential=None):
    service.store.project(project_id)
    _05c_validate_credential_input(credential)
    if execution_mode not in _DAG_EXECUTION_MODES:
        raise PlanCompilerGateError(409,
            "06A 派发 execution_mode 仅支持 cpu_engineering 或显式 native_hf；不支持 gpu_training 别名",
            ["EXECUTION_MODE_NOT_SUPPORTED"])
    if confirmed is not True:
        raise PlanCompilerGateError(409,"显式派发必须 confirmed=True（确认仅表达意愿，不授予训练权限）",
                                    ["CONFIRMATION_REQUIRED"])
    if facts is not None and not isinstance(facts,dict):
        raise ValueError("facts must be a JSON object")
    facts_clean=facts if facts is not None else {}
    _dag_canonical(facts_clean)
    hb_clean=_06a_validate_handler_bindings(handler_bindings,execution_mode=execution_mode)
    if type(background) is not bool:
        raise ValueError("background must be bool")

    if run_id is not None:
        intent=_06a_load_intent(service,project_id,plan_id,run_id)
        if preflight_digest is not None and preflight_digest!=intent["preflight_digest"]:
            raise PlanCompilerGateError(409,"preflight_digest 与运行意向不一致",["PREFLIGHT_DIGEST_MISMATCH"])
        if plan_digest is not None and plan_digest!=intent["plan_digest"]:
            raise PlanCompilerGateError(409,"plan_digest 与运行意向不一致",["PLAN_DIGEST_MISMATCH"])
        if confirmation_id is not None and confirmation_id!=intent["confirmation_id"]:
            raise PlanCompilerGateError(409,"confirmation_id 与运行意向不一致",["CONFIRMATION_MISMATCH"])
        if request_key is not None and request_key!=intent["request_key"]:
            raise PlanCompilerGateError(409,"request_key 与运行意向不一致",["IDEMPOTENCY_KEY_CONFLICT"])
        # Full live admission runs on first dispatch; replay also re-verifies live
        # FIT admission with this request's credential (see _06a_live_admission).
        existing=service.store.dag_run(intent["run_id"],required=False)
        pobj=_06a_live_admission(service,intent,full_recheck=existing is None,credential=credential)
    else:
        missing_reasons={"plan_digest":"PLAN_DIGEST_REQUIRED",
                         "preflight_digest":"PREFLIGHT_DIGEST_REQUIRED",
                         "confirmation_id":"CONFIRMATION_REQUIRED",
                         "request_key":"IDEMPOTENCY_KEY_REQUIRED"}
        for name,val in (("plan_digest",plan_digest),("preflight_digest",preflight_digest),
                         ("confirmation_id",confirmation_id),("request_key",request_key)):
            if not isinstance(val,str) or not val.strip():
                raise PlanCompilerGateError(400,"直接派发缺少必填参数 "+name,
                                            [missing_reasons[name]])
        _05c_load_stored_plan_preflight(_05c_authority_store(service),project_id,plan_id,
                                        plan_digest,preflight_digest)
        submit=_05c_plan_run_submit(service,project_id,plan_id,plan_digest=plan_digest,
            preflight_digest=preflight_digest,confirmed=True,request_key=request_key,
            confirmation_id=confirmation_id,credential=credential)
        intent=_06a_load_intent(service,project_id,plan_id,submit["run_id"])
        existing=service.store.dag_run(intent["run_id"],required=False)
        pobj=_06a_live_admission(service,intent,full_recheck=existing is None,credential=credential)

    # Every explicit binding must name a node id or capability of THIS plan (no any-intersection).
    node_ids={str(n.get("id")) for n in (pobj.graph.get("nodes") or []) if isinstance(n,dict)}
    node_caps={str(n.get("capability")) for n in (pobj.graph.get("nodes") or [])
               if isinstance(n,dict) and n.get("capability") is not None}
    unknown=sorted(k for k in hb_clean if k not in node_ids and k not in node_caps)
    if unknown:
        raise PlanCompilerGateError(400,"handler_bindings 引用了计划中不存在的节点或 capability: "+", ".join(unknown),
                                    ["HANDLER_BINDING_TARGET_UNKNOWN"])
    _06a_execution_coverage(service,pobj,intent,execution_mode=execution_mode,handler_bindings=hb_clean,
                            facts=facts_clean)

    return _06a_materialize_dag_run(service,intent,pobj,execution_mode=execution_mode,
        background=background,facts=facts_clean,handler_bindings=hb_clean)


def _06a_available_handlers(execution_mode):
    from .coverage import handler_names_for_mode
    if execution_mode=="native_hf":
        return handler_names_for_mode("native_hf",registered_native_dag_handler_names())
    return handler_names_for_mode("cpu_engineering")


def _06a_native_policy(service):
    """Server-owned training device policy aggregated over all native handler options."""
    opts=getattr(service,"native_handler_options",None) or {}
    if not isinstance(opts,dict):
        return {"cpu_fixture":False,"approve_gpu":False}
    cpu=any(isinstance(o,dict) and o.get("allow_cpu_fixture") is True for o in opts.values())
    gpu=any(isinstance(o,dict) and o.get("approve_gpu") is True for o in opts.values())
    return {"cpu_fixture":bool(cpu),"approve_gpu":bool(gpu)}


def _06a_worker_state(service):
    probe=getattr(service,"execution_worker_probe",None)
    if not callable(probe):
        return None
    try:
        state=probe()
    except Exception as exc:
        return {"state":"OFFLINE","detail":type(exc).__name__}
    if isinstance(state,dict):
        return {"state":"OFFLINE" if state.get("state")=="OFFLINE" else "ONLINE","detail":state.get("detail")}
    return None


def _06a_environment(service,store,intent,preflight):
    """Evaluated capability snapshot for the plan's bound environment (read-only, never probes)."""
    env=(preflight or {}).get("environment") if isinstance(preflight,dict) else None
    if isinstance(env,dict) and ("cuda_available" in env or "gpu" in env):
        return env
    ref=None
    try:
        plan=store.get_plan(intent["project_id"],intent["plan_digest"])
        ref=(plan.get("bindings") or {}).get("environment") if isinstance(plan,dict) else None
    except Exception:
        ref=None
    if isinstance(env,dict) and env.get("id") and env.get("project_id"):
        ref=ref or env
    if not isinstance(ref,dict) or not ref.get("id"):
        return env if isinstance(env,dict) else {}
    try:
        snap=service.environments.get_snapshot(ref)
    except Exception:
        return env if isinstance(env,dict) else {}
    return snap.to_dict() if hasattr(snap,"to_dict") else dict(snap)


def _05c_coverage(service,graph,*,preflight=None,execution_mode="native_hf",handler_bindings=None,facts=None,
                  require_decidable_conditions=False):
    """Execution-path coverage of one graph under the server's handlers and policy (pure read).

    The dispatch gate sets ``require_decidable_conditions``: a conditional node whose facts
    were not supplied would only WAIT in the engine, so the dispatch is refused up front.
    """
    from .coverage import coverage, COVERAGE_SCHEMA
    pf=dict(preflight) if isinstance(preflight,dict) else {}
    if pf:
        pf["environment"]=_06a_environment(service,_05c_authority_store(service),
                                           {"project_id":pf.get("project_id"),"plan_digest":pf.get("plan_digest")},pf)
    try:
        return coverage(graph,execution_mode=execution_mode,handler_bindings=handler_bindings,
                        available_handlers=_06a_available_handlers(execution_mode),
                        preflight=pf or None,facts=facts,policy=_06a_native_policy(service),
                        worker=_06a_worker_state(service),
                        require_decidable_conditions=bool(require_decidable_conditions))
    except Exception as exc:
        return {"schema":COVERAGE_SCHEMA,"execution_mode":execution_mode,"status":"UNKNOWN","startable":False,
                "template_savable":None,"plan_creatable":None,"plan_startable":False,"required":[],"optional":[],
                "nodes":[],"missing":[],"waiting":[],"placeholder_nodes":[],
                "error":type(exc).__name__+": "+str(exc)[:160],"training_authorized":False,"gpu_allocated":False}


def _06a_execution_coverage(service,pobj,intent,*,execution_mode,handler_bindings,facts):
    """P1-02: whole required-subgraph preflight before any Run is materialized.

    A plan whose mandatory path lacks a usable handler is refused (409 with per-node
    reasons and resolutions) instead of starting and parking forever in NO_CPU_HANDLER;
    a plan waiting on resources (device not granted, GPU environment missing, worker
    offline) is refused with the same per-node detail.
    """
    from .coverage import coverage
    store=_05c_authority_store(service)
    try:
        pf=store.get_preflight(intent["project_id"],intent["preflight_digest"],
                               expected_plan_digest=intent["plan_digest"])
    except Exception:
        pf=None
    preflight=pf.to_dict() if hasattr(pf,"to_dict") else (dict(pf) if isinstance(pf,dict) else {})
    preflight=dict(preflight)
    preflight["environment"]=_06a_environment(service,store,intent,preflight)
    cov=_05c_coverage(service,pobj.graph,preflight=preflight,execution_mode=execution_mode,
                      handler_bindings=handler_bindings,facts=facts,require_decidable_conditions=True)
    if cov["status"]!="READY":
        missing=[m["node_id"]+":"+str(m["capability"] or "") for m in cov["missing"]]
        waiting=[w["node_id"]+":"+",".join(w["reasons"]) for w in cov["waiting"]]
        if cov["status"]=="MISSING_IMPLEMENTATION":
            code="EXECUTION_COVERAGE_INCOMPLETE"
            detail="执行路径覆盖不完整：必需节点缺少可用 handler（"+", ".join(missing)+"）；计划未启动，不会进入 NO_CPU_HANDLER 等待"
            reasons=[code,"MISSING_IMPLEMENTATION"]+missing
        else:
            code="EXECUTION_WAITING_RESOURCE"
            detail="执行路径尚有节点等待资源（"+", ".join(waiting)+"）；请按节点说明处理后重试"
            reasons=[code,"WAITING_RESOURCE"]+waiting
        raise PlanCompilerGateError(409,detail,reasons,extra={"execution_coverage":cov})
    return cov


def _06a_materialize_dag_run(service,intent,pobj,*,execution_mode,background,facts,handler_bindings):
    from .engine import prepare_dag_graph
    from .state import StateConflict
    from ..contracts import RunSpec
    project_id=intent["project_id"]
    plan_digest=intent["plan_digest"]
    graph=pobj.graph
    prepared=prepare_dag_graph(graph)
    graph_digest=prepared["graph_digest"]
    run_id=intent["run_id"]
    if not (isinstance(run_id,str) and len(run_id)==32 and all(c in "0123456789abcdef" for c in run_id)):
        run_id=_dag_digest({"r6-06a-run-id":True,"intent_run_id":intent["run_id"],
                           "project_id":project_id})[:32]
    is_native=(execution_mode=="native_hf")
    native_static=_native_static_bindings_for_persist(service) if is_native else {}
    req_dg_body={
        "scope":"r6-06a-dispatch-request","project_id":project_id,"plan_digest":plan_digest,
        "public_request_key":intent["request_key"],"execution_mode":execution_mode,
        "facts":facts,"handler_bindings":handler_bindings}
    if is_native:
        req_dg_body["native_bindings"]=native_static
    request_digest=_dag_digest(req_dg_body)
    existing=service.store.dag_run(run_id,required=False)
    if existing is not None:
        if existing["request_digest"]!=request_digest or existing["plan_digest"]!=plan_digest:
            raise PlanCompilerGateError(409,"request_key 已绑定到另一派发内容（同键异内容冲突）",
                                        ["IDEMPOTENCY_KEY_CONFLICT"])
        if background and service.store.run(run_id)["state"]=="QUEUED":
            service.start_run_supervisor()
        return _dag_run_view(service,run_id,replayed=True)

    run_spec=_06a_run_spec(project_id,plan_digest,graph_digest,
                          namespace=("application" if is_native else "engineering_fixture"))
    internal_key=_dag_digest({"r6-06a-run-request":True,"project_id":project_id,
                              "public_request_key":intent["request_key"]})
    stage_order=[n["id"] for n in prepared["nodes"]]
    tasks=[{"task_id":nid,"kind":(prepared["node_map"][nid].get("kind") or "capability"),
            "human_gate":1 if (prepared["node_map"][nid].get("kind")=="human" or
                              prepared["node_map"][nid].get("human_gate")) else 0}
           for nid in stage_order]

    # Publish submission.json BEFORE runs row becomes QUEUED so supervisor can never
    # claim a persisted run whose submission descriptor is missing.
    run_dir=_run_dir_for(service,run_id)
    run_dir.mkdir(parents=True,exist_ok=True)
    binding={"kind":_DAG_WORKER_KIND,"plan_digest":plan_digest,
             "preflight_digest":intent["preflight_digest"],
             "confirmation_id":intent["confirmation_id"],"handler_bindings":handler_bindings}
    run_namespace="application" if is_native else "engineering_fixture"
    summary={"version":RUN_SERVICE_VERSION,"project_id":project_id,"kind":_DAG_WORKER_KIND,
             "expected_plan_digest":plan_digest,"run_spec_id":run_spec.identity,
             "namespace":run_namespace,"admission_scope":"R6_06A_LIVE_PLAN_ADMISSION",
             "cpu_engineering":not is_native,"native_training":bool(is_native)}
    if is_native:
        binding["execution_mode"]="native_hf"
        binding["native_bindings"]=native_static
    sub_body={
        "version":RUN_SERVICE_VERSION,"run_id":run_id,"project_id":project_id,
        "request_key":intent["request_key"],"kind":_DAG_WORKER_KIND,"scope":_DAG_SCOPE,
        "namespace":run_namespace,"expected_plan_digest":plan_digest,
        "plan_digest":plan_digest,"preflight_digest":intent["preflight_digest"],
        "plan_id":run_spec.identity,"summary":summary,"summary_digest":_dag_digest(summary),
        "admission_scope":"R6_06A_LIVE_PLAN_ADMISSION","stage_order":stage_order,
        "native_training":bool(is_native),"binding":binding,"binding_digest":_dag_digest(binding),
        "created_at":time.time(),"training_authorized":False,"application_runnable":False,
        "candidate_only":True,
    }
    sub_body["submission_digest"]=_dag_digest(sub_body)
    sub_path=run_dir/"submission.json"
    try:
        _atomic_write_json(sub_path,sub_body,exclusive=True)
    except FileExistsError:
        old=_read_canonical_json(sub_path,max_bytes=4*1024*1024,inside=run_dir)
        if old.get("plan_digest")!=plan_digest or old.get("request_key")!=intent["request_key"] or \
                old.get("binding_digest")!=sub_body["binding_digest"]:
            raise PlanCompilerGateError(409,"request_key 已绑定到另一运行提交",
                                        ["IDEMPOTENCY_KEY_CONFLICT"])

    meta={
        "project_id":project_id,"plan_digest":plan_digest,"plan_id":intent["plan_id"],
        "preflight_digest":intent["preflight_digest"],
        "confirmation_id":intent["confirmation_id"],"intent_run_id":intent["run_id"],
        "public_request_key":intent["request_key"],"request_digest":request_digest,
        "execution_mode":execution_mode,"graph_digest":graph_digest,"graph":graph,
        "facts":facts,"options":{"handler_bindings":handler_bindings,
                                 "cpu_engineering":not is_native,"training_authorized":False,
                                 **({"native_training":True} if is_native else {})},
    }
    try:
        row=service.store.start_dag_run(run_spec,internal_key,meta,tasks,run_id=run_id,
                                        expected_plan_id=run_spec.identity)
    except StateConflict as exc:
        raise PlanCompilerGateError(409,str(exc) or "request_key 冲突",["IDEMPOTENCY_KEY_CONFLICT"]) from exc
    if background and row["state"]=="QUEUED":
        service.start_run_supervisor()
    return _dag_run_view(service,run_id,replayed=bool(row.get("dag_replayed",False)))


def _06a_plan_dag_list(service,project_id,*,plan_id=None,plan_digest=None,limit=50,cursor=None):
    service.store.project(project_id)
    if plan_digest is None and plan_id is not None:
        rows,next_cursor=_dag_list_by_plan_column(service,project_id,plan_id,limit,cursor)
        items=[_dag_run_summary_view(service,m["run_id"]) for m in rows]
        return {"items":items,"next":next_cursor,"project_id":project_id,"plan_id":plan_id,
                "training_authorized":False,"autostart":False}
    rows,next_cursor=service.store.list_dag_runs(project_id,plan_digest=plan_digest,
                                                limit=limit,cursor=cursor)
    items=[_dag_run_summary_view(service,m["run_id"]) for m in rows]
    return {"items":items,"next":next_cursor,"project_id":project_id,"plan_digest":plan_digest,
            "training_authorized":False,"autostart":False}


def _dag_list_by_plan_column(service,project_id,plan_key,limit,cursor):
    store=service.store
    require_(type(limit) is int and 1<=limit<=200,"invalid limit")
    sql=("SELECT * FROM dag_runs WHERE project_id=? AND (plan_id=? OR plan_digest=?)")
    args=[project_id,plan_key,plan_key]
    if cursor is not None:
        cj=loads(cursor) if isinstance(cursor,str) and cursor.startswith("{") else None
        if not isinstance(cj,dict) or not isinstance(cj.get("run_id"),str) or \
                not isinstance(cj.get("created_at"),(int,float)):
            raise ValueError("invalid cursor")
        sql+=" AND (created_at<? OR (created_at=? AND run_id<?))"
        args.extend([cj["created_at"],cj["created_at"],cj["run_id"]])
    sql+=" ORDER BY created_at DESC, run_id DESC LIMIT ?"
    args.append(limit+1)
    with store._db() as db:
        rows=db.execute(sql,tuple(args)).fetchall()
    page=rows[:limit]
    nxt=None
    if len(rows)>limit and page:
        from ..contracts import canonical
        nxt=canonical({"created_at":page[-1]["created_at"],"run_id":page[-1]["run_id"]}).decode("utf-8")
    out=[]
    for r in page:
        out.append(store._dag_from_row(r))
    return out,nxt


def require_(cond,msg):
    if not cond: raise ValueError(msg)


def _dag_available_actions(row,dr):
    st=row["state"]
    acts=[]
    if st=="QUEUED": acts.extend(["pause","cancel"])
    elif st=="RUNNING":
        if not row["cancel_requested"]: acts.append("cancel")
        if not dr.get("pause_requested"): acts.append("pause")
    elif st in ("PAUSED","WAITING_EXTERNAL","INTERRUPTED"):
        acts.extend(["resume","cancel"])
    elif st=="RECOVERY_REQUIRED":
        acts.append("cancel")
    elif st=="FAILED": acts.extend(["resume","retry"])
    elif st=="CANCELLED": acts.append("retry")
    return acts


def _dag_run_view(service,run_id,*,base=None,replayed=None):
    from .engine import DAG_TASK_TERMINAL_STATES
    store=service.store
    dr=store.dag_run(run_id)
    row=store.run(run_id)
    view=dict(base) if base is not None else _run_view(service,run_id)
    graph=dr["graph"]
    nodes={n["id"]:n for n in graph.get("nodes",[])}
    deps=graph.get("dependencies") or {}
    down={}
    for child,ps in deps.items():
        for p in ps:
            down.setdefault(p,[]).append(child)
    attempts=store.dag_attempts(run_id)
    by_task={}
    for a in attempts:
        by_task.setdefault(a["task_id"],[]).append(a)
    tasks=[]
    counts={}
    succ_ids=[];skips={}
    for t in store.dag_tasks(run_id):
        tid=t["task_id"]; st=t["status"]
        counts[st]=counts.get(st,0)+1
        n=nodes.get(tid,{})
        out=t.get("output") or {}
        outputs=out.get("outputs") if isinstance(out,dict) and "outputs" in out else (
            out if st=="SKIPPED" and isinstance(out,dict) else None)
        if st=="SUCCEEDED": succ_ids.append(tid)
        if st=="SKIPPED": skips[tid]=t.get("receipt_digest")
        t_attempts=[_dag_attempt_brief(a) for a in by_task.get(tid,[])]
        tasks.append({
            "id":tid,"task_id":tid,"position":t["position"],"kind":t["kind"],
            "capability":n.get("capability"),"status":st,"attempt":t["attempt"],
            "lease_generation":t["lease_generation"],"receipt_digest":t["receipt_digest"],
            "outputs":_redact_dag_detail(outputs),"output":_redact_dag_detail(t.get("output")),
            "code":(t["output"].get("code") if isinstance(t.get("output"),dict) else None),"policy_skip":st=="SKIPPED","succeeded":st=="SUCCEEDED",
            "skip_reason":t["skip_reason"],"block_reason":t["block_reason"],
            "wait_reason":t["wait_reason"],"handoff_id":t["handoff_id"],
            "human_gate":bool(t["human_gate"]),
            "dependencies":deps.get(tid,[]),"dependents":sorted(down.get(tid,[])),
            "required_parents":n.get("required_parents"),
            "conditional_parents":n.get("conditional_parents"),
            "terminal":st in DAG_TASK_TERMINAL_STATES,"attempts":t_attempts,
            "training_authorized":False,
        })
    total=len(tasks)
    completed=counts.get("SUCCEEDED",0)
    skipped=counts.get("SKIPPED",0)
    dr_outcome=dr.get("outcome")
    if dr_outcome is None and row["state"]=="COMPLETE": dr_outcome="SUCCEEDED"
    elif dr_outcome is None and row["state"]=="FAILED": dr_outcome="FAILED"
    elif dr_outcome is None and row["state"]=="CANCELLED": dr_outcome="CANCELLED"
    actions=_dag_available_actions(row,dr)
    handoffs=[{"handoff_id":h["handoff_id"],"task_id":h["task_id"],"state":h["state"],
               "channel":h["channel"],"preview_digest":h["preview_digest"],
               "manifest_digest":h["manifest_digest"],"return_digest":h["return_digest"]}
              for h in store.dag_handoffs(run_id)]
    cursor=dr.get("cursor")
    view.update({
        "project_id":dr["project_id"],"kind":_DAG_WORKER_KIND,"scope":_DAG_SCOPE,
        "plan_digest":dr["plan_digest"],"expected_plan_digest":dr["plan_digest"],
        "plan_revision_id":dr["plan_id"],"run_spec_digest":row["plan_id"],
        "intent_run_id":dr["intent_run_id"],"execution_mode":dr["execution_mode"],
        "preflight_digest":dr["preflight_digest"],
        "tasks":tasks,"task_counts":counts,"handoffs":handoffs,
        "outcome":dr_outcome,"run_outcome":dr_outcome,"park_reason":dr["park_reason"],
        "cursor":cursor,"cursor_digest":_dag_digest(cursor) if cursor is not None else None,
        "pause_requested":bool(dr.get("pause_requested")),
        "terminal":row["state"] in ("COMPLETE","FAILED","CANCELLED"),
        "recovery_required":row["state"] in ("RECOVERY_REQUIRED","INTERRUPTED"),
        "waiting_external":row["state"]=="WAITING_EXTERNAL",
        "progress":{"run_id":run_id,"plan_id":dr["plan_digest"],"state":row["state"],
                    "outcome":dr_outcome,"terminal":row["state"] in ("COMPLETE","FAILED","CANCELLED"),
                    "succeeded":completed,"skipped":skipped,"failed":counts.get("FAILED",0),
                    "blocked":counts.get("BLOCKED",0),"running":counts.get("RUNNING",0),
                    "pending":counts.get("PENDING",0),
                    "waiting_external":counts.get("WAITING_EXTERNAL",0),
                    "paused":counts.get("PAUSED",0),"completed":completed,
                    "completed_stages":succ_ids,"total":total,
                    "policy_skipped":list(skips)},
        "completed":completed,"total":total,"completed_stages":succ_ids,
        "available_actions":actions,
        "resume_available":"resume" in actions,
        "retry_available":"retry" in actions,
        "cancel_available":"cancel" in actions,
        "pause_available":"pause" in actions,
        "training_status":("NATIVE_HANDLERS_GATED" if dr.get("execution_mode")=="native_hf" else "NOT_TRAINING_CPU_ENGINEERING"),
        "quality_status":"UNEVALUATED","evaluation_status":"UNEVALUATED",
        "adoption_status":"NOT_DETERMINED","artifact_status":"NOT_RECHECKED",
        "native_training":(dr.get("execution_mode")=="native_hf"),"training_authorized":False,"application_training_evidence":False,
        "candidate_only":True,"application_runnable":False,"runnable":False,"autostart":False,
        "cpu_engineering":(dr.get("execution_mode")!="native_hf"),"gpu_allocated":False,"cuda_allocated":False,
        "cuda_context_resident":False,"autostart_enabled":False,
        "delivery_error":None,"verification_scope":"DAG_TASK_RECEIPTS",
        "events":_redact_dag_detail(row["events"]),
    })
    if replayed is not None:
        view["replayed"]=bool(replayed)
    # Expose current authoritative per-task receipts (from append-only task_attempts,
    # matched by dag_tasks.receipt_digest) rather than only the first stage_receipts row.
    cur_receipts=store.dag_stage_receipts(run_id)
    view["stages"]=[{"stage_id":t["task_id"],"task_id":t["task_id"],
                     "attempt":t["attempt"],"receipt":_redact_dag_detail(cur_receipts[t["task_id"]])}
                    for t in store.dag_tasks(run_id)
                    if t["status"]=="SUCCEEDED" and t["task_id"] in cur_receipts]
    return _jsonable(view)


def _dag_attempt_brief(a,redact=True):
    # Delta review (06B): attempt error strings and artifact paths are server-facing log
    # text too; they pass the same value redaction as event details.
    brief={"attempt_id":a["attempt_id"],"attempt":a["attempt"],"task_id":a["task_id"],
           "status":a["status"],"worker_generation":a["worker_generation"],
           "lease_generation":a["lease_generation"],"resource_kind":a["resource_kind"],
           "input_digest":a["input_digest"],"output_digest":a["output_digest"],
           "receipt_digest":a["receipt_digest"],"artifact_path":a["artifact_path"],
           "error_type":a["error_type"],"error_detail":a["error_detail"],
           "started_at":a["started_at"],"finished_at":a["finished_at"],
           "expires_at":a["expires_at"]}
    return _redact_dag_detail(brief) if redact else brief


def _redact_handoff_row(row):
    # Handoff ids, digests and cursor are protocol values the caller echoes back verbatim;
    # only the two payload carriers (worker outputs, external preview payload) are
    # execution-produced text and take the detail redaction.
    out=dict(row)
    for key in ("preview","return"):
        out[key]=_redact_dag_detail(out.get(key))
    return out


def _dag_run_summary_view(service,run_id):
    v=_dag_run_view(service,run_id)
    # Summary keeps task list compact but preserves DAG progress/attempt counts.
    v["tasks"]=[{k:t[k] for k in ("task_id","kind","status","attempt","receipt_digest",
                                  "policy_skip","handoff_id","wait_reason","block_reason")}
                for t in v["tasks"]]
    v.pop("events",None)
    return v


def _06a_task_detail(service,project_id,run_id,task_id,*,attempt=None,after=0,limit=50,redact=True):
    from ..contracts.identity import sha256 as _sha
    if attempt is not None and (type(attempt) is not int or attempt<1):
        raise ValueError("attempt must be a positive integer")
    require_(type(after) is int and after>=0 and type(limit) is int and 1<=limit<=500,
             "invalid event cursor or limit")
    service.store.project(project_id)
    row=_project_run_row(service,project_id,run_id)
    dr=service.store.dag_run(run_id,required=False)
    if dr is None:
        raise KeyError("not a durable DAG run")
    graph=dr["graph"]
    node=next((n for n in graph.get("nodes",[]) if n.get("id")==task_id),None)
    t=next((x for x in service.store.dag_tasks(run_id) if x["task_id"]==task_id),None)
    if t is None or node is None:
        raise KeyError("task not found in run")
    attempts=service.store.dag_attempts(run_id,task_id=task_id,attempt=attempt)
    handoffs=[h for h in service.store.dag_handoffs(run_id,task_id=task_id)]
    # The HTTP route keeps the default and never serves raw execution text. Only trusted
    # in-process consumers that must evaluate the real output (08A node refs) opt out.
    scrub=_redact_dag_detail if redact else (lambda value,depth=0: value)
    all_events=row["events"]
    evs=[e for e in all_events if (e["detail"].get("task_id")==task_id or
                                   e["detail"].get("stage_id")==task_id)]
    if attempt is not None:
        evs=[e for e in evs if e["detail"].get("attempt")==attempt]
    evs=[e for e in evs if e["sequence"]>after]
    page=evs[:limit]
    has_more=len(evs)>limit
    nxt=page[-1]["sequence"] if page else after
    items=scrub(page)
    logs=[{"sequence":e["sequence"],"kind":e["kind"],
           "text":"%s %s"%(e["kind"],_dag_digest(e["detail"])[:12]),"detail":e["detail"]}
          for e in items]
    deps=graph.get("dependencies") or {}
    downstream=sorted(k for k,ps in deps.items() if task_id in ps)
    return _jsonable({
        "run_id":run_id,"project_id":project_id,"plan_digest":dr["plan_digest"],
        "run_state":row["state"],"task_id":task_id,"node":scrub(node),
        "task":scrub(t),"status":t["status"],"attempt":t["attempt"],
        "input_refs":scrub(node.get("input_refs") if node.get("input_refs") is not None else node.get("inputs")),
        "bound_inputs":scrub(node.get("bound_inputs") or node.get("inputs")),
        "parameters":scrub(node.get("parameters")),"output":scrub(t.get("output")),
        "receipt_digest":t.get("receipt_digest"),
        "upstream":deps.get(task_id,[]),"downstream":downstream,
        "attempts":[_dag_attempt_brief(a,redact=redact) for a in attempts],
        "handoffs":[_redact_handoff_row(h) for h in handoffs] if redact else handoffs,
        "events":items,"logs":logs,"next":nxt,"next_cursor":nxt,"has_more":has_more,
        "after":after,"last_sequence":all_events[-1]["sequence"] if all_events else 0,
        "training_authorized":False,"autostart":False,
    })


def _06a_run_logs(service,project_id,run_id,*,after=0,limit=100,task_id=None,attempt=None):
    if type(after) is not int or after<0 or type(limit) is not int or not 1<=limit<=500:
        raise ValueError("invalid log cursor or limit")
    service.store.project(project_id)
    row=_project_run_row(service,project_id,run_id)
    dr=service.store.dag_run(run_id,required=False)
    if dr is None:
        raise KeyError("not a durable DAG run")
    evs=[]
    for e in row["events"]:
        d=e["detail"]
        if task_id is not None and not (d.get("task_id")==task_id or d.get("stage_id")==task_id):
            continue
        if attempt is not None and d.get("attempt")!=attempt:
            continue
        if e["sequence"]>after:
            evs.append(e)
    page=evs[:limit]
    nxt=page[-1]["sequence"] if page else after
    items=_redact_dag_detail(page)
    logs=[{"sequence":e["sequence"],"kind":e["kind"],
           "task_id":e["detail"].get("task_id") or e["detail"].get("stage_id"),
           "text":"%s %s"%(e["kind"],_dag_digest(e["detail"])[:12]),"detail":e["detail"]}
          for e in items]
    return {"run_id":run_id,"project_id":project_id,"items":items,"logs":logs,"events":items,
            "next":nxt,"next_cursor":nxt,"has_more":len(evs)>limit,"after":after,
            "last_sequence":row["events"][-1]["sequence"] if row["events"] else 0,
            "offline":False,"redacted":True}


def _06a_run_action(service,project_id,run_id,action,*,expected_generation=None,background=True,
                    task_id=None,facts=None,decision=None):
    service.store.project(project_id)
    _project_run_row(service,project_id,run_id)
    if service.store.dag_run(run_id,required=False) is None:
        raise KeyError("not a durable DAG run")
    if expected_generation is not None and (type(expected_generation) is not int or expected_generation<0):
        raise ValueError("expected_generation must be a non-negative integer")
    store=service.store
    if action=="cancel":
        res=store.cancel_dag_run(run_id,expected_generation=expected_generation)
        _cancel_dag_07b_jobs(service,run_id)
        out=_project_run_view(service,run_id)
        out["action_result"]=res
        return out
    if action=="pause":
        res=store.request_dag_pause(run_id,expected_generation=expected_generation)
        out=_project_run_view(service,run_id)
        out["action_result"]=res
        return out
    if action=="resume":
        store.reconcile_dag_attempts(run_id)
        row=store.resume_dag_run(run_id,expected_generation=expected_generation,facts=facts)
        if background and row["state"]=="QUEUED":
            service.start_run_supervisor()
        return _project_run_view(service,run_id)
    if action=="retry":
        store.reconcile_dag_attempts(run_id)
        row=store.retry_dag_run(run_id,task_id=task_id,expected_generation=expected_generation,
                                facts=facts)
        if background and row["state"]=="QUEUED":
            service.start_run_supervisor()
        return _project_run_view(service,run_id)
    if action=="human_decision":
        from .engine import build_external_task_receipt, verify_dag_task_receipt
        if not isinstance(task_id,str) or not task_id:
            raise ValueError("human_decision requires task_id")
        if decision is None:
            raise ValueError("human_decision requires decision payload")
        payload=decision if isinstance(decision,dict) else {"decision":decision}
        _dag_canonical(payload)
        t=next((x for x in store.dag_tasks(run_id) if x["task_id"]==task_id),None)
        if t is None: raise KeyError("task not found")
        dr=store.dag_run(run_id)
        by_id={x["task_id"]:x for x in store.dag_tasks(run_id)}
        deps=(dr["graph"].get("dependencies") or {}).get(task_id,[])
        input_digest=_dag_digest({"graph_digest":dr["graph_digest"],"task_id":task_id,
                                  "upstream":[{"parent":p,"receipt_digest":by_id[p]["receipt_digest"]}
                                              for p in deps if by_id.get(p,{}).get("receipt_digest")]})
        rrow=store.run(run_id)
        receipt=build_external_task_receipt(
            run_id=run_id,plan_id=rrow["plan_id"],plan_digest=dr["plan_digest"],
            graph_digest=dr["graph_digest"],task_id=task_id,input_digest=input_digest,
            upstream_receipt_digests=[x["receipt_digest"] for x in up_valid(by_id,deps)],
            outputs=payload,source="human_decision",actor="HUMAN",worker_generation=rrow["generation"])
        run_dir=_run_dir_for(service,run_id)
        res=store.commit_external_task_result(
            run_id,task_id,receipt,source="human_decision",
            verify_artifact=lambda r: verify_dag_task_receipt(run_dir,run_id,rrow["plan_id"],task_id,r),
            run_dir=run_dir,actor="HUMAN")
        if background and res["run_state"]=="QUEUED":
            service.start_run_supervisor()
        out=_project_run_view(service,run_id)
        out["action_result"]=res
        out["replayed"]=bool(res["duplicate"])
        return out
    raise ValueError("unsupported run action: "+str(action))


def up_valid(by_id,deps):
    return [{"receipt_digest":by_id[p]["receipt_digest"]} for p in deps
            if p in by_id and by_id[p].get("receipt_digest")]


def _cancel_dag_07b_jobs(service,run_id):
    lm=service.store.leases
    with service.store._db() as db:
        rows=db.execute("SELECT job_id,state FROM job_queue WHERE run_id=? AND state IN "
                        "('QUEUED','RUNNING','PAUSED','INTERRUPTED')",(run_id,)).fetchall()
    for r in rows:
        try:
            lm.request_cancel(r["job_id"])
        except Exception:
            pass


def _06a_get_task_handoff(service,project_id,run_id,task_id):
    service.store.project(project_id)
    _project_run_row(service,project_id,run_id)
    if service.store.dag_run(run_id,required=False) is None:
        raise KeyError("not a durable DAG run")
    t=next((x for x in service.store.dag_tasks(run_id) if x["task_id"]==task_id),None)
    if t is None:
        raise KeyError("task not found in run")
    if not t.get("handoff_id"):
        raise PlanCompilerGateError(404,"该任务没有外部交接 handoff",["HANDOFF_NOT_FOUND"])
    h=service.store.dag_handoff(t["handoff_id"])
    if h is None or h["project_id"]!=project_id:
        raise KeyError("handoff not found")
    return t,h


def _06a_check_handoff_payload(payload):
    if payload is None: return {}
    if not isinstance(payload,dict):
        raise ValueError("handoff payload must be a JSON object")
    _dag_canonical(payload)
    raw=_dag_canonical(payload)
    if len(raw)>1024*1024:
        raise ValueError("handoff payload too large")
    for bad in ("training_authorized","autostart","runnable"):
        if payload.get(bad) is True:
            raise ValueError("handoff payload cannot assert authority flag: "+bad)
    return payload


def _handoff_preview_digest(handoff_id,manifest_digest,mapping_revision,payload_digest):
    return _dag_digest({"scope":"r6-06a-handoff-preview","handoff_id":handoff_id,
                        "manifest_digest":manifest_digest,"mapping_revision":mapping_revision,
                        "payload_digest":payload_digest})


def _06a_handoff_preview(service,project_id,run_id,task_id,*,manifest_digest,mapping_revision=None,
                         payload=None):
    from ..contracts.identity import sha256 as _sha
    t,h=_06a_get_task_handoff(service,project_id,run_id,task_id)
    if not isinstance(manifest_digest,str):
        raise PlanCompilerGateError(400,"manifest_digest 必须为 64 位十六进制",["INVALID_MANIFEST_DIGEST"])
    try:
        _sha(manifest_digest)
    except Exception:
        raise PlanCompilerGateError(400,"manifest_digest 必须为 64 位十六进制",["INVALID_MANIFEST_DIGEST"])
    if mapping_revision is not None and not isinstance(mapping_revision,(str,int)):
        raise ValueError("mapping_revision must be string or int")
    payload_clean=_06a_check_handoff_payload(payload)
    mr=None if mapping_revision is None else str(mapping_revision)
    pd=_dag_digest(payload_clean)
    prev_id=_handoff_preview_digest(h["handoff_id"],manifest_digest,mr,pd)
    preview_body={"handoff_id":h["handoff_id"],"run_id":run_id,"task_id":task_id,
                  "manifest_digest":manifest_digest,"mapping_revision":mapping_revision,
                  "payload_digest":pd,"payload":payload_clean}
    replayed=False
    if h["state"]=="ACCEPTED":
        if h["preview_digest"]!=prev_id:
            raise PlanCompilerGateError(409,"handoff 已接收，异内容预览被拒绝（不同内容须显式修订/重试）",
                                        ["HANDOFF_ALREADY_ACCEPTED"])
        replayed=True
    elif h["state"]!="PENDING":
        raise PlanCompilerGateError(409,"handoff 当前不可预览（状态 "+h["state"]+"）",
                                    ["HANDOFF_STATE_CONFLICT"])
    else:
        if h["preview_digest"]==prev_id:
            replayed=True
        else:
            service.store.preview_dag_handoff(h["handoff_id"],manifest_digest=manifest_digest,
                mapping_revision=mapping_revision,preview_digest=prev_id,preview_payload=preview_body)
    cur=service.store.dag_handoff(h["handoff_id"])
    t2=next(x for x in service.store.dag_tasks(run_id) if x["task_id"]==task_id)
    return {"project_id":project_id,"run_id":run_id,"task_id":task_id,"handoff_id":h["handoff_id"],
            "state":cur["state"],"task_status":t2["status"],"manifest_digest":manifest_digest,
            "mapping_revision":mapping_revision,"mapping_revision_id":mr,"preview_digest":prev_id,
            "preview":cur["preview"] or preview_body,"replayed":replayed,
            "training_authorized":False,"autostart":False}


def _06a_handoff_accept(service,project_id,run_id,task_id,*,preview_digest=None,manifest_digest=None,
                        mapping_revision=None,payload=None,background=True):
    from .engine import build_external_task_receipt, verify_dag_task_receipt
    from .state import StateConflict
    t,h=_06a_get_task_handoff(service,project_id,run_id,task_id)
    pv=h.get("preview") if isinstance(h.get("preview"),dict) else None
    if h["preview_digest"] is None or pv is None or "payload" not in pv or \
            "payload_digest" not in pv or "manifest_digest" not in pv:
        raise PlanCompilerGateError(409,"必须先调用 handoff 预览再接收回传",["HANDOFF_PREVIEW_REQUIRED"])

    if h["state"]=="ACCEPTED":
        # Strict duplicate check: caller must present an explicit identity anchor
        # (preview_digest OR manifest_digest+payload), never a bare empty body/payload=None.
        # All provided fields (including mapping_revision and explicit empty payload={})
        # and the recomputed preview digest must match the stored preview.
        if preview_digest is None and (manifest_digest is None or payload is None):
            raise PlanCompilerGateError(409,
                "重复回传必须携带 preview_digest 或完整 manifest_digest+payload 以校验幂等身份",
                ["HANDOFF_RETURN_IDENTITY_REQUIRED","HANDOFF_RETURN_CONFLICT"])
        eff_manifest=manifest_digest if manifest_digest is not None else h["manifest_digest"]
        eff_mr=mapping_revision if mapping_revision is not None else pv["mapping_revision"]
        eff_payload=payload if payload is not None else pv["payload"]
        payload_clean=_06a_check_handoff_payload(eff_payload)
        mr_norm=None if eff_mr is None else str(eff_mr)
        computed_prev=_handoff_preview_digest(h["handoff_id"],eff_manifest,mr_norm,
                                              _dag_digest(payload_clean))
        mr_col_match=(h["mapping_revision"]==mr_norm)
        pv_field_match=(eff_manifest==h["manifest_digest"] and
                        _dag_digest(payload_clean)==pv["payload_digest"] and
                        _dag_digest(payload_clean)==h.get("return_digest"))
        if (computed_prev!=h["preview_digest"] or not mr_col_match or not pv_field_match or
                (preview_digest is not None and
                 (preview_digest!=computed_prev or preview_digest!=h["preview_digest"]))):
            raise PlanCompilerGateError(409,
                "重复回传与已接收预览的 payload/manifest/mapping_revision 不一致",
                ["HANDOFF_RETURN_CONFLICT","HANDOFF_PREVIEW_MISMATCH"])
        view=_dag_run_view(service,run_id)
        view["action_result"]={"committed":False,"duplicate":True,"run_state":view["state"]}
        view["handoff_id"]=h["handoff_id"]
        view["handoff_state"]="ACCEPTED"
        view["duplicate"]=True
        view["committed"]=False
        view["replayed"]=True
        return view

    if h["state"]!="PENDING":
        raise PlanCompilerGateError(409,"handoff 当前不可接收（状态 "+h["state"]+"）",
                                    ["HANDOFF_STATE_CONFLICT"])

    # First accept: mapping_revision and omitted fields are backfilled from the stored
    # preview (never dropped to None when preview_digest is supplied). The computed
    # preview digest from the effective accept inputs MUST equal BOTH the caller's
    # preview_digest (when given) AND the stored h["preview_digest"].
    eff_manifest=manifest_digest if manifest_digest is not None else pv["manifest_digest"]
    eff_mr=mapping_revision if mapping_revision is not None else pv["mapping_revision"]
    eff_payload=payload if payload is not None else pv["payload"]
    payload_clean=_06a_check_handoff_payload(eff_payload)
    mr_norm=None if eff_mr is None else str(eff_mr)
    payload_digest=_dag_digest(payload_clean)
    computed_prev=_handoff_preview_digest(h["handoff_id"],eff_manifest,mr_norm,payload_digest)
    resolved_preview=preview_digest if preview_digest is not None else computed_prev
    strict_ok=(computed_prev==h["preview_digest"] and
               resolved_preview==computed_prev and
               resolved_preview==h["preview_digest"] and
               eff_manifest==h["manifest_digest"]==pv["manifest_digest"] and
               mr_norm==h["mapping_revision"] and
               payload_digest==pv["payload_digest"])
    if not strict_ok:
        raise PlanCompilerGateError(409,
            "回传 payload/mapping_revision/manifest 与已预览摘要不一致（禁止携带旧 preview_digest 提交未预览内容）",
            ["HANDOFF_PREVIEW_MISMATCH","HANDOFF_RETURN_CONFLICT"])
    # Explicitly verify caller-supplied mapping_revision equals the preview column value
    # even when normalization produced a same string via a different raw type path.
    if mapping_revision is not None and mr_norm!=h["mapping_revision"]:
        raise PlanCompilerGateError(409,"mapping_revision 与预览不一致",["HANDOFF_PREVIEW_MISMATCH"])

    dr=service.store.dag_run(run_id)
    rrow=service.store.run(run_id)
    by_id={x["task_id"]:x for x in service.store.dag_tasks(run_id)}
    deps=(dr["graph"].get("dependencies") or {}).get(task_id,[])
    up=[{"parent":p,"receipt_digest":by_id[p]["receipt_digest"]} for p in deps
        if p in by_id and by_id[p].get("receipt_digest")]
    input_digest=_dag_digest({"graph_digest":dr["graph_digest"],"task_id":task_id,"upstream":up})
    receipt=build_external_task_receipt(
        run_id=run_id,plan_id=rrow["plan_id"],plan_digest=dr["plan_digest"],
        graph_digest=dr["graph_digest"],task_id=task_id,input_digest=input_digest,
        upstream_receipt_digests=[x["receipt_digest"] for x in up],outputs=payload_clean,
        source="external_return",handoff_id=h["handoff_id"],manifest_digest=h["manifest_digest"],
        actor="EXTERNAL",worker_generation=rrow["generation"])
    run_dir=_run_dir_for(service,run_id)
    try:
        res=service.store.commit_external_task_result(
            run_id,task_id,receipt,source="external_return",
            verify_artifact=lambda r: verify_dag_task_receipt(run_dir,run_id,rrow["plan_id"],task_id,r),
            handoff_id=h["handoff_id"],preview_digest=resolved_preview,
            manifest_digest=eff_manifest,mapping_revision=mr_norm,
            run_dir=run_dir,actor="EXTERNAL")
    except StateConflict as exc:
        raise PlanCompilerGateError(409,str(exc) or "handoff return conflict",
                                    ["HANDOFF_RETURN_CONFLICT","HANDOFF_PREVIEW_MISMATCH"]) from exc
    if background and res["run_state"]=="QUEUED":
        service.start_run_supervisor()
    view=_dag_run_view(service,run_id)
    view["action_result"]=res
    view["handoff_id"]=h["handoff_id"]
    view["handoff_state"]=service.store.dag_handoff(h["handoff_id"])["state"]
    view["duplicate"]=bool(res["duplicate"])
    view["committed"]=bool(res["committed"])
    view["replayed"]=bool(res["duplicate"])
    return view


PREFLIGHT_VERSION="r45-plan-preflight-v1"
PREFLIGHT_SCOPE="STUDIO_PLAN_PREFLIGHT"
PREFLIGHT_CPU_ROUTE="trl-peft-cpu-v1"
DTYPE_ALIASES={"fp32":"float32","float32":"float32","fp16":"float16","float16":"float16",
               "bf16":"bfloat16","bfloat16":"bfloat16"}
DTYPE_BYTES_MAP={"float32":4,"float16":2,"bfloat16":2}


def _jsonable(value):
    from dataclasses import is_dataclass,asdict
    from math import isfinite
    if is_dataclass(value) and not isinstance(value,type):
        return _jsonable(asdict(value))
    if isinstance(value,dict):
        return {str(k):_jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [_jsonable(v) for v in value]
    if value is None or isinstance(value,(str,int,bool)):
        return value
    if isinstance(value,float):
        return value if isfinite(value) else repr(value)
    return {"non_json_type":type(value).__name__}


def _dtype_norm(value):
    if value is None:return None
    if not isinstance(value,str):return value
    return DTYPE_ALIASES.get(value,value)


def _field(name,state,reasons=(),reason=None,correction=None,notes=(),blocking=True,**extra):
    reasons=list(dict.fromkeys(reasons))
    state="HOLD" if (state=="HOLD" or reasons) else state
    if state=="HOLD" and not reasons:
        reasons=["PREFLIGHT_CHECK_FAILED"]
    item={"field":name,"state":state,"ok":state!="HOLD",
          "reasons":reasons,"notes":list(dict.fromkeys(notes)),
          "reason":reason if reason else ("; ".join(reasons) if reasons else ""),
          "correction":correction,"suggestion":correction,
          "blocking":bool(blocking and state=="HOLD")}
    item.update({k:_jsonable(v) for k,v in extra.items()})
    return item


def _has_foreign_project(value,project_id,depth=0):
    if not project_id or value is None or depth>8:return False
    if isinstance(value,(list,tuple)):
        return any(_has_foreign_project(v,project_id,depth+1) for v in value)
    if isinstance(value,dict):
        for key in ("project","project_id"):
            if isinstance(value.get(key),str) and value[key]!=project_id:return True
        return any(_has_foreign_project(v,project_id,depth+1) for v in value.values())
    return False


def _collect_field_errors(fields,config_errors=()):
    out=[];seen=set()
    def add(field,code,reason,rng,allowed,corr):
        key=(str(field),str(code))
        if key in seen:return
        seen.add(key)
        out.append({"field":str(field),"code":code,"reason":reason or str(code),
                    "correction":corr,"suggestion":corr,"range":rng,"allowed":allowed})
    for err in config_errors:
        add(err.get("field") or "overrides",err.get("code") or "INVALID_PARAMETER",
            err.get("reason"),err.get("range"),err.get("allowed"),
            _correction_for_codes([err.get("code") or ""]))
    for k,f in fields.items():
        if f["state"]!="HOLD":continue
        fname=f.get("field") or k
        for code in f["reasons"]:
            add(fname,code,f["reason"],f.get("range"),f.get("allowed"),f["correction"])
    return out


def _correction_for_codes(codes,default=None):
    codes=set(codes)
    if "CUDA_UNAVAILABLE" in codes:
        return ("CUDA route requires an available CUDA device on the execution host; "
                "run on a V100 host or choose route='trl-peft-cpu-v1' with dtype='float32'")
    if "DTYPE_CAPABILITY_NOT_MET" in codes:
        return ("bfloat16 requires compute capability >= 8.0 (SM80+); on SM70 V100 use "
                "dtype='float16' or dtype='float32' (or select the matching CUDA route)")
    if "UNSUPPORTED_BACKEND_ROUTE" in codes or "RENDERER_UNSUPPORTED" in codes:
        return ("unknown/unwired route or renderer: plan stays editable, but execution is forbidden; "
                "choose a supported route (trl-peft-cuda-fp32/fp16/bf16-v1 or trl-peft-cpu-v1) "
                "and renderer (plain-supervision-v1 or chat-template)")
    if "LORA_TARGET_ZERO_MATCH" in codes or "LORA_PARTIAL_TARGET_ZERO_MATCH" in codes:
        return "select target_modules from the reported available linear module suffixes"
    if "VRAM_INSUFFICIENT" in codes:
        return "free VRAM on the target GPU (or wait for lease) or reduce max_length/rank/model size; no GPU was allocated"
    if "RAM_INSUFFICIENT" in codes:
        return "reduce model size/max_length or run on a host with more available RAM; plan remains editable"
    if "DISK_SPACE_INSUFFICIENT" in codes:
        return "free disk space or choose another local output filesystem before running"
    if codes & {"PROMPT_TOKEN_PREFIX_MISMATCH","LABEL_MASK_INVARIANT_FAILED","SEQUENCE_LENGTH_OR_COMPLETION_INVALID"}:
        return ("ensure prompt tokenizes as an exact prefix of prompt+completion+EOS, prompt/padding labels are -100, "
                "completion and final EOS are supervised, and max_length is sufficient")
    if codes & {"EOS_MISSING","EOS_BOUNDARY_INVALID","EMBEDDED_EOS"}:
        return "configure a single valid tokenizer eos_token/eos_token_id absent from prompt text and terminal at sequence end"
    if "CHAT_TEMPLATE_MISSING" in codes or "CHAT_TEMPLATE_RENDER_FAILED" in codes or "CHAT_TEMPLATE_LABEL_OR_EOS_INCOMPATIBLE" in codes:
        return "fix local tokenizer chat_template so rendered prompt/completion/EOS and label masks match, or switch renderer to plain-supervision-v1"
    if "UNSUPPORTED_DTYPE" in codes or "CPU_ROUTE_DTYPE_UNSUPPORTED" in codes:
        return "choose dtype among float32, float16, bfloat16 (CPU route trl-peft-cpu-v1 requires float32)"
    return default or "resolve the reported field issue and run plan_preflight again before requesting run confirmation"


def _normalize_plan_input(plan,*,project_id=None,model_path=None,template_id=None,overrides=None,
                          dtype=None,route=None,renderer=None,target_modules=None,max_length=None,
                          inputs=None,adapters=None,namespace=None,version=None,model_ref=None,
                          data_refs=None,snapshot=None):
    if plan is None and isinstance(snapshot,dict):
        plan=snapshot
    """Consume actual build_plan / RunSpec / ResolvedTemplate / mapping representations."""
    from ..contracts import canonical,digest,loads
    from ..contracts.identity import RunSpec
    from ..contracts.recipe import FieldError
    from ..adapters.training import TrainingSpec
    from .df13_arms import train_route,ROUTE_SUFFIX

    n={"kind":None,"plan_digest":None,"plan_digest_basis":None,"summary":None,
       "project":project_id,"plan_project":None,"student_dir":model_path,"namespace":namespace,
       "parameters":{},"rank":None,"learning_rate":None,"max_steps":None,"max_new_tokens":None,
       "max_length":max_length,"seed":None,"dtype":_dtype_norm(dtype),"dtype_source":"argument" if dtype is not None else None,
       "route":route,"route_from_plan":None,"renderer":renderer,"target_modules":target_modules,
       "default_targets":None,"default_target_source":None,"arm_rows":None,
       "planned_supervised_tokens":None,"expected_base_digest":None,
       "expected_tokenizer_digest":None,"expected_trainable_digest":None,
       "expected_trainable_count":None,"evaluation_protocol":None,"data_identity":None,
       "directions":None,"integrity_issues":[],"config_errors":[],"run_spec":None,
       "template_id":template_id,"template_version":None,"recipe_digest":None,
       "snapshot_digest":None,"model_ref":model_ref,"data_refs":data_refs,
       "cross_project":False,"inputs_digest":None,"adapters_digest":None}
    integrity=n["integrity_issues"]

    def fill_params(params):
        if not isinstance(params,dict):return
        n["parameters"]=dict(params)
        for key in ("rank","learning_rate","max_steps","max_new_tokens"):
            if params.get(key) is not None:n[key]=params.get(key)
        if n["seed"] is None and params.get("seed") is not None:n["seed"]=params.get("seed")

    resolved_obj=None
    if plan is None and (template_id is not None or overrides is not None):
        from ..contracts.studio import resolve_template
        n["kind"]="TEMPLATE_REQUEST"
        try:
            resolved_obj=resolve_template(template_id or "teacher-assisted-lora",overrides,
                version=version,model_ref=model_ref,data_refs=data_refs)
        except FieldError as exc:
            n["config_errors"]=exc.field_errors
        except Exception as exc:
            n["config_errors"]=[{"field":None,"reason":str(exc),"code":"TEMPLATE_RESOLVE_FAILED","range":None}]
    elif hasattr(plan,"recipe") and hasattr(plan,"parameters") and hasattr(plan,"snapshot"):
        resolved_obj=plan
        n["kind"]="RESOLVED_TEMPLATE"

    if resolved_obj is not None:
        n["kind"]="RESOLVED_TEMPLATE"
        n["recipe_digest"]=resolved_obj.recipe.identity
        n["template_id"]=resolved_obj.snapshot.get("template_id",n["template_id"])
        n["template_version"]=resolved_obj.snapshot.get("version")
        n["snapshot_digest"]=resolved_obj.snapshot.get("snapshot_digest")
        if n["student_dir"] is None and model_ref is not None:
            if isinstance(model_ref,str):n["student_dir"]=model_ref
            elif isinstance(model_ref,dict) and isinstance(model_ref.get("path"),str):
                n["student_dir"]=model_ref["path"]
        n["namespace"]=namespace
        fill_params(resolved_obj.parameters)
        snap=resolved_obj.snapshot
        body={k:v for k,v in snap.items() if k!="snapshot_digest"}
        if snap.get("snapshot_digest") and digest(body)!=snap.get("snapshot_digest"):
            integrity.append("SNAPSHOT_DIGEST_MISMATCH")
        unwired=snap.get("unwired_parameters") or {}
        if n["dtype"] is None:
            u_dtype=(unwired.get("dtype") or {}).get("value")
            if u_dtype is not None:
                n["dtype"]=_dtype_norm(u_dtype);n["dtype_source"]="unwired_parameters"
        if inputs is not None and adapters is not None:
            try:
                ns=n["namespace"] or next((getattr(v,"namespace") for v in inputs.values()
                                           if getattr(v,"namespace",None)),None) or "application"
                pid_for_plan=project_id or next((getattr(v,"project") for v in inputs.values()
                                                 if getattr(v,"project",None)),None) or "preflight"
                rs=resolved_obj.build_plan(pid_for_plan,ns,inputs,adapters)
                n["run_spec"]=rs
                n["plan_digest"]=rs.identity
                n["plan_digest_basis"]="RUN_SPEC_IDENTITY"
                n["plan_project"]=rs.project_id
                if project_id is not None and rs.project_id!=project_id:n["cross_project"]=True
            except Exception as exc:
                integrity.append("BUILD_PLAN_REJECTED")
                n["build_plan_error"]=type(exc).__name__+": "+str(exc)[:240]

    elif isinstance(plan,RunSpec):
        n["kind"]="RUN_SPEC";n["run_spec"]=plan
        n["plan_digest"]=plan.identity;n["plan_digest_basis"]="RUN_SPEC_IDENTITY"
        n["plan_project"]=plan.project_id;n["recipe_digest"]=plan.recipe_digest
        n["namespace"]=namespace or plan.namespace
        fill_params(loads(plan.parameters_json))
        n["input_identities"]=loads(plan.input_identities_json)
        n["adapter_versions"]=loads(plan.adapter_versions_json)
        if project_id is not None and plan.project_id!=project_id:n["cross_project"]=True

    elif isinstance(plan,dict) and (plan.get("scope")=="DF13_MATCHED_ARMS_PLAN" or
                                    (isinstance(plan.get("plan"),dict) and plan["plan"].get("scope")=="DF13_MATCHED_ARMS_PLAN")):
        built=plan if isinstance(plan.get("plan"),dict) else None
        pd=built["plan"] if built is not None else plan
        n["kind"]="DF13_BUILT" if built is not None else "DF13_PLAN"
        n["plan_digest"]=digest(pd);n["plan_digest_basis"]="DF13_BUILD_PLAN_DIGEST"
        n["plan_project"]=pd.get("project");n["project"]=project_id if project_id is not None else pd.get("project")
        n["namespace"]=namespace or pd.get("namespace")
        if built is not None and built.get("plan_id") is not None and built["plan_id"]!=n["plan_digest"]:
            integrity.append("PLAN_ID_DIGEST_MISMATCH")
        if model_path is None:
            n["student_dir"]=pd.get("student_dir")
        n["dtype_source"]="plan" if dtype is None and pd.get("dtype") is not None else n["dtype_source"]
        if n["dtype"] is None:n["dtype"]=_dtype_norm(pd.get("dtype"))
        n["route_from_plan"]=pd.get("route")
        if n["route"] is None:n["route"]=pd.get("route")
        if n["renderer"] is None:n["renderer"]=pd.get("renderer") or "plain-supervision-v1"
        fill_params(pd.get("controls") or {})
        if n["seed"] is None:n["seed"]=(pd.get("controls") or {}).get("seed")
        bf=pd.get("budget_fields") or {}
        n["expected_base_digest"]=bf.get("base_digest")
        n["expected_tokenizer_digest"]=bf.get("tokenizer_digest")
        n["expected_trainable_digest"]=(pd.get("controls") or {}).get("trainable_parameters_digest")
        n["expected_trainable_count"]=pd.get("trainable_parameters")
        n["planned_supervised_tokens"]={a:(pd.get("arms",{}).get(a) or {}).get("planned_supervised_tokens")
                                        for a in ("reference","teacher") if isinstance(pd.get("arms"),dict) and a in pd.get("arms",{})}
        n["data_identity"]={"role":"FIT","pilot_manifest_digests":(pd.get("pilot") or {}).get("manifest_digests"),
                            "arm_manifest_digests":{a:(v or {}).get("manifest_digest") for a,v in (pd.get("arms") or {}).items()},
                            "arm_views":{a:(v or {}).get("view") for a,v in (pd.get("arms") or {}).items()}}
        n["evaluation_protocol"]={"renderer":pd.get("renderer"),"decoding":"greedy","role":"DEV_SELECTION",
                                  "max_new_tokens":n["max_new_tokens"] if n["max_new_tokens"] is not None else 4}
        specs=built.get("specs") if built is not None and isinstance(built.get("specs"),dict) else None
        if specs:
            typed_specs=[s for s in specs.values() if isinstance(s,TrainingSpec)]
            for arm,s in specs.items():
                if isinstance(s,TrainingSpec) and isinstance(pd.get("specs"),dict) and pd["specs"].get(arm)!=s.identity:
                    integrity.append("SPEC_DIGEST_MISMATCH")
                if isinstance(s,TrainingSpec) and isinstance(pd.get("arms"),dict) and arm in pd["arms"]:
                    if s.data.manifest.manifest_digest!=pd["arms"][arm].get("manifest_digest"):
                        integrity.append("SPEC_MANIFEST_DIGEST_MISMATCH")
            if typed_specs:
                ref_spec=typed_specs[0]
                for s in typed_specs:
                    if s.route!=ref_spec.route or s.max_length!=ref_spec.max_length or s.target_modules!=ref_spec.target_modules:
                        integrity.append("ARM_SPEC_CONTROLS_MISMATCH")
                if n["max_length"] is None:n["max_length"]=ref_spec.max_length
                n["default_targets"]=list(ref_spec.target_modules)
                n["default_target_source"]="df13_spec.target_modules"
                n["arm_rows"]={arm:s.data.rows for arm,s in specs.items() if isinstance(s,TrainingSpec)}
        elif n["default_targets"] is None and n["target_modules"] is None:
            # Raw plan dict lacks TrainingSpec.target_modules; candidate default is LORA_SUFFIXES.
            n["default_target_source"]="default_suffix_intersection"
        rows_for_dirs=list((n["arm_rows"] or {}).values())
        dirs={r.get("direction") for rows in rows_for_dirs for r in rows if isinstance(r,dict) and r.get("direction")}
        n["directions"]=sorted(dirs) or None

    elif isinstance(plan,dict):
        n["kind"]="MAPPING"
        n["snapshot_digest"]=plan.get("snapshot_digest")
        n["template_id"]=plan.get("template_id",template_id)
        n["template_version"]=plan.get("version") or plan.get("template_version")
        n["recipe_digest"]=plan.get("recipe_digest")
        if plan.get("snapshot_digest"):
            body={k:v for k,v in plan.items() if k!="snapshot_digest"}
            if digest(body)!=plan["snapshot_digest"]:integrity.append("SNAPSHOT_DIGEST_MISMATCH")
        params=plan.get("parameters") or plan.get("resolved_parameters") or plan.get("controls") or {}
        fill_params(params)
        unwired=plan.get("unwired_parameters") or {}
        if n["dtype"] is None:
            cand=plan.get("dtype") or (unwired.get("dtype") or {}).get("value")
            if cand is not None:
                n["dtype"]=_dtype_norm(cand);n["dtype_source"]="plan"
        if n["route"] is None and plan.get("route"):n["route"]=plan.get("route")
        n["route_from_plan"]=plan.get("route")
        if n["renderer"] is None:n["renderer"]=plan.get("renderer") or "plain-supervision-v1"
        if n["target_modules"] is None and isinstance(plan.get("target_modules"),list):
            n["target_modules"]=plan.get("target_modules")
        if n["max_length"] is None:
            n["max_length"]=plan.get("max_length") or (unwired.get("max_length") or {}).get("value") or params.get("max_length")
        if n["seed"] is None:n["seed"]=plan.get("seed",params.get("seed"))
        n["expected_base_digest"]=plan.get("base_digest")
        n["expected_tokenizer_digest"]=plan.get("tokenizer_digest")
        n["student_dir"]=n["student_dir"] or plan.get("student_dir") or plan.get("model_path")
        rb=plan.get("resource_bindings") or {}
        n["data_identity"]=_jsonable(data_refs if data_refs is not None else
            (plan.get("data_refs") or rb.get("data_refs") or plan.get("data") or plan.get("manifest_digests")))
        if n["student_dir"] is None:
            mref=model_ref if model_ref is not None else rb.get("model_ref")
            if isinstance(mref,str):n["student_dir"]=mref
            elif isinstance(mref,dict) and isinstance(mref.get("path"),str):n["student_dir"]=mref["path"]
        n["evaluation_protocol"]=_jsonable(plan.get("evaluation_protocol") or plan.get("protocol"))
        n["directions"]=plan.get("directions")
    elif plan is not None and n["kind"] is None:
        n["kind"]="UNKNOWN_OBJECT"
        integrity.append("UNSUPPORTED_PLAN_REPRESENTATION")

    if resolved_obj is not None and n["plan_digest"] is None:
        binding=(resolved_obj.snapshot.get("resource_bindings") or {}).get("model_ref")
        if isinstance(binding,str):n["student_dir"]=n["student_dir"] or binding
        elif isinstance(binding,dict) and isinstance(binding.get("path"),str):
            n["student_dir"]=n["student_dir"] or binding["path"]
        n["data_identity"]=resolved_obj.snapshot.get("resource_bindings",{}).get("data_refs")

    if n["dtype"] is None and n["route"]:
        for d,r in ROUTE_SUFFIX.items():
            if n["route"]=="trl-peft-cuda-"+r+"-v1":
                n["dtype"]=d;n["dtype_source"]="route"
    if n["dtype"] is None:
        n["dtype"]="float32";n["dtype_source"]="default_float32"
    if n["route"] is None:
        if n["dtype"] in ROUTE_SUFFIX:
            n["route"]=train_route(n["dtype"])
        else:
            n["route"]=None
    if n["renderer"] is None:n["renderer"]="plain-supervision-v1"
    if n["max_length"] is None:n["max_length"]=128
    if n["seed"] is None:n["seed"]=42

    summary={
        "kind":n["kind"],"project":n["plan_project"] if n["plan_project"] is not None else n["project"],
        "service_project_id":project_id,"namespace":n["namespace"],
        "template_id":n["template_id"],"template_version":n["template_version"],
        "recipe_digest":n["recipe_digest"],"parameters":_jsonable(n["parameters"]),
        "rank":n["rank"],"learning_rate":n["learning_rate"],"max_steps":n["max_steps"],
        "max_new_tokens":n["max_new_tokens"],"max_length":n["max_length"],"seed":n["seed"],
        "dtype":n["dtype"],"route":n["route"],"renderer":n["renderer"],
        "target_modules":_jsonable(n["target_modules"] if n["target_modules"] is not None else n["default_targets"]),
        "model_ref":_jsonable(n["student_dir"]),"data":_jsonable(data_refs if data_refs is not None else n["data_identity"]),
        "directions":_jsonable(n["directions"]),"evaluation_protocol":_jsonable(n["evaluation_protocol"]),
        "base_digest":n["expected_base_digest"],"tokenizer_digest":n["expected_tokenizer_digest"],
    }
    if "input_identities" in n:summary["input_identities"]=n["input_identities"]
    if "adapter_versions" in n:summary["adapter_versions"]=n["adapter_versions"]
    n["summary"]=summary
    if n["plan_digest"] is None:
        basis={"INVALID_TEMPLATE_REQUEST":True} if n["config_errors"] else None
        if basis:
            payload={"template_id":n["template_id"],"template_version":n["template_version"],
                     "overrides":_jsonable(overrides or {}),"model_ref":_jsonable(n["student_dir"])}
            n["plan_digest"]=digest(payload);n["plan_digest_basis"]="INVALID_REQUEST_DIGEST"
        else:
            n["plan_digest"]=digest(_jsonable(summary));n["plan_digest_basis"]="CANONICAL_PLAN_SUMMARY"
    return n


def _existing_disk_path(path):
    p=Path(path).expanduser()
    try:
        p=p.resolve()
    except OSError:
        pass
    while not p.exists() and p.parent!=p:
        p=p.parent
    return str(p)


def _estimate_resources(n,lora,snapshot,tok_result,dtype,route,model_path):
    rank=n["rank"];max_length=n["max_length"]
    base_params=lora.get("base_parameters")
    if base_params is None:base_params=snapshot.get("header_stored_elements")
    trainable=lora.get("trainable_parameters")
    dtype_bytes=DTYPE_BYTES_MAP.get(dtype,4)
    hidden=lora.get("hidden_size") or (snapshot.get("config",{}) or {}).get("hidden_size")
    layers=lora.get("num_hidden_layers") or (snapshot.get("config",{}) or {}).get("num_hidden_layers")
    arms_count=len(n["arm_rows"]) if n["arm_rows"] else (2 if n["kind"] in ("DF13_BUILT","DF13_PLAN") else 1)

    weight_bytes=base_params*dtype_bytes if base_params is not None else None
    adapter_bytes=trainable*dtype_bytes if trainable is not None else None
    grad_bytes=trainable*4 if trainable is not None else None
    optim_bytes=trainable*8 if trainable is not None else None
    if isinstance(hidden,int) and isinstance(layers,int) and isinstance(max_length,int) and max_length>0:
        act_bytes=int(layers*max_length*hidden*dtype_bytes*12)
    else:
        act_bytes=None
    cuda_context_bytes=512*1024**2
    is_cuda=bool(route and route.startswith("trl-peft-cuda-"))
    if is_cuda and None not in (weight_bytes,adapter_bytes,grad_bytes,optim_bytes,act_bytes):
        peak_vram=weight_bytes+adapter_bytes+grad_bytes+optim_bytes+act_bytes+cuda_context_bytes
    else:
        peak_vram=0 if not is_cuda else None
    base_fp32_bytes=base_params*4 if base_params is not None else None
    if base_fp32_bytes is not None and trainable is not None:
        if is_cuda:
            host_ram=base_fp32_bytes+512*1024**2
        else:
            host_ram=2*base_fp32_bytes+10*trainable+512*1024**2
    else:
        host_ram=None

    # Native train_cuda checkpoint holds adapter + optimizer.pt + scheduler/rng state;
    # export holds adapter weights plus tokenizer/config files.
    if trainable is not None:
        ckpt_per_arm=trainable*dtype_bytes+8*trainable+16*1024**2
        export_per_arm=trainable*dtype_bytes+16*1024**2
        storage_bytes=arms_count*(ckpt_per_arm+export_per_arm)+16*1024**2
    else:
        ckpt_per_arm=export_per_arm=None
        storage_bytes=None
    estimated={"kind":"ESTIMATE","method":"ANALYTIC_STATIC_MODEL_HEURISTIC","measured":False,
               "base_parameters":base_params,"trainable_parameters":trainable,"dtype":dtype,
               "dtype_bytes":dtype_bytes,"base_weight_bytes":weight_bytes,
               "adapter_weight_bytes":adapter_bytes,"gradient_bytes":grad_bytes,
               "optimizer_state_bytes":optim_bytes,"activation_estimate_bytes":act_bytes,
               "cuda_context_overhead_bytes":cuda_context_bytes if is_cuda else 0,
               "peak_vram_bytes":peak_vram,"host_ram_bytes":host_ram,
               "storage_bytes":storage_bytes,
               "estimated_vram_bytes":peak_vram,"estimated_ram_bytes":host_ram,
               "estimated_disk_bytes":storage_bytes,
               "storage_breakdown":{"arms_count":arms_count,"checkpoint_bytes_per_arm":ckpt_per_arm,
                                    "export_bytes_per_arm":export_per_arm,
                                    "ledger_and_receipt_allowance_bytes":16*1024**2},
               "assumptions":["base weights in route dtype (unquantized)",
                              "adamw_torch: 2 fp32 moment buffers (8 bytes) and fp32 gradients (4 bytes) per trainable parameter",
                              "activation bytes are an unmeasured analytic heuristic (12 x layers x max_length x hidden x dtype_bytes), not a measured peak",
                              "no CUDA graph or multi-arm overlap assumed; peak_vram is single-arm peak",
                              "storage includes per-arm adapter checkpoint + optimizer.pt + export adapter plus fixed metadata allowance"]}
    return estimated


def evaluate_plan_preflight(plan=None,*,project_id=None,model_path=None,template_id=None,overrides=None,
                            dtype=None,route=None,renderer=None,target_modules=None,max_length=None,
                            tokenizer=None,sample_rows=None,output_dir=None,environment=None,
                            expected_plan_digest=None,expected_preflight_digest=None,inputs=None,
                            adapters=None,namespace=None,path_guard=None,version=None,model_ref=None,
                            data_refs=None,expected_snapshot_digest=None,snapshot=None):
    """Unified service-level preflight; observation never authorizes a run."""
    from ..contracts import digest
    from ..models.inspector import model_file_snapshot,inspect_lora_layout,inspect_tokenizer_contract
    from . import df13_cuda
    from .df13_arms import train_route,ROUTE_SUFFIX,planned_supervised_tokens

    n=_normalize_plan_input(plan,project_id=project_id,model_path=model_path,template_id=template_id,
        overrides=overrides,dtype=dtype,route=route,renderer=renderer,target_modules=target_modules,
        max_length=max_length,inputs=inputs,adapters=adapters,namespace=namespace,version=version,
        model_ref=model_ref,data_refs=data_refs,snapshot=snapshot)
    fields={}
    notes=[]

    # 1. Plan integrity, project binding, parameter resolution errors and expected digest.
    plan_reasons=list(n["integrity_issues"])
    plan_details={}
    if n["cross_project"]:
        plan_reasons.append("CROSS_PROJECT_PLAN")
        plan_details["plan_project_id"]=n.get("plan_project")
    if expected_plan_digest is not None and expected_plan_digest!=n["plan_digest"]:
        plan_reasons.append("PLAN_DIGEST_MISMATCH")
        plan_details["expected_plan_digest"]=expected_plan_digest
        plan_details["observed_plan_digest"]=n["plan_digest"]
    if expected_snapshot_digest is not None and n["snapshot_digest"]!=expected_snapshot_digest:
        plan_reasons.append("EXPECTED_SNAPSHOT_DIGEST_MISMATCH")
        plan_details["expected_snapshot_digest"]=expected_snapshot_digest
        plan_details["observed_snapshot_digest"]=n["snapshot_digest"]
    if _has_foreign_project(model_ref,project_id) or _has_foreign_project(data_refs,project_id):
        if "CROSS_PROJECT_PLAN" not in plan_reasons:plan_reasons.append("CROSS_PROJECT_PLAN")
    if n.get("build_plan_error"):
        plan_details["build_plan_error"]=n["build_plan_error"]
    fields["plan"]=_field("plan","PASS",plan_reasons,
        reason=("plan digest/integrity mismatch" if plan_reasons else ""),
        correction=("re-resolve and rebuild the plan, then run a fresh preflight; plan changes require re-confirmation"
                    if plan_reasons else None),plan_digest=n["plan_digest"],plan_digest_basis=n["plan_digest_basis"],**plan_details)

    # Parameter-level fields (both native ranges and T01 FieldError details).
    param_ranges={
        "rank":{"type":"integer","minimum":1,"maximum":64},
        "learning_rate":{"type":"number","exclusiveMinimum":0,"maximum":1.0},
        "max_steps":{"type":"integer","minimum":1,"maximum":1000000},
        "max_length":{"type":"integer","minimum":8,"maximum":4096},
    }
    values={"rank":n["rank"],"learning_rate":n["learning_rate"],"max_steps":n["max_steps"],"max_length":n["max_length"]}
    cfg_by_field={}
    for err in n["config_errors"]:
        cfg_by_field.setdefault(err.get("field") or "overrides",[]).append(err)
    agg_param_reasons=[]
    for pname,rng in param_ranges.items():
        v=values[pname];codes=[];reason_txt=None
        if pname in cfg_by_field:
            for err in cfg_by_field[pname]:codes.append(err.get("code") or "INVALID_PARAMETER")
        if pname=="rank" and (type(v) is not int or isinstance(v,bool) or not 1<=v<=64):codes.append("RANK_OUT_OF_RANGE")
        if pname=="learning_rate" and (not isinstance(v,(int,float)) or isinstance(v,bool) or not (0<v<=1.0)):codes.append("LEARNING_RATE_OUT_OF_RANGE")
        if pname=="max_steps" and (type(v) is not int or isinstance(v,bool) or not 1<=v<=1000000):codes.append("MAX_STEPS_OUT_OF_RANGE")
        if pname=="max_length" and (type(v) is not int or isinstance(v,bool) or not 8<=v<=4096):codes.append("MAX_LENGTH_OUT_OF_RANGE")
        if codes:
            reason_txt=f"{pname}={v!r} violates native training range {rng}"
        agg_param_reasons.extend(codes)
        fields["parameters."+pname]=_field(pname,"PASS",codes,reason=reason_txt,
            correction=f"choose {pname} within {rng}" if codes else None,
            value=v,range=rng)
    if n["config_errors"]:
        for err in n["config_errors"]:
            ename=str(err.get("field") or "overrides")
            key="parameters."+ename
            code=err.get("code") or "INVALID_PARAMETER"
            agg_param_reasons.append(code)
            corr=None
            if err.get("allowed"):
                corr="choose an editable field: "+", ".join(map(str,err["allowed"]))
            elif code=="READ_ONLY_PARAMETER":
                corr="parameter is read-only for template overrides"
            existing=fields.get(key)
            if existing is not None:
                if code not in existing["reasons"]:
                    existing["reasons"].append(code)
                    existing["state"]="HOLD";existing["ok"]=False;existing["blocking"]=True
                existing["reason"]=err.get("reason") or existing["reason"]
                existing["range"]=err.get("range") or existing.get("range")
                if err.get("allowed") is not None:existing["allowed"]=err["allowed"]
                existing["correction"]=corr or existing.get("correction")
                existing["suggestion"]=existing["correction"]
            else:
                fields[key]=_field(ename,"HOLD",[code],reason=err.get("reason") or code,
                    correction=corr or _correction_for_codes([code]),range=err.get("range"),
                    allowed=err.get("allowed"),
                    value=overrides.get(ename) if isinstance(overrides,dict) else None)
    fields["parameters"]=_field("parameters","PASS",list(dict.fromkeys(agg_param_reasons)),
        reason="; ".join(agg_param_reasons) if agg_param_reasons else "",
        correction="correct the flagged parameter values within their native ranges" if agg_param_reasons else None,
        resolved_parameters=_jsonable(n["parameters"]))

    # Route & renderer & dtype consistency.
    supported_routes=[train_route(d) for d in ("float32","float16","bfloat16")]+[PREFLIGHT_CPU_ROUTE]
    route_reasons=[];route_notes=[]
    is_cuda_route=False;is_cpu_route=False
    rt=n["route"]
    if rt in (train_route(d) for d in ("float32","float16","bfloat16")):
        expected_rt=train_route(n["dtype"]) if n["dtype"] in ROUTE_SUFFIX else None
        if expected_rt is None:
            route_reasons.append("UNSUPPORTED_DTYPE")
        elif rt!=expected_rt:
            route_reasons.append("ROUTE_DTYPE_MISMATCH")
            route_notes.append(f"route={rt} implies {rt.split('-')[-2]} but dtype={n['dtype']}")
        else:
            is_cuda_route=True
    elif rt==PREFLIGHT_CPU_ROUTE:
        is_cpu_route=True
    else:
        route_reasons.append("UNSUPPORTED_BACKEND_ROUTE")
    renderer_ok=n["renderer"] in ("plain-supervision-v1","plain","chat-template","chat_template","chat")
    if not renderer_ok:
        route_reasons.append("RENDERER_UNSUPPORTED")
    fields["route"]=_field("route","PASS",route_reasons,
        correction=_correction_for_codes(route_reasons) if route_reasons else None,
        route=rt,supported_routes=supported_routes,renderer=n["renderer"],renderer_supported=renderer_ok,
        dtype=n["dtype"],route_source="explicit" if route else "derived_or_plan",
        plan_preserved=True,editable=True,notes=route_notes)

    # Environment: native dependency/version matrix + measured readings.
    disk_probe_path=_existing_disk_path(output_dir or n["student_dir"] or ".")
    env_block,measured=df13_cuda.observe_preflight_environment(environment=environment,
        route=n["route"],dtype=n["dtype"],renderer=n["renderer"],disk_path=disk_probe_path)
    matrix=env_block["dependency_matrix"]
    dep_reasons=[];dep_detail=""
    if matrix["required_missing"]:
        dep_reasons.append("NATIVE_DEPENDENCY_MISSING")
        dep_detail="missing native packages: "+", ".join(matrix["required_missing"])
    if matrix["version_mismatches"]:
        dep_reasons.append("NATIVE_DEPENDENCY_VERSION_TOO_OLD")
        dep_detail=(dep_detail+"; " if dep_detail else "")+"version below minimum: "+", ".join(matrix["version_mismatches"])
    other_bad=[name for name,e in matrix["packages"].items() if e["required"] and not e["ok"]
               and name not in matrix["required_missing"] and name not in matrix["version_mismatches"]]
    if other_bad:
        dep_reasons.append("NATIVE_DEPENDENCY_INCOMPATIBLE")
        dep_detail=(dep_detail+"; " if dep_detail else "")+"unusable native packages: "+", ".join(other_bad)
    fields["dependencies"]=_field("dependencies","PASS",dep_reasons,reason=dep_detail,
        correction=("install the required native training packages into the runtime environment; "
                    "preflight never auto-installs or downloads packages") if dep_reasons else None,
        required_missing=matrix["required_missing"],version_mismatches=matrix["version_mismatches"],
        packages=matrix["packages"],environment_source=env_block["source"])

    # Model files & exact content/tokenizer digest checks (after path approval guard).
    student_dir=n["student_dir"]
    approved_path=None;path_error=None
    if student_dir is not None:
        try:
            approved_path=path_guard(student_dir) if path_guard is not None else str(Path(student_dir).expanduser().resolve())
        except Exception as exc:
            path_error=type(exc).__name__+": "+str(exc)[:160]
    snapshot=model_file_snapshot(approved_path) if approved_path is not None and path_error is None else {
        "ok":False,"path":student_dir,"exists":False,"content_digest":None,"tokenizer_digest":None,
        "layout_digest":None,"files":[],"file_count":0,"weight_files":[],"config":{},
        "header_stored_elements":None,"has_config":False,"has_tokenizer_json":False,
        "has_tokenizer_config":False,"has_safetensors":False,"unsafe_files":[],"issues":[]}
    mf_reasons=[]
    if student_dir is None or path_error is not None:
        mf_reasons.append("MODEL_PATH_NOT_APPROVED" if path_error is not None else "MODEL_PATH_REQUIRED")
    elif not snapshot.get("exists") or not snapshot.get("files"):
        mf_reasons.append("MODEL_FILES_UNREADABLE")
    else:
        issue_map={"CONFIG_MISSING":"CONFIG_MISSING","CONFIG_INVALID_JSON":"CONFIG_INVALID_JSON",
                   "SAFETENSORS_WEIGHTS_MISSING":"MODEL_WEIGHTS_MISSING",
                   "UNSUPPORTED_MODEL_FILES":"UNSUPPORTED_MODEL_FILES",
                   "REMOTE_CODE_DECLARED":"REMOTE_CODE_DECLARED",
                   "QUANTIZED_CONFIG_DECLARED":"QUANTIZED_MODEL_UNSUPPORTED_BY_ROUTE"}
        for issue in snapshot.get("issues",[]):
            code=issue_map.get(issue)
            if code and code not in mf_reasons:mf_reasons.append(code)
        if snapshot.get("content_digest") and n["expected_base_digest"] and snapshot["content_digest"]!=n["expected_base_digest"]:
            mf_reasons.append("MODEL_FILES_CHANGED")
    fields["model.files"]=_field("model.files","PASS",mf_reasons,
        reason=(path_error or ("model file/content digest mismatch" if mf_reasons else "")),
        correction=("select a local unquantized safetensors student directory inside approved roots; "
                    "if files changed after build_plan, rebuild plan and preflight again") if mf_reasons else None,
        path=snapshot.get("path"),content_digest=snapshot.get("content_digest"),
        expected_base_digest=n["expected_base_digest"],layout_digest=snapshot.get("layout_digest"),
        file_count=snapshot.get("file_count"),weight_files=snapshot.get("weight_files"),
        issues=snapshot.get("issues",[]))

    # LoRA layout and module matching.
    lora_rank=n["rank"] if type(n["rank"]) is int and not isinstance(n["rank"],bool) and 1<=n["rank"]<=64 else 1
    lora=inspect_lora_layout(approved_path or ".",rank=lora_rank,target_modules=n["target_modules"],
        default_targets=n["default_targets"],default_target_source=n["default_target_source"],snapshot=snapshot) \
        if (approved_path is not None and path_error is None and snapshot.get("exists")) else {
            "ok":False,"error":"model directory unavailable","matched_modules":[],"matched_module_count":0,
            "matched_by_target":{},"unmatched_targets":[],"target_modules":[],"target_modules_explicit":False,
            "available_linear_suffixes":[],"trainable_parameters":None,"trainable_parameter_names":[],
            "trainable_parameters_digest":None,"layout_basis":None,"is_encoder_decoder":None,
            "base_parameters":None,"hidden_size":None,"num_hidden_layers":None,"missing_in_checkpoint":None}
    lora["effective_rank_checked"]=n["rank"]

    ml_reasons=[]
    cfg=snapshot.get("config") or {}
    if lora.get("is_encoder_decoder") or cfg.get("is_encoder_decoder"):ml_reasons.append("CAUSAL_LM_REQUIRED")
    if snapshot.get("header_error") and snapshot.get("has_safetensors"):
        ml_reasons.append("SAFETENSORS_HEADER_INVALID")
    if approved_path is not None and snapshot.get("exists") and not lora.get("ok") and not mf_reasons:
        ml_reasons.append("MODEL_LAYOUT_UNVERIFIABLE")
    if lora.get("missing_in_checkpoint"):
        ml_reasons.append("CHECKPOINT_MODULE_LAYOUT_MISMATCH")
    fields["model.layout"]=_field("model.layout","PASS",ml_reasons,
        correction="provide a causal-LM config with valid safetensors headers matching the model architecture" if ml_reasons else None,
        model_type=lora.get("model_type") or cfg.get("model_type"),is_encoder_decoder=lora.get("is_encoder_decoder"),
        hidden_size=lora.get("hidden_size"),num_hidden_layers=lora.get("num_hidden_layers"),
        base_parameters=lora.get("base_parameters"),header_error=snapshot.get("header_error"),
        missing_in_checkpoint=(lora.get("missing_in_checkpoint") or [])[:16],
        meta_layout_error=lora.get("meta_error"))

    # Tokenizer load + EOS + chat template/renderer + label masks.
    sample_rows_used=sample_rows
    if sample_rows_used is None and n["arm_rows"]:
        # Real planned training rows from the actual TrainingSpec views (reference arm primary, all arms checked below).
        sample_rows_used=[]
        for arm in sorted(n["arm_rows"]):
            for r in n["arm_rows"][arm]:
                rr=dict(r)
                rr["_arm"]=arm
                sample_rows_used.append(rr)
    max_len_for_tok=n["max_length"] if type(n["max_length"]) is int and not isinstance(n["max_length"],bool) and 8<=n["max_length"]<=4096 else 128
    tok_result=inspect_tokenizer_contract(approved_path or ".",max_length=max_len_for_tok,
        renderer=n["renderer"] or "plain-supervision-v1",sample_rows=sample_rows_used,tokenizer=tokenizer)
    tok_obj=tok_result.pop("tokenizer_object",None)

    tok_file_reasons=[]
    if path_error is None and approved_path is not None and snapshot.get("exists"):
        if tokenizer is None and (not snapshot.get("has_tokenizer_json") or not snapshot.get("has_tokenizer_config")):
            tok_file_reasons.append("TOKENIZER_FILES_MISSING")
        if n["expected_tokenizer_digest"] and snapshot.get("tokenizer_digest")!=n["expected_tokenizer_digest"]:
            tok_file_reasons.append("TOKENIZER_FILES_CHANGED")
    tok_load_reasons=[]
    if not tok_result.get("loaded"):
        tok_load_reasons.append("TOKENIZER_LOAD_FAILED")
        if not matrix["all_required_ok"]:tok_load_reasons.append("NATIVE_DEPENDENCY_MISSING")
    fields["tokenizer"]=_field("tokenizer","PASS",list(dict.fromkeys(tok_file_reasons+tok_load_reasons)),
        reason=tok_result.get("load_error") or ("; ".join(tok_file_reasons+tok_load_reasons)),
        correction="provide local tokenizer.json and tokenizer_config.json (and set tokenizer path inside approved model root)" if (tok_file_reasons or tok_load_reasons) else None,
        loaded=tok_result["loaded"],load_error=tok_result.get("load_error"),
        tokenizer_digest=snapshot.get("tokenizer_digest"),expected_tokenizer_digest=n["expected_tokenizer_digest"],
        has_tokenizer_json=snapshot.get("has_tokenizer_json"),has_tokenizer_config=snapshot.get("has_tokenizer_config"))

    eos_reasons=list(tok_result["eos_reasons"])
    fields["tokenizer.eos"]=_field("tokenizer.eos","PASS" if not eos_reasons else "HOLD",eos_reasons,
        correction=_correction_for_codes(eos_reasons) if eos_reasons else None,
        eos_token=tok_result["eos_token"],eos_token_id=tok_result["eos_token_id"],eos_valid=tok_result["eos_valid"])

    ct_reasons=list(tok_result["chat_template_reasons"])
    if not renderer_ok and "RENDERER_UNSUPPORTED" not in ct_reasons:ct_reasons.append("RENDERER_UNSUPPORTED")
    if tok_result["canonical_renderer"]=="chat-template" and not tok_result["label_mask_valid"]:
        if "CHAT_TEMPLATE_LABEL_OR_EOS_INCOMPATIBLE" not in ct_reasons:
            ct_reasons.append("CHAT_TEMPLATE_LABEL_OR_EOS_INCOMPATIBLE")
    fields["tokenizer.chat_template"]=_field("tokenizer.chat_template","PASS" if not ct_reasons else "HOLD",ct_reasons,
        correction=_correction_for_codes(ct_reasons) if ct_reasons else None,
        renderer=n["renderer"],canonical_renderer=tok_result["canonical_renderer"],
        chat_template_present=tok_result["chat_template_present"],
        chat_template_render_ok=tok_result["chat_template_render_ok"],
        chat_template_error=tok_result["chat_template_error"],
        chat_template_used_by_renderer=tok_result["chat_template_used_by_renderer"])

    lm_reasons=list(tok_result["label_mask_reasons"])
    token_budget_checks={}
    if tok_result.get("loaded") and n["planned_supervised_tokens"] and n["arm_rows"] and n["seed"] is not None:
        max_steps_ok=type(n["max_steps"]) is int and not isinstance(n["max_steps"],bool) and n["max_steps"]>0
        if max_steps_ok and tok_obj is not None:
            try:
                for arm,declared in n["planned_supervised_tokens"].items():
                    rows=n["arm_rows"].get(arm) or []
                    actual,_=planned_supervised_tokens(rows,tok_obj,max_length=max_len_for_tok,max_steps=n["max_steps"])
                    token_budget_checks[arm]={"declared":declared,"computed":actual,"match":actual==declared}
                    if actual!=declared:lm_reasons.append("PLANNED_TOKEN_BUDGET_MISMATCH")
            except Exception:
                lm_reasons.append("PLANNED_TOKEN_BUDGET_MISMATCH")
    lm_reasons=list(dict.fromkeys(lm_reasons))
    fields["tokenizer.label_mask"]=_field("tokenizer.label_mask","PASS" if not lm_reasons else "HOLD",lm_reasons,
        correction=_correction_for_codes(lm_reasons) if lm_reasons else None,
        label_mask_valid=not lm_reasons,rows_total=tok_result["rows_total"],
        rows_checked=tok_result["rows_checked"],rows_passed=tok_result["rows_passed"],
        sample_source=tok_result["sample_source"],supervised_tokens_total=tok_result["supervised_tokens_total"],
        min_sequence_length=tok_result["min_sequence_length"],max_sequence_length=tok_result["max_sequence_length"],
        row_errors=tok_result["row_errors"][:16],token_budget_crosscheck=token_budget_checks)

    # LoRA modules and trainable scale.
    lmod_reasons=[];lmod_notes=[]
    if lora.get("target_error"):lmod_reasons.append("INVALID_TARGET_MODULES")
    if lora.get("matched_module_count")==0 and not lora.get("target_error"):
        lmod_reasons.append("LORA_TARGET_ZERO_MATCH")
    elif lora.get("unmatched_targets") and lora.get("target_modules_source") in ("explicit","df13_spec.target_modules"):
        if lora.get("target_modules_source")=="explicit":
            lmod_reasons.append("LORA_PARTIAL_TARGET_ZERO_MATCH")
        else:
            lmod_reasons.append("LORA_PLAN_TARGET_MISSING")
    fields["lora.modules"]=_field("lora.modules","PASS" if not lmod_reasons else "HOLD",lmod_reasons,
        correction=("select target_modules from available linear suffixes: "+
                    ", ".join(lora.get("available_linear_suffixes") or [])[:200]) if lmod_reasons else None,
        target_modules=lora.get("target_modules"),target_modules_source=lora.get("target_modules_source"),
        target_modules_explicit=lora.get("target_modules_explicit"),
        matched_modules=lora.get("matched_modules"),matched_module_count=lora.get("matched_module_count"),
        target_match_counts={t:len(v) for t,v in (lora.get("matched_by_target") or {}).items()},
        unmatched_targets=lora.get("unmatched_targets"),
        available_linear_suffixes=lora.get("available_linear_suffixes"),
        module_source=lora.get("module_source"),layout_basis=lora.get("layout_basis"))

    tp_reasons=[];tp=lora.get("trainable_parameters")
    if tp is None or tp<=0:tp_reasons.append("NO_TRAINABLE_PARAMETERS")
    computed_layout_digest=lora.get("trainable_parameters_digest")
    if (lora.get("layout_basis")=="PEFT_META_LAYOUT" and computed_layout_digest and
            n["expected_trainable_digest"] and computed_layout_digest!=n["expected_trainable_digest"]):
        tp_reasons.append("TRAINABLE_LAYOUT_DIGEST_MISMATCH")
    if (type(tp) is int and type(n["expected_trainable_count"]) is int and
            tp!=n["expected_trainable_count"]):
        tp_reasons.append("TRAINABLE_PARAMETER_COUNT_MISMATCH")
    base_p=lora.get("base_parameters")
    fields["lora.trainable_parameters"]=_field("lora.trainable_parameters","PASS" if not tp_reasons else "HOLD",tp_reasons,
        correction="rebuild plan via build_plan for the current student/rank/target_modules and run fresh preflight" if tp_reasons else None,
        trainable_parameters=tp,expected_trainable_parameters=n["expected_trainable_count"],
        total_parameters=base_p,trainable_fraction=(tp/base_p if isinstance(tp,int) and isinstance(base_p,int) and base_p else None),
        trainable_parameters_digest=computed_layout_digest,
        expected_trainable_parameters_digest=n["expected_trainable_digest"],
        trainable_parameter_names=lora.get("trainable_parameter_names"),layout_basis=lora.get("layout_basis"))

    # Device & precision: reuse existing cuda_preflight verbatim for CUDA routes.
    cuda_check=None
    dev_reasons=[];prec_reasons=[]
    if is_cuda_route:
        peek=env_block["device"]
        dtype_for_cuda=n["dtype"]
        if dtype_for_cuda in ("float32","float16","bfloat16"):
            try:
                cuda_check=df13_cuda.cuda_preflight(peek,dtype=dtype_for_cuda)
            except Exception as exc:
                cuda_check={"state":"HOLD","reasons":["CUDA_PREFLIGHT_ERROR"],"runnable":False,
                            "training_authorized":False,"error":str(exc)[:160]}
        else:
            cuda_check={"scope":"DF13_CUDA_PREFLIGHT","dtype":dtype_for_cuda,"state":"HOLD",
                        "reasons":["UNSUPPORTED_DTYPE"],"device":peek,"runnable":False,"training_authorized":False}
        if peek is None:
            dev_reasons.append("CUDA_UNAVAILABLE")
        else:
            cap=peek.get("capability")
            if not (isinstance(cap,(list,tuple)) and len(cap)==2):
                dev_reasons.append("CUDA_DEVICE_CAPABILITY_UNKNOWN")
        prec_reasons=[r for r in cuda_check["reasons"] if r not in ("CUDA_UNAVAILABLE","CUDA_DEVICE_CAPABILITY_UNKNOWN")]
    elif is_cpu_route:
        if n["dtype"]!="float32":
            prec_reasons.append("CPU_ROUTE_DTYPE_UNSUPPORTED")
    else:
        # Unknown route: keep device/precision explicitly on HOLD rather than executing anything.
        dev_reasons.append("ROUTE_DEVICE_UNVERIFIED")
        prec_reasons.append("ROUTE_PRECISION_UNVERIFIED")

    precision_unknown=(is_cuda_route and env_block["device"] is None and not prec_reasons)

    fields["device"]=_field("device","PASS" if not dev_reasons else "HOLD",dev_reasons,
        correction=_correction_for_codes(dev_reasons) if dev_reasons else None,
        device=env_block["device"] if is_cuda_route else ({"type":"cpu"} if is_cpu_route else None),
        gpu_live_observed=env_block["gpu_live_observed"],
        cuda_live_peek_verified=bool(is_cuda_route and env_block["gpu_live_observed"] and env_block["device"] is not None),
        gpu_allocated=False)
    fields["precision"]=_field("precision","UNKNOWN" if precision_unknown else ("PASS" if not prec_reasons else "HOLD"),prec_reasons,
        notes=["CUDA_UNAVAILABLE_PRECISION_NOT_OBSERVED"] if precision_unknown else [],
        reason=("; ".join(prec_reasons)),correction=_correction_for_codes(prec_reasons) if prec_reasons else None,
        dtype=n["dtype"],route=n["route"],required_capability=(cuda_check or {}).get("required_capability"),
        observed_capability=(env_block["device"] or {}).get("capability") if isinstance(env_block.get("device"),dict) else None,
        cuda_preflight_state=(cuda_check or {}).get("state"))

    # Estimated vs measured resource checks (VRAM, host RAM, disk).
    estimated=_estimate_resources(n,lora,snapshot,tok_result,n["dtype"],n["route"],approved_path)
    if is_cuda_route:
        avail_vram=measured.get("free_vram_bytes")
        peak_vram=estimated["peak_vram_bytes"]
        if avail_vram is not None and peak_vram is not None:
            short=max(0,peak_vram-int(avail_vram))
            fields["memory.vram"]=_field("memory.vram","PASS" if short==0 else "HOLD",
                ["VRAM_INSUFFICIENT"] if short else [],
                correction=_correction_for_codes(["VRAM_INSUFFICIENT"]) if short else None,
                estimated_vram_bytes=peak_vram,available_vram_bytes=avail_vram,shortfall_bytes=short,
                comparison_basis="free_vram_observation")
        else:
            fields["memory.vram"]=_field("memory.vram","UNKNOWN",blocking=False,
                notes=["VRAM_FREE_OR_ESTIMATE_UNKNOWN"],estimated_vram_bytes=peak_vram,available_vram_bytes=avail_vram)
    else:
        fields["memory.vram"]=_field("memory.vram","PASS",not_applicable=not is_cuda_route,
            notes=["CPU_ROUTE_NO_VRAM_BUDGET"],estimated_vram_bytes=0 if is_cpu_route else None,available_vram_bytes=measured.get("free_vram_bytes"))

    avail_ram=measured.get("available_ram_bytes");need_ram=estimated["host_ram_bytes"]
    if avail_ram is not None and need_ram is not None:
        short_ram=max(0,need_ram-int(avail_ram))
        fields["memory.ram"]=_field("memory.ram","PASS" if short_ram==0 else "HOLD",
            ["RAM_INSUFFICIENT"] if short_ram else [],
            correction=_correction_for_codes(["RAM_INSUFFICIENT"]) if short_ram else None,
            estimated_ram_bytes=need_ram,available_ram_bytes=avail_ram,shortfall_bytes=short_ram)
    else:
        fields["memory.ram"]=_field("memory.ram","UNKNOWN",blocking=False,
            notes=["RAM_READING_OR_ESTIMATE_UNKNOWN"],estimated_ram_bytes=need_ram,available_ram_bytes=avail_ram)

    free_disk=measured.get("free_disk_bytes");need_disk=estimated["storage_bytes"]
    if free_disk is not None and need_disk is not None:
        short_disk=max(0,need_disk-int(free_disk))
        fields["storage.disk"]=_field("storage.disk","PASS" if short_disk==0 else "HOLD",
            ["DISK_SPACE_INSUFFICIENT"] if short_disk else [],
            correction=_correction_for_codes(["DISK_SPACE_INSUFFICIENT"]) if short_disk else None,
            estimated_storage_bytes=need_disk,available_disk_bytes=free_disk,shortfall_bytes=short_disk)
    else:
        fields["storage.disk"]=_field("storage.disk","UNKNOWN",blocking=False,
            notes=["DISK_READING_OR_ESTIMATE_UNKNOWN"],estimated_storage_bytes=need_disk,available_disk_bytes=free_disk)

    measured["model_disk_bytes"]=snapshot.get("total_bytes") if snapshot.get("files") else None
    blocking_fields=sorted(k for k,f in fields.items() if f["state"]=="HOLD")
    state="HOLD" if blocking_fields else "PLANNABLE"
    all_reasons=list(dict.fromkeys(code for k in blocking_fields for code in fields[k]["reasons"]))

    dtype_for_env=n["dtype"] if n["dtype"] in DTYPE_BYTES_MAP else n["dtype"]
    bindings={"plan_digest":n["plan_digest"],"route":n["route"],"dtype":dtype_for_env,"renderer":n["renderer"],
              "model_ref":_jsonable(model_ref) if model_ref is not None else (snapshot.get("path") if approved_path is not None and path_error is None else None),
              "data_refs":_jsonable(data_refs) if data_refs is not None else None,
              "model_path":snapshot.get("path") if approved_path is not None and path_error is None else None,
              "model_content_digest":snapshot.get("content_digest"),
              "model_layout_digest":snapshot.get("layout_digest"),
              "tokenizer_files_digest":snapshot.get("tokenizer_digest"),
              "environment_digest":env_block["environment_digest"]}
    receipt={
        "scope":PREFLIGHT_SCOPE,"preflight_version":PREFLIGHT_VERSION,"state":state,"plannable":state=="PLANNABLE",
        "plan_digest":n["plan_digest"],"plan_digest_basis":n["plan_digest_basis"],"plan_summary":n["summary"],
        "project_id":project_id,"plan_project":n["plan_project"],
        "template_id":n["template_id"],"version":n["template_version"],"template_version":n["template_version"],
        "snapshot_digest":n["snapshot_digest"],
        "fields":fields,"blocking_fields":blocking_fields,"reasons":all_reasons,
        "field_errors":_collect_field_errors(fields,n["config_errors"]),
        "editable":True,"plan_preserved":True,
        "dependency_matrix":matrix,
        "cuda_preflight":cuda_check,
        "model":{"path":bindings["model_path"],"content_digest":snapshot.get("content_digest"),
                 "layout_digest":snapshot.get("layout_digest"),"tokenizer_digest":snapshot.get("tokenizer_digest"),
                 "files":snapshot.get("files",[]),"file_count":snapshot.get("file_count")},
        "resources":{"estimated":estimated,"measured":measured,
                     "separation":"ESTIMATED_ANALYTIC_AND_MEASURED_OBSERVATIONS_ARE_SEPARATE"},
        "environment":env_block,
        "environment_digest":env_block["environment_digest"],
        "bindings":bindings,
        # Observation never grants runnability or execution authority.
        "runnability_status":"UNVERIFIED_OBSERVATION_ONLY",
        "verified_runnable":False,"runnable":False,"training_authorized":False,"run_authorized":False,
        "execution_authorized":False,"confirmation_required":True,
        "fresh_preflight_required":state!="PLANNABLE",
        "native_training":"NOT_RUN","gpu_allocated":False,"gpu_validated":False,
        "acquisition_policy":"NEVER","auto_download":False,"auto_install":False,
        "paid_calls":"NONE","arbitrary_backend_execution":False,
    }
    # Sanitize non-finite floats (e.g. NaN overrides) in place before hashing so an
    # invalid numeric input yields a structured HOLD receipt, never a JSON ValueError.
    cleaned=_jsonable(receipt)
    receipt.clear()
    receipt.update(cleaned)
    fields=receipt["fields"]
    candidate_digest=digest(receipt)
    if expected_preflight_digest is not None and expected_preflight_digest!=candidate_digest:
        fields["preflight"]=_field("preflight","HOLD",["PREFLIGHT_DIGEST_MISMATCH"],
            reason="receipt does not match expected_preflight_digest",
            correction="use the exact current preflight receipt for explicit confirmation; run a fresh preflight",
            expected_preflight_digest=expected_preflight_digest,observed_preflight_digest=candidate_digest)
        receipt["fields"]=fields
        receipt["blocking_fields"]=sorted(k for k,f in fields.items() if f["state"]=="HOLD")
        receipt["state"]="HOLD";receipt["plannable"]=False
        receipt["reasons"]=list(dict.fromkeys(code for k in receipt["blocking_fields"] for code in fields[k]["reasons"]))
        receipt["field_errors"]=_jsonable(_collect_field_errors(fields,n["config_errors"]))
        receipt["fresh_preflight_required"]=True
    receipt["preflight_digest"]=digest(_jsonable(receipt))
    return receipt


def evaluate_preflight_freshness(receipt,*,plan=None,project_id=None,model_path=None,template_id=None,
                                 overrides=None,dtype=None,route=None,renderer=None,target_modules=None,
                                 max_length=None,environment=None,expected_plan_digest=None,inputs=None,
                                 adapters=None,namespace=None,path_guard=None):
    """Stateless freshness/drift check for a previously returned preflight receipt.

    Detects model file/layout/tokenizer byte changes, plan digest changes,
    environment/dtype/route changes and new resource pressure. Freshness never
    grants run authority (runnable/training_authorized always remain False).
    """
    from ..contracts import digest
    from ..models.inspector import model_file_snapshot
    from . import df13_cuda

    reasons=[];changed_fields=[]
    if not isinstance(receipt,dict) or receipt.get("scope")!=PREFLIGHT_SCOPE:
        return {"valid":False,"state":"INVALID_RECEIPT","fresh_preflight_required":True,
                "requires_reconfirmation":True,"reasons":["INVALID_PREFLIGHT_RECEIPT"],
                "receipt_digest_valid":False,"runnable":False,"verified_runnable":False,"training_authorized":False}
    recomputed=digest(_jsonable({k:v for k,v in receipt.items() if k!="preflight_digest"}))
    digest_ok=recomputed==receipt.get("preflight_digest")
    if not digest_ok:
        reasons.append("PREFLIGHT_RECEIPT_TAMPERED");changed_fields.append("receipt")
    if receipt.get("preflight_version")!=PREFLIGHT_VERSION:
        reasons.append("PREFLIGHT_VERSION_MISMATCH")
        if "preflight_version" not in changed_fields:changed_fields.append("preflight_version")
    if project_id is not None and receipt.get("project_id")!=project_id:
        reasons.append("PROJECT_ID_MISMATCH")
        if "project_id" not in changed_fields:changed_fields.append("project_id")
    if receipt.get("state")!="PLANNABLE" or receipt.get("plannable") is not True:
        reasons.append("PREFLIGHT_RECEIPT_NOT_PLANNABLE");changed_fields.append("state")

    prev_plan_digest=receipt.get("plan_digest")
    current_plan_digest=prev_plan_digest
    plan_changed=False
    if plan is not None or template_id is not None or overrides is not None:
        n=_normalize_plan_input(plan,project_id=project_id,model_path=model_path,template_id=template_id,
            overrides=overrides,dtype=dtype,route=route,renderer=renderer,target_modules=target_modules,
            max_length=max_length,inputs=inputs,adapters=adapters,namespace=namespace)
        current_plan_digest=n["plan_digest"]
        if current_plan_digest!=prev_plan_digest:
            plan_changed=True;reasons.append("PLAN_DIGEST_CHANGED");changed_fields.append("plan")
    if expected_plan_digest is not None and expected_plan_digest!=receipt.get("plan_digest"):
        reasons.append("EXPECTED_PLAN_DIGEST_MISMATCH");changed_fields.append("plan")
        if plan is not None:plan_changed=True

    bindings=receipt.get("bindings") or {}
    dtype_changed=False
    current_dtype=bindings.get("dtype")
    if dtype is not None and _dtype_norm(dtype)!=current_dtype:
        dtype_changed=True;reasons.append("DTYPE_CHANGED");changed_fields.append("environment.dtype")
        current_dtype=_dtype_norm(dtype)
    if route is not None and route!=bindings.get("route"):
        reasons.append("ROUTE_CHANGED");changed_fields.append("environment.route")

    # Model file byte / layout / tokenizer changes.
    model_changed=False;model_layout_changed=False;tokenizer_changed=False;changed_files=None
    mpath=model_path or bindings.get("model_path") or (receipt.get("model") or {}).get("path")
    expected_content=bindings.get("model_content_digest")
    content_ok=isinstance(expected_content,str) and len(expected_content)==64 and all(c in "0123456789abcdef" for c in expected_content)
    path_ok=isinstance(mpath,str) and bool(mpath.strip())
    if not content_ok or not path_ok:
        # Never skip model recheck silently: missing expected digest or path fails closed.
        model_changed=True
        if "MODEL_CONTENT_DIGEST_MISSING" not in reasons:reasons.append("MODEL_CONTENT_DIGEST_MISSING")
        if "model.files" not in changed_fields:changed_fields.append("model.files")
    else:
        try:
            approved=str(path_guard(mpath)) if path_guard is not None else str(Path(mpath).expanduser().resolve())
            snap=model_file_snapshot(approved)
        except Exception:
            snap={"ok":False,"content_digest":None}
        cur_content=snap.get("content_digest")
        if cur_content!=bindings.get("model_content_digest"):
            model_changed=True
            if "MODEL_FILES_CHANGED" not in reasons:reasons.append("MODEL_FILES_CHANGED")
            if "model.files" not in changed_fields:changed_fields.append("model.files")
            prev_files={f["path"]:f for f in (receipt.get("model") or {}).get("files",[])}
            cur_files={f["path"]:f for f in snap.get("files",[])}
            if prev_files or cur_files:
                changed_files={"added":sorted(set(cur_files)-set(prev_files)),
                               "removed":sorted(set(prev_files)-set(cur_files)),
                               "modified":sorted(k for k in set(prev_files)&set(cur_files)
                                                 if prev_files[k]["sha256"]!=cur_files[k]["sha256"])}
            else:
                changed_files={"all":"unavailable_or_replaced"}
        cur_layout=snap.get("layout_digest")
        if cur_layout!=bindings.get("model_layout_digest"):
            model_layout_changed=True
            if "MODEL_LAYOUT_CHANGED" not in reasons:reasons.append("MODEL_LAYOUT_CHANGED")
            if "model.layout" not in changed_fields:changed_fields.append("model.layout")
        cur_tok=snap.get("tokenizer_digest")
        if cur_tok!=bindings.get("tokenizer_files_digest"):
            tokenizer_changed=True
            if "TOKENIZER_FILES_CHANGED" not in reasons:reasons.append("TOKENIZER_FILES_CHANGED")

    # Environment identity & dtype drift (stable identity, not free RAM fluctuation).
    env_now,measured_now=df13_cuda.observe_preflight_environment(environment=environment,
        route=route or bindings.get("route"),dtype=current_dtype,renderer=renderer or bindings.get("renderer"),
        disk_path=_existing_disk_path((receipt.get("model") or {}).get("path") or "."))
    env_changed=env_now["environment_digest"]!=bindings.get("environment_digest")
    env_keys=[]
    if env_changed:
        prev_id=((receipt.get("environment") or {}).get("identity")) or {}
        cur_id=env_now.get("identity") or {}
        env_keys=sorted(k for k in set(prev_id)|set(cur_id) if prev_id.get(k)!=cur_id.get(k))
        if "ENVIRONMENT_CHANGED" not in reasons:reasons.append("ENVIRONMENT_CHANGED")
        if "environment" not in changed_fields:changed_fields.append("environment")
        if "dtype" in env_keys and "DTYPE_CHANGED" not in reasons:
            dtype_changed=True;reasons.append("DTYPE_CHANGED")
    if dtype_changed:
        # Environment digest computed with mismatched dtype should not mask dtype-only detection above.
        pass

    # Re-check resource pressure against current instantaneous readings.
    est=(receipt.get("resources") or {}).get("estimated") or {}
    pressure={}
    need_ram=est.get("host_ram_bytes");avail_ram=measured_now.get("available_ram_bytes")
    if need_ram is not None and avail_ram is not None and need_ram>avail_ram:
        pressure["ram"]=True
        if "RAM_INSUFFICIENT" not in reasons:reasons.append("RAM_INSUFFICIENT")
    need_vram=est.get("peak_vram_bytes");avail_vram=measured_now.get("free_vram_bytes")
    if isinstance(need_vram,int) and need_vram>0 and avail_vram is not None and need_vram>avail_vram:
        pressure["vram"]=True
        if "VRAM_INSUFFICIENT" not in reasons:reasons.append("VRAM_INSUFFICIENT")
    need_disk=est.get("storage_bytes");avail_disk=measured_now.get("free_disk_bytes")
    if need_disk is not None and avail_disk is not None and need_disk>avail_disk:
        pressure["disk"]=True
        if "DISK_SPACE_INSUFFICIENT" not in reasons:reasons.append("DISK_SPACE_INSUFFICIENT")

    reasons=list(dict.fromkeys(reasons))
    valid=not reasons
    return {"valid":valid,"state":"FRESH" if valid else "STALE","fresh_preflight_required":not valid,
            "requires_reconfirmation":(not valid) or plan_changed,"confirmation_required":True,
            "reasons":reasons,"changed_fields":sorted(set(changed_fields)),
            "receipt_digest_valid":digest_ok,
            "previous_plan_digest":prev_plan_digest,"current_plan_digest":current_plan_digest,
            "plan_changed":plan_changed,"plan_drift":plan_changed,
            "model_changed":model_changed,"model_layout_changed":model_layout_changed,
            "tokenizer_changed":tokenizer_changed,"changed_files":changed_files,
            "environment_changed":env_changed,"changed_environment_keys":env_keys,
            "dtype_changed":dtype_changed,"resource_pressure":pressure,
            "runnability_status":"UNVERIFIED_OBSERVATION_ONLY",
            "runnable":False,"verified_runnable":False,"training_authorized":False}


_STUDIO_FORGED_TRUE_FLAGS=frozenset({
    "runnable","training_authorized","verified_runnable","run_authorized",
    "execution_authorized","application_runnable","supported","native_supported",
    "admitted","training_admitted","data_admitted","gpu_validated",
})
_STUDIO_CLAIM_KEYS=frozenset({
    "support","support_state","admission","training_admission","data_admission",
    "admission_state","authorization",
})
_STUDIO_FORGED_CLAIM_VALUES=frozenset({
    "SUPPORTED","APPROVED","ADMITTED","ALLOWED","AUTHORIZED","RUN_AUTHORIZED",
    "TRAINING_AUTHORIZED","READY_TO_RUN",
})


def _studio_binding_strings(value,out,depth=0):
    if depth>8 or value is None:return
    if isinstance(value,str):
        if 0<len(value)<=256:out.add(value)
        return
    if isinstance(value,(list,tuple)):
        for item in value:_studio_binding_strings(item,out,depth+1)
        return
    if isinstance(value,dict):
        for item in value.values():_studio_binding_strings(item,out,depth+1)


def _studio_check_binding_claims(value,label,depth=0):
    from ..contracts.recipe import FieldError
    if depth>8 or value is None:return
    if isinstance(value,(list,tuple)):
        for item in value:_studio_check_binding_claims(item,label,depth+1)
        return
    if not isinstance(value,dict):return
    for key,item in value.items():
        name=str(key)
        if name in _STUDIO_FORGED_TRUE_FLAGS and (item is True or (isinstance(item,str) and item not in ("","false","False"))):
            raise FieldError(label,f"client cannot declare {name} on a resource binding",None,
                             code="FORGED_RESOURCE_AUTHORITY")
        if name in _STUDIO_CLAIM_KEYS and isinstance(item,str) and item.upper() in _STUDIO_FORGED_CLAIM_VALUES:
            raise FieldError(label,f"client cannot declare {name}={item} on a resource binding",None,
                             code="FORGED_RESOURCE_AUTHORITY")
        _studio_check_binding_claims(item,label,depth+1)


def _studio_foreign_dataset_versions(db_path,project_id,candidates):
    import sqlite3
    db_path=Path(db_path)
    if not candidates or not db_path.is_file():return set()
    foreign=set()
    values=sorted(candidates)
    uri=db_path.resolve().as_uri()+"?mode=ro"
    db=sqlite3.connect(uri,uri=True,timeout=10)
    try:
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in ("versions","typed_versions"):
            if table not in tables:continue
            for start in range(0,len(values),200):
                chunk=values[start:start+200]
                marks=",".join("?" for _ in chunk)
                for row in db.execute(f"SELECT id,project FROM {table} WHERE id IN ({marks})",chunk):
                    if row[1]!=project_id:foreign.add(row[0])
    finally:
        db.close()
    return foreign


def _studio_foreign_artifact_ids(db_path,project_id,candidates):
    """ArtifactRegistry asset_id ownership check against artifacts(project,id,record)."""
    import sqlite3
    db_path=Path(db_path)
    if not candidates or not db_path.is_file():return set()
    foreign=set()
    values=sorted(candidates)
    uri=db_path.resolve().as_uri()+"?mode=ro"
    db=sqlite3.connect(uri,uri=True,timeout=10)
    try:
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "artifacts" not in tables:return foreign
        for start in range(0,len(values),200):
            chunk=values[start:start+200]
            marks=",".join("?" for _ in chunk)
            for row in db.execute(f"SELECT id,project FROM artifacts WHERE id IN ({marks})",chunk):
                if row[1]!=project_id:foreign.add(row[0])
    finally:
        db.close()
    return foreign


def _studio_validate_bindings(service,project_id,*,model_ref=None,data_refs=None):
    from ..contracts.recipe import FieldError
    if _has_foreign_project(model_ref,project_id):
        raise FieldError("model_ref","cross-project model binding rejected",None,
                         code="CROSS_PROJECT_RESOURCE",allowed=[project_id])
    if _has_foreign_project(data_refs,project_id):
        raise FieldError("data_refs","cross-project data binding rejected",None,
                         code="CROSS_PROJECT_RESOURCE",allowed=[project_id])
    _studio_check_binding_claims(model_ref,"model_ref")
    _studio_check_binding_claims(data_refs,"data_refs")
    model_strings=set()
    _studio_binding_strings(model_ref,model_strings)
    if _studio_foreign_artifact_ids(Path(service.root)/"artifact-index.sqlite3",project_id,model_strings):
        raise FieldError("model_ref","model asset belongs to another project",None,
                         code="CROSS_PROJECT_MODEL_REFERENCE",allowed=[project_id])
    strings=set()
    _studio_binding_strings(data_refs,strings)
    if _studio_foreign_dataset_versions(Path(service.root)/"dataset-registry.sqlite3",project_id,strings):
        raise FieldError("data_refs","dataset version belongs to another project",None,
                         code="CROSS_PROJECT_DATA_REFERENCE",allowed=[project_id])


# ======================================================================
# R4.5 T03A candidate run service, real Popen worker supervisor & recovery.
# Additive module-level implementation used by ApplicationService wrappers.
# Candidate-only: T05B reports workspace runs capability as CANDIDATE (never SUPPORTED or training authority).
# ======================================================================

import ctypes
import hashlib
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, fields as dc_fields, is_dataclass
from pathlib import Path, PurePosixPath

from ..contracts import (
    ModelRef, ModelArtifact, DatasetManifest, EvaluationProtocol, SelectionReceipt,
    TeacherQualificationReceipt, MatchedBudgetPlan, RunSpec, StageReceipt,
    EvaluationReport, GeneratedDataset, TrainingReceipt, ComparisonReport, ExportReceipt,
    RecipeDefinition, teacher_assisted_lora, canonical, digest, loads, require, record_identity,
)
from .engine import CompletedStage, StageResult, Value, run_graph
from .state import StateConflict, StateStore, load_checkpoint, save_checkpoint

RUN_SERVICE_VERSION = "r45-t03a-run-service-v1"
PREFLIGHT_ISSUANCE_DB = "run-preflights.sqlite3"
TEST_PREFLIGHT_SCOPE = "R45_CONTROLLED_TEST_PLAN_PREFLIGHT"
HTTP_RUN_KINDS = frozenset({"fixture", "df13"})
RUN_KINDS = frozenset({"fixture", "df13", "studio", "test_worker"})
_TERMINAL_PAYLOAD_KEYS = (
    "run_id", "plan_id", "generation", "status", "exit_code", "step",
    "supervised_tokens", "stages", "checkpoint", "checkpoint_digest",
)
_WORKER_SPEC_KEYS = {
    "version", "root", "approved_roots", "run_id", "plan_id", "project_id",
    "owner", "generation", "lease_ttl",
}
_TEST_FAULT_KEYS = frozenset({
    "block_stage", "kill_stage", "kill_step", "kill_after_step",
    "exit_zero_without_terminal", "half_write_on_stage",
})
_RECORD_TYPES = {c.__name__: c for c in (
    ModelRef, ModelArtifact, DatasetManifest, EvaluationProtocol, SelectionReceipt,
    TeacherQualificationReceipt, MatchedBudgetPlan, EvaluationReport, GeneratedDataset,
    TrainingReceipt, ComparisonReport, ExportReceipt,
)}
_FLAT_PAYLOAD_TYPES = {
    "ModelRef": ModelRef, "ModelArtifact": ModelArtifact, "DatasetManifest": DatasetManifest,
    "MatchedBudgetPlan": MatchedBudgetPlan, "TrainingReceipt": TrainingReceipt,
    "SelectionReceipt": SelectionReceipt, "EvaluationReport": EvaluationReport,
    "TeacherQualificationReceipt": TeacherQualificationReceipt, "ComparisonReport": ComparisonReport,
    "ExportReceipt": ExportReceipt, "GeneratedDataset": GeneratedDataset,
    "EvaluationProtocol": EvaluationProtocol,
}
_SUPERVISOR_INIT_LOCK = threading.Lock()


def _is_hex64(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _sha256_hex(raw):
    return hashlib.sha256(raw).hexdigest()


def _pid_alive(pid):
    """Cross-platform process liveness check (never signals a process to test it)."""
    if type(pid) is not int or pid <= 0:
        return False
    if os.name == "nt":
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        k.OpenProcess.restype = ctypes.c_void_p
        k.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        k.GetExitCodeProcess.restype = ctypes.c_int
        k.CloseHandle.argtypes = [ctypes.c_void_p]
        k.CloseHandle.restype = ctypes.c_int
        handle = k.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong(0)
            if not k.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259  # STILL_ACTIVE
        finally:
            k.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _crash_process(exit_code=137):
    """Abrupt worker self-termination for controlled fault tests (no atexit/finally cleanup)."""
    code = int(exit_code) & 0xFF
    if os.name == "nt":
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.ExitProcess.argtypes = [ctypes.c_uint32]
        k.ExitProcess(code)
    else:
        os.kill(os.getpid(), signal.SIGKILL)
        os._exit(128 + code)


class _WorkerCancelled(Exception):
    pass


class _WorkerTerminated(BaseException):
    pass


# ----- Windows-safe atomic file publication -----

def _atomic_write_bytes(path, data, *, exclusive=False):
    """Write+fsync a temp sibling then publish atomically (hard-link exclusive or os.replace)."""
    require(type(data) is bytes, "atomic write requires bytes")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-write-", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if exclusive:
            linked = False
            for attempt in range(15):
                try:
                    os.link(tmp, path)
                    linked = True
                    break
                except FileExistsError:
                    raise
                except PermissionError:
                    time.sleep(min(0.02 * (attempt + 1), 0.1))
                except OSError:
                    break
            if not linked and not path.exists():
                # Fallback for filesystems without hard-link support; exclusive 'xb' create.
                try:
                    with path.open("xb") as out:
                        out.write(data)
                        out.flush()
                        os.fsync(out.fileno())
                except FileExistsError:
                    raise
        else:
            for attempt in range(25):
                try:
                    os.replace(tmp, path)
                    break
                except PermissionError:
                    if attempt == 24:
                        raise
                    time.sleep(min(0.02 * (attempt + 1), 0.2))
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
    return path


def _atomic_write_json(path, obj, *, exclusive=False):
    clean = _jsonable(obj)
    raw = canonical(clean)
    _atomic_write_bytes(path, raw, exclusive=exclusive)
    return clean


def _read_canonical_json(path, *, max_bytes=8 * 1024 * 1024, inside=None):
    p = Path(path)
    require(p.is_file() and not p.is_symlink(), "JSON file missing or unsupported: " + p.name)
    if inside is not None:
        require(p.resolve().is_relative_to(Path(inside).resolve()), "JSON file escapes allowed root")
    size = p.stat().st_size
    require(0 < size <= max_bytes, "invalid JSON file size: " + p.name)
    raw = p.read_bytes()
    obj = loads(raw.decode("utf-8"))
    require(type(obj) is dict and canonical(obj) == raw, "non-canonical JSON file: " + p.name)
    return obj


# ----- Server-side preflight issuance store (SQLite; never trusts client bodies) -----

def _preflight_connect(service):
    db_path = Path(service.root) / PREFLIGHT_ISSUANCE_DB
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(db_path, timeout=10, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA busy_timeout=10000")
    db.execute("""CREATE TABLE IF NOT EXISTS preflight_issuances (
        preflight_digest TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        plan_digest TEXT NOT NULL,
        kind TEXT NOT NULL,
        receipt_json TEXT NOT NULL,
        binding_json TEXT NOT NULL,
        binding_digest TEXT NOT NULL,
        created_at REAL NOT NULL
    )""")
    return db


@contextmanager
def _preflight_tx(service):
    db = _preflight_connect(service)
    try:
        db.execute("BEGIN IMMEDIATE")
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
    finally:
        db.close()


def _persist_issued_preflight(service, project_id, receipt, binding):
    require(isinstance(receipt, dict) and _is_hex64(receipt.get("preflight_digest"))
            and _is_hex64(receipt.get("plan_digest")), "issued preflight receipt malformed")
    if receipt.get("project_id") is not None:
        require(receipt.get("project_id") == project_id, "issued preflight project mismatch")
    receipt_clean = _jsonable(receipt)
    binding_clean = _jsonable(binding)
    receipt_json = canonical(receipt_clean).decode("utf-8")
    binding_json = canonical(binding_clean).decode("utf-8")
    binding_digest = digest(binding_clean)
    kind = str(binding_clean.get("kind") or "studio")
    with _preflight_tx(service) as db:
        db.execute(
            "INSERT OR IGNORE INTO preflight_issuances"
            "(preflight_digest,project_id,plan_digest,kind,receipt_json,binding_json,binding_digest,created_at)"
            " VALUES(?,?,?,?,?,?,?,?)",
            (receipt_clean["preflight_digest"], project_id, receipt_clean["plan_digest"], kind,
             receipt_json, binding_json, binding_digest, time.time()))
        row = db.execute("SELECT * FROM preflight_issuances WHERE preflight_digest=?",
                         (receipt_clean["preflight_digest"],)).fetchone()
        require(row is not None and row["receipt_json"] == receipt_json
                and row["project_id"] == project_id and row["binding_json"] == binding_json
                and row["binding_digest"] == binding_digest,
                "preflight issuance collision or conflict")
    return receipt


def _load_issued_preflight(service, preflight_digest):
    if not _is_hex64(preflight_digest):
        raise ValueError("expected_preflight_digest must be a 64-hex digest")
    db = _preflight_connect(service)
    try:
        row = db.execute("SELECT * FROM preflight_issuances WHERE preflight_digest=?",
                         (preflight_digest,)).fetchone()
    finally:
        db.close()
    if row is None:
        raise StateConflict("preflight_digest was not issued by this server; run plan preflight first")
    row = dict(row)
    try:
        receipt = loads(row["receipt_json"])
        binding = loads(row["binding_json"])
    except Exception:
        raise StateConflict("server preflight issuance record corrupt") from None
    require(canonical(receipt).decode("utf-8") == row["receipt_json"], "stored preflight non-canonical")
    require(canonical(binding).decode("utf-8") == row["binding_json"], "stored binding non-canonical")
    self_digest = digest(_jsonable({k: v for k, v in receipt.items() if k != "preflight_digest"}))
    if not (receipt.get("preflight_digest") == preflight_digest and self_digest == preflight_digest
            and receipt.get("project_id") == row["project_id"]
            and receipt.get("plan_digest") == row["plan_digest"]
            and binding.get("plan_digest") == row["plan_digest"]
            and digest(binding) == row["binding_digest"]):
        raise StateConflict("server preflight issuance integrity check failed")
    return {"preflight_digest": preflight_digest, "project_id": row["project_id"],
            "plan_digest": row["plan_digest"], "kind": row["kind"],
            "receipt": receipt, "binding": binding, "created_at": row["created_at"]}


def _finalize_preflight_digest(receipt):
    body = _jsonable({k: v for k, v in receipt.items() if k != "preflight_digest"})
    body["preflight_digest"] = digest(body)
    return body


# ----- Payload codec (explicit allowlist types; never dynamic imports/pickle) -----

def _encode_payload(value):
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return _jsonable(value)
    if isinstance(value, (list, tuple)):
        return [_encode_payload(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _encode_payload(v) for k, v in value.items()}
    from ..data.inventory import DataView
    if isinstance(value, DataView):
        return {"__r45_t": "DataView", "manifest": asdict(value.manifest),
                "source_digest": value.source_digest,
                "records": [loads(r) for r in value.records_json]}
    from ..evaluation.directional import Scored
    if isinstance(value, Scored):
        return {"__r45_t": "Scored", "receipt": _encode_payload(value.receipt), "report": value.report}
    from ..adapters.training import TrainingSpec
    if isinstance(value, TrainingSpec):
        return {"__r45_t": "TrainingSpec", "fields": {
            "student": _encode_payload(value.student), "budget": _encode_payload(value.budget),
            "data": _encode_payload(value.data), "arm": value.arm, "controls_json": value.controls_json,
            "target_modules": list(value.target_modules), "max_length": value.max_length, "route": value.route}}
    if is_dataclass(value) and type(value).__name__ in _FLAT_PAYLOAD_TYPES and \
            type(value) is _FLAT_PAYLOAD_TYPES[type(value).__name__]:
        return {"__r45_t": type(value).__name__,
                "fields": {f.name: _encode_payload(getattr(value, f.name)) for f in dc_fields(value)}}
    raise ValueError("unsupported stage output payload type: " + type(value).__name__)


def _decode_payload(value):
    if isinstance(value, list):
        return [_decode_payload(v) for v in value]
    if isinstance(value, dict):
        tag = value.get("__r45_t")
        if tag is None:
            return {k: _decode_payload(v) for k, v in value.items()}
        if tag == "DataView":
            from ..data.inventory import DataView
            m = DatasetManifest(**value["manifest"])
            return DataView(m, value["source_digest"],
                            tuple(canonical(r).decode() for r in value["records"]))
        if tag == "Scored":
            from ..evaluation.directional import Scored
            rec = _decode_payload(value["receipt"])
            raw_report = canonical(value["report"]).decode("utf-8")
            return Scored(rec, raw_report)
        if tag == "TrainingSpec":
            from ..adapters.training import TrainingSpec
            f = value["fields"]
            return TrainingSpec(_decode_payload(f["student"]), _decode_payload(f["budget"]),
                                _decode_payload(f["data"]), f["arm"], f["controls_json"],
                                tuple(f["target_modules"]), f["max_length"], f["route"])
        cls = _FLAT_PAYLOAD_TYPES.get(tag)
        require(cls is not None, "unsupported payload type tag")
        return cls(**{k: _decode_payload(v) for k, v in value["fields"].items()})
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError("unsupported decoded payload value")


# ----- Stage artifact + receipt publication and verification -----

def _write_exclusive_bytes(path, data):
    _atomic_write_bytes(path, data, exclusive=True)


def _commit_stage(store, run_dir, plan, run_id, owner, generation, sid, input_digest,
                  version, upstream, identities, result):
    """Persist one immutable stage artifact then commit its SQLite stage receipt.

    Skipped stages never call this function; artifact path is attempt-scoped and
    exclusively created so uncommitted leftovers from a killed attempt never collide
    and a committed stage file is never rewritten.
    """
    run_dir = Path(run_dir)
    evidence = _jsonable(result.evidence)
    outputs = {k: asdict(v.record) for k, v in result.outputs.items()}
    payloads = {k: _encode_payload(v.payload) for k, v in result.outputs.items()}
    record_types = {k: type(v.record).__name__ for k, v in result.outputs.items()}
    body = {
        "format": "r45-stage-artifact-v1", "plan_id": plan.identity, "namespace": plan.namespace,
        "stage_id": sid, "input_digest": input_digest, "adapter_version": version,
        "upstream": list(upstream), "output_identities": dict(identities),
        "outputs": outputs, "record_types": record_types, "payloads": payloads, "evidence": evidence,
    }
    for k, v in result.outputs.items():
        require(record_identity(v.record) == identities[k], "persist identity mismatch")
    raw = canonical(body)
    path = run_dir / "stages" / ("attempt-%d" % generation) / (sid + ".json")
    _write_exclusive_bytes(path, raw)
    sha = _sha256_hex(raw)
    sr = StageReceipt(plan.identity, plan.namespace, sid, input_digest, version,
                      tuple(upstream), (sha,), "COMPLETE")
    step = evidence.get("step") if type(evidence.get("step")) is int else None
    tokens = evidence.get("supervised_tokens") if type(evidence.get("supervised_tokens")) is int else None
    stored = {
        "path": path.relative_to(run_dir).as_posix(), "sha256": sha, "bytes": len(raw),
        "input_digest": input_digest, "identities": body["output_identities"],
        "adapter_version": version, "upstream": list(upstream),
        "stage_receipt": asdict(sr), "receipt_digest": sr.identity,
        "evidence": evidence, "step": step, "supervised_tokens": tokens,
    }

    def verify(entry):
        return _verify_stage_entry(run_dir, plan.identity, sid, entry)

    store.stage(run_id, owner, generation, sid, stored, verify_artifact=verify,
                expected_plan_id=plan.identity)
    return sr.identity, stored, raw


def _verify_stage_entry(run_dir, plan_id, sid, entry):
    try:
        if type(entry) is not dict or type(entry.get("path")) is not str or type(entry.get("sha256")) is not str:
            return False
        if type(entry.get("bytes")) is not int or entry["bytes"] <= 0:
            return False
        pure = PurePosixPath(entry["path"])
        if pure.is_absolute() or ".." in pure.parts or "\\" in entry["path"] or str(pure) != entry["path"]:
            return False
        run_dir = Path(run_dir).resolve()
        p = (run_dir / PurePosixPath(entry["path"])).resolve()
        if not p.is_relative_to(run_dir) or not p.is_file() or p.is_symlink():
            return False
        raw = p.read_bytes()
        if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            return False
        body = loads(raw.decode("utf-8"))
        if canonical(body) != raw or type(body) is not dict:
            return False
        if body.get("format") != "r45-stage-artifact-v1" or body.get("plan_id") != plan_id:
            return False
        if body.get("stage_id") != sid or body.get("input_digest") != entry.get("input_digest"):
            return False
        if body.get("output_identities") != entry.get("identities"):
            return False
        if body.get("evidence") != entry.get("evidence") or body.get("adapter_version") != entry.get("adapter_version"):
            return False
        if list(body.get("upstream") or []) != list(entry.get("upstream") or []):
            return False
        sr = entry.get("stage_receipt")
        if type(sr) is not dict or sr.get("status") != "COMPLETE" or sr.get("run_digest") != plan_id:
            return False
        if sr.get("stage_id") != sid or sr.get("stage_input_digest") != entry["input_digest"]:
            return False
        if sr.get("adapter_version") != entry["adapter_version"] or sr.get("namespace") != body.get("namespace"):
            return False
        if tuple(sr.get("artifact_digests") or ()) != (entry["sha256"],):
            return False
        if list(sr.get("upstream_receipt_digests") or ()) != list(entry.get("upstream") or ()):
            return False
        typed_sr = StageReceipt(sr["run_digest"], sr["namespace"], sr["stage_id"], sr["stage_input_digest"],
                                sr["adapter_version"], tuple(sr["upstream_receipt_digests"]),
                                tuple(sr["artifact_digests"]), sr["status"])
        if typed_sr.identity != entry.get("receipt_digest"):
            return False
        if entry.get("step") != (body["evidence"].get("step")) or \
                entry.get("supervised_tokens") != body["evidence"].get("supervised_tokens"):
            return False
        return True
    except Exception:
        return False


def _construct_record(cls, data):
    from typing import get_type_hints
    require(type(data) is dict, "record fields must be dict")
    hints = get_type_hints(cls)
    kwargs = {}
    allowed_types = tuple(_RECORD_TYPES.values())
    for f in dc_fields(cls):
        val = data[f.name]
        ft = hints.get(f.name)
        if isinstance(ft, type) and ft in allowed_types and isinstance(val, dict):
            kwargs[f.name] = _construct_record(ft, val)
        else:
            kwargs[f.name] = val
    return cls(**kwargs)


def _restore_stage(run_dir, plan, sid, entry):
    p = Path(run_dir) / PurePosixPath(entry["path"])
    raw = p.read_bytes()
    body = loads(raw.decode("utf-8"))
    require(canonical(body) == raw and body["plan_id"] == plan.identity and body["stage_id"] == sid,
            "stage artifact changed before restore")
    outputs = {}
    for name, raw_rec in body["outputs"].items():
        cls = _RECORD_TYPES.get(body["record_types"].get(name))
        require(cls is not None, "unknown stage output record type")
        rec = _construct_record(cls, raw_rec)
        require(record_identity(rec) == entry["identities"][name], "restored output identity drift")
        outputs[name] = Value(rec, _decode_payload(body["payloads"][name]))
    return CompletedStage(entry["input_digest"], entry["receipt_digest"],
                          StageResult(outputs, entry["evidence"]))


def _stage_skip_callbacks(store, run_dir, plan):
    def verify_completed(sid, entry):
        return _verify_stage_entry(run_dir, plan.identity, sid, entry)

    def restore(sid, entry):
        return _restore_stage(run_dir, plan, sid, entry)

    return verify_completed, restore


# ----- Atomic run checkpoints and native checkpoint cross-verification -----

def _save_checkpoint_robust(directory, record, files):
    """Call state.save_checkpoint with bounded retry for transient Windows AV locks.

    Never overwrites an existing checkpoint directory; failed staging dirs created by
    our own attempt are removed before retrying.
    """
    directory = Path(directory)
    for attempt in range(30):
        before = set(directory.parent.glob(".staging-" + directory.name + "-*")) if directory.parent.exists() else set()
        try:
            return save_checkpoint(directory, record, files=files)
        except PermissionError:
            after = set(directory.parent.glob(".staging-" + directory.name + "-*"))
            for stale in after - before:
                shutil.rmtree(stale, ignore_errors=True)
            time.sleep(min(0.02 * (attempt + 1), 0.2))
    return save_checkpoint(directory, record, files=files)


def _checkpoint_components(*, step, base_digest, data_digest, adapter_version, device_label, role="FIT"):
    h = digest({"checkpoint_step": step, "base": base_digest, "data": data_digest})
    return {
        "model": {"base_digest": base_digest, "state_digest": h},
        "data": {"manifest_digest": data_digest, "role": role},
        "backend": {"version": adapter_version, "device": device_label},
        "optimizer": {"step": step, "state_digest": digest({"optim": step, "h": h})},
        "scheduler": {"last_epoch": step, "state_digest": digest({"sched": step, "h": h})},
        "rng": {"state_digest": digest({"rng": step, "h": h})},
        "sampler": {"consumed_samples": step, "cursor": step, "position_digest": h},
    }


def _publish_run_checkpoint(run_dir, plan, submission, *, scope, stage_id, step, supervised_tokens,
                            files=None, components=None, extra_components=None):
    """Atomically publish an immutable state.py checkpoint and update latest pointer."""
    run_dir = Path(run_dir)
    row = StateStore(run_dir.parent.parent / "workspace.sqlite3").run(submission["run_id"])
    committed_ids = [s["stage_id"] for s in row["stages"]]
    committed_digests = {s["stage_id"]: s["receipt"]["receipt_digest"] for s in row["stages"]}
    meta = {
        "run_id": submission["run_id"], "plan_id": plan.identity, "scope": scope,
        "stage_id": stage_id, "step": step, "supervised_tokens": supervised_tokens,
        "committed_stage_ids": committed_ids,
    }
    payload_files = {"checkpoint_meta.json": canonical(meta)}
    if files:
        for rel, data in files.items():
            payload_files[rel] = data
    if components is None:
        components = _checkpoint_components(
            step=step,
            base_digest=(extra_components or {}).get("base_digest") or ("0" * 64),
            data_digest=(extra_components or {}).get("data_digest") or ("0" * 64),
            adapter_version=(extra_components or {}).get("adapter_version") or RUN_SERVICE_VERSION,
            device_label=(extra_components or {}).get("device") or "cpu",
            role=(extra_components or {}).get("role") or "FIT")
    else:
        components = {k: dict(v) for k, v in components.items()}
    for k, v in (extra_components or {}).items():
        if k in components and isinstance(components[k], dict) and isinstance(v, dict):
            components[k].update(v)
    record = {"plan_id": plan.identity, "step": int(step), "supervised_tokens": int(supervised_tokens),
              "components": components}
    name = "ckpt-%s-%d-%s" % (scope.replace("_", "-"), int(step), uuid.uuid4().hex[:12])
    ckpt_dir = run_dir / "checkpoints" / name
    manifest = _save_checkpoint_robust(ckpt_dir, record, files=payload_files)
    rel = ckpt_dir.relative_to(run_dir).as_posix()
    pointer = {
        "directory": name, "relative_path": rel, "manifest_digest": digest(manifest),
        "scope": scope, "stage_id": stage_id, "step": int(step),
        "supervised_tokens": int(supervised_tokens),
        "committed_stage_ids": committed_ids, "committed_receipt_digests": committed_digests,
        "kind": submission["kind"],
    }
    _atomic_write_json(run_dir / "checkpoints" / "latest.json", pointer)
    if scope == "training_step" and stage_id is not None:
        _atomic_write_json(run_dir / "checkpoints" / ("stage-" + stage_id + ".json"), pointer)
    return rel, manifest


def _load_verified_pointer(run_dir, plan_id, pointer_name="latest.json", *, stage_id=None, scope=None):
    run_dir = Path(run_dir)
    ckpt_root = (run_dir / "checkpoints").resolve()
    pointer = _read_canonical_json(run_dir / "checkpoints" / pointer_name, max_bytes=65536, inside=ckpt_root)
    name = pointer.get("directory")
    require(isinstance(name, str) and name and "/" not in name and "\\" not in name and ".." not in name
            and not name.startswith(".staging-"), "invalid checkpoint directory name")
    require((ckpt_root / name).resolve().parent == ckpt_root, "checkpoint escapes checkpoints root")
    manifest = load_checkpoint(ckpt_root / name, expected_plan_id=plan_id)
    require(digest(manifest) == pointer.get("manifest_digest"), "checkpoint manifest digest mismatch")
    require(manifest["step"] == pointer.get("step") and
            manifest["supervised_tokens"] == pointer.get("supervised_tokens"),
            "checkpoint counters mismatch")
    if stage_id is not None:
        require(pointer.get("stage_id") == stage_id, "checkpoint stage mismatch")
    if scope is not None:
        require(pointer.get("scope") == scope, "checkpoint scope mismatch")
    return pointer, manifest, (ckpt_root / name)


def _native_checkpoint_verify(directory, *, expected_step, expected_tokens, expected_spec=None):
    """Verify a sealed native HF/train_cpu checkpoint directory and return marker."""
    from ..adapters.training import _files
    d = Path(directory)
    require(d.is_dir() and not d.is_symlink(), "native checkpoint directory required")
    marker_path = d / "xmodel-checkpoint.json"
    require(marker_path.is_file() and not marker_path.is_symlink(), "native checkpoint marker missing")
    raw = marker_path.read_bytes()
    marker = loads(raw.decode("utf-8"))
    canon = canonical(marker)
    require(raw in (canon, canon + b"\n", canon + b"\r\n"), "native checkpoint marker non-canonical")
    require(marker.get("step") == expected_step and type(expected_step) is int and
            marker.get("tokens") == expected_tokens and type(expected_tokens) is int,
            "native checkpoint counters mismatch")
    if expected_spec is not None:
        require(marker.get("spec") == expected_spec, "native checkpoint spec mismatch")
    require(marker.get("files") == _files(d, exclude=("xmodel-checkpoint.json",)),
            "native checkpoint payload digest mismatch")
    state = loads((d / "trainer_state.json").read_text(encoding="utf-8"))
    require(state.get("global_step") == expected_step, "native trainer_state step mismatch")
    return marker


def _make_run_checkpoint_verifier(service, plan_id, *, expected_plan_id=None):
    """Server-owned verify_checkpoint callback for StateStore.resume / StateStore.retry."""
    root = Path(service.root).resolve()
    effective_plan = expected_plan_id if expected_plan_id is not None else plan_id

    def verify(row):
        try:
            if type(row) is not dict or row.get("plan_id") != plan_id:
                return False
            if effective_plan != plan_id:
                return False
            run_dir = (root / "runs" / row["id"]).resolve()
            if run_dir.parent != (root / "runs").resolve() or not run_dir.is_dir():
                return False
            for s in row.get("stages", []):
                if not _verify_stage_entry(run_dir, plan_id, s["stage_id"], s["receipt"]):
                    return False
            pointer, manifest, ckpt_dir = _load_verified_pointer(run_dir, plan_id)
            committed_ids = pointer["committed_stage_ids"]
            if committed_ids != [s["stage_id"] for s in row["stages"][:len(committed_ids)]]:
                return False
            for sid in committed_ids:
                match = next(s for s in row["stages"] if s["stage_id"] == sid)
                if pointer["committed_receipt_digests"].get(sid) != match["receipt"].get("receipt_digest"):
                    return False
            sampler = manifest["components"].get("sampler") or {}
            if isinstance(sampler.get("updates"), list) and isinstance(sampler.get("tokens_per_step"), list):
                if sampler["updates"] != list(range(1, manifest["step"] + 1)):
                    return False
                if len(sampler["tokens_per_step"]) != manifest["step"] or \
                        sum(sampler["tokens_per_step"]) != manifest["supervised_tokens"]:
                    return False
            backend = manifest["components"].get("backend") or {}
            native_dir = backend.get("native_checkpoint_dir")
            if native_dir is not None:
                nd = Path(native_dir).resolve()
                if not nd.is_relative_to(run_dir):
                    return False
                _native_checkpoint_verify(
                    nd, expected_step=backend.get("native_step", manifest["step"]),
                    expected_tokens=backend.get("native_tokens", manifest["supervised_tokens"]),
                    expected_spec=backend.get("spec_identity"))
            return True
        except Exception:
            return False

    return verify


# ----- Native terminal payload & server verifier -----

def _stage_summary_for_terminal(full_row):
    return [{"stage_id": s["stage_id"], "sha256": s["receipt"]["sha256"],
             "bytes": s["receipt"]["bytes"], "receipt_digest": s["receipt"]["receipt_digest"]}
            for s in full_row["stages"]]


def _write_native_terminal(store, run_dir, plan, run_id, generation, stage_order):
    run_dir = Path(run_dir)
    full = store.run(run_id)
    require(full["state"] == "RUNNING" and [s["stage_id"] for s in full["stages"]] == list(stage_order),
            "native terminal requires all stages committed and run still RUNNING")
    pointer, manifest, ckpt_dir = _load_verified_pointer(run_dir, plan.identity)
    rel_ckpt = ckpt_dir.relative_to(run_dir).as_posix()
    payload = {
        "run_id": run_id, "plan_id": plan.identity, "generation": int(generation),
        "status": "COMPLETE", "exit_code": 0,
        "step": manifest["step"], "supervised_tokens": manifest["supervised_tokens"],
        "stages": _stage_summary_for_terminal(full),
        "checkpoint": rel_ckpt, "checkpoint_digest": digest(manifest),
    }
    raw = canonical(payload)
    fname = "native-terminal-%d.json" % generation
    _write_exclusive_bytes(run_dir / fname, raw)
    receipt = {**payload, "path": fname, "sha256": _sha256_hex(raw), "bytes": len(raw)}
    _atomic_write_json(run_dir / ("native-terminal-receipt-%d.json" % generation), receipt, exclusive=True)
    return receipt


def _make_terminal_verifier(store, run_dir, plan_id, run_id, owner, generation, stage_order):
    def verify(nt):
        try:
            if type(nt) is not dict:
                return False
            expected_name = "native-terminal-%d.json" % generation
            if nt.get("path") != expected_name or PurePosixPath(expected_name).name != expected_name:
                return False
            run_dir_resolved = Path(run_dir).resolve()
            p = (run_dir_resolved / expected_name).resolve()
            if not p.is_relative_to(run_dir_resolved) or not p.is_file() or p.is_symlink():
                return False
            raw = p.read_bytes()
            if type(nt.get("bytes")) is not int or len(raw) != nt["bytes"]:
                return False
            if hashlib.sha256(raw).hexdigest() != nt.get("sha256"):
                return False
            body = loads(raw.decode("utf-8"))
            if type(body) is not dict or canonical(body) != raw or set(body) != set(_TERMINAL_PAYLOAD_KEYS):
                return False
            if any(body[k] != nt.get(k) for k in _TERMINAL_PAYLOAD_KEYS):
                return False
            if body["run_id"] != run_id or body["plan_id"] != plan_id or body["generation"] != generation:
                return False
            if body["status"] != "COMPLETE" or type(body["exit_code"]) is not int or body["exit_code"] != 0:
                return False
            if type(body["step"]) is not int or type(body["supervised_tokens"]) is not int:
                return False
            row = store.run(run_id)
            if row["state"] not in ("RUNNING", "RECOVERY_REQUIRED") or row["owner"] != owner or \
                    row["generation"] != generation or row["plan_id"] != plan_id:
                return False
            if [s["stage_id"] for s in row["stages"]] != list(stage_order):
                return False
            if body["stages"] != _stage_summary_for_terminal(row):
                return False
            for s in row["stages"]:
                if not _verify_stage_entry(run_dir_resolved, plan_id, s["stage_id"], s["receipt"]):
                    return False
            ckpt_root = (run_dir_resolved / "checkpoints").resolve()
            ckpt_rel = body["checkpoint"]
            if type(ckpt_rel) is not str:
                return False
            ckpt_path = (run_dir_resolved / PurePosixPath(ckpt_rel)).resolve()
            if ckpt_path.parent != ckpt_root:
                return False
            manifest = load_checkpoint(ckpt_path, expected_plan_id=plan_id)
            if digest(manifest) != body["checkpoint_digest"] or manifest["step"] != body["step"] or \
                    manifest["supervised_tokens"] != body["supervised_tokens"]:
                return False
            return True
        except Exception:
            return False

    return verify


# ----- Server-owned plan contexts (fixture / controlled test / DF13) -----

def _make_exact_path_guard(allowed_path):
    expected = Path(allowed_path).resolve()

    def guard(p):
        resolved = Path(p).expanduser().resolve()
        if resolved != expected:
            raise ValueError("path outside server materialized fixture model")
        return str(resolved)

    return guard


def _materialize_fixture_student(service, student_base, tok, sr):
    from ..models.inspector import model_file_snapshot
    root = Path(service.root) / "fixture-models"
    root.mkdir(parents=True, exist_ok=True)
    target = root / sr.content_digest
    if not target.exists():
        staging = Path(tempfile.mkdtemp(prefix=".staging-student-", dir=str(root)))
        published = False
        try:
            model = student_base()
            require(_fixture_model_digest(model) == sr.content_digest, "fixture student digest drift")
            model.save_pretrained(str(staging), safe_serialization=True)
            tok.save_pretrained(str(staging))
            for attempt in range(30):
                try:
                    os.rename(staging, target)
                    published = True
                    break
                except FileExistsError:
                    published = True
                    break
                except PermissionError:
                    time.sleep(min(0.02 * (attempt + 1), 0.2))
            if not published:
                raise PermissionError("could not publish fixture student directory")
        finally:
            if not published or staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
    require(target.is_dir() and not target.is_symlink(), "fixture student directory invalid")
    snapshot = model_file_snapshot(str(target))
    require(snapshot.get("has_config") and snapshot.get("has_safetensors")
            and snapshot.get("has_tokenizer_json") and snapshot.get("has_tokenizer_config")
            and snapshot.get("content_digest"), "materialized fixture student files incomplete")
    return target, snapshot["content_digest"]


def _fixture_model_digest(model):
    from .fixture import _model_digest
    return _model_digest(model)


def _fixture_context(service, project_id, *, template_id="teacher-assisted-lora", version=None,
                     overrides=None, selection_id=None, materialize=True):
    from .fixture import _fixture_inputs, _fixture_data
    from ..contracts.studio import resolve_template
    service.store.project(project_id)
    overrides = {} if overrides is None else overrides
    require(type(overrides) is dict, "overrides must be a dict")
    resolved = resolve_template(template_id or "teacher-assisted-lora", overrides, version=version)
    base_recipe = teacher_assisted_lora()
    require(resolved.recipe.identity == base_recipe.identity,
            "fixture kind supports the native teacher-assisted-lora template recipe")
    recipe = resolved.recipe
    params = recipe.resolve_parameters(resolved.parameters)
    overrides_clean = {k: params[k] for k in ("rank", "learning_rate", "max_steps")}
    teacher, student, student_base, tok, tr, sr, controls, versions, route = _fixture_inputs(
        params["rank"], params["learning_rate"], params["max_steps"])
    fit, dev, protocol = _fixture_data(service, selection_id is not None, params["max_new_tokens"])
    selected = SelectionReceipt("engineering_fixture", tr.content_digest, sr.content_digest,
                                protocol.protocol_digest, digest({"teacher": route(tr), "student": route(sr)}),
                                dev.manifest.manifest_digest)
    definition = loads(recipe.canonical_json)
    require(len(definition["stages"]) <= 16, "fixture stage limit")
    if selection_id is not None:
        confirmed = service.store.confirmed_selection(project_id, selection_id)
        require(confirmed == selected, "confirmed selection does not match fixture model/data/protocol")
        require(any(p["type"] == "SelectionReceipt" for p in definition["inputs"].values()),
                "recipe has no selection input")
        selected = confirmed
    inputs = {}
    for k, p in definition["inputs"].items():
        t, role, view = p["type"], p.get("role"), p.get("view")
        if t == "ModelRef":
            inputs[k] = Value(tr, teacher) if role == "teacher" else Value(sr, student)
        elif t == "DatasetManifest":
            if role == "FIT" and view == "FIT_SOURCE_MANIFEST":
                inputs[k] = Value(fit.manifest, fit)
            elif role == "DEV_SELECTION" and view == "DEV_SELECTION_EVAL_ONLY":
                inputs[k] = Value(dev.manifest, dev)
            else:
                raise ValueError("fixture does not supply requested data view")
        elif t == "EvaluationProtocol":
            inputs[k] = Value(protocol)
        elif t == "SelectionReceipt":
            inputs[k] = Value(selected)
        else:
            raise ValueError("fixture input unavailable")
    adapters = {s["capability"]: digest({"runtime": versions, "fixture_adapter": "w01-graph-v2",
                                         "capability": s["capability"]})
                for s in definition["stages"]}
    plan = recipe.build_plan(project_id, "engineering_fixture",
                             {k: v.record for k, v in inputs.items()}, adapters, params)
    if materialize:
        mdir, model_cd = _materialize_fixture_student(service, student_base, tok, sr)
        mdir_str = str(mdir)
    else:
        mdir_str = str(Path(service.root) / "fixture-models" / sr.content_digest)
        model_cd = None
    return {
        "recipe": recipe, "plan": plan, "inputs": inputs, "student_base": student_base, "tok": tok,
        "tr": tr, "sr": sr, "selected": selected, "controls": controls, "route": route, "params": params,
        "overrides": overrides_clean, "materialized_model_dir": mdir_str, "model_content_digest": model_cd,
        "template_id": resolved.snapshot.get("template_id", template_id),
        "template_version": resolved.snapshot.get("version"),
        "stage_order": list(recipe.order),
    }


def _apply_fixture_bounds(receipt, params):
    reasons = []
    rank, steps, lr, mnt = params.get("rank"), params.get("max_steps"), params.get("learning_rate"), params.get("max_new_tokens")
    if type(rank) is not int or not 1 <= rank <= 8:
        reasons.append("FIXTURE_RANK_LIMIT")
    if type(steps) is not int or not 2 <= steps <= 4:
        reasons.append("FIXTURE_MAX_STEPS_LIMIT")
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not (0 < lr <= 0.01):
        reasons.append("FIXTURE_LEARNING_RATE_LIMIT")
    if type(mnt) is not int or not 2 <= mnt <= 8:
        reasons.append("FIXTURE_MAX_NEW_TOKENS_LIMIT")
    fields = {k: dict(v) for k, v in receipt["fields"].items()}
    fields["fixture.limits"] = _field(
        "fixture.limits", "PASS" if not reasons else "HOLD", reasons,
        reason=("; ".join(reasons) if reasons else ""),
        correction="bounded fixture requires 1<=rank<=8, 2<=max_steps<=4, 0<learning_rate<=0.01, 2<=max_new_tokens<=8"
        if reasons else None)
    receipt = dict(receipt)
    receipt["fields"] = fields
    if reasons:
        receipt["state"] = "HOLD"
        receipt["plannable"] = False
        receipt["fresh_preflight_required"] = True
    receipt["blocking_fields"] = sorted(k for k, f in fields.items() if f["state"] == "HOLD")
    receipt["reasons"] = list(dict.fromkeys(code for k in receipt["blocking_fields"] for code in fields[k]["reasons"]))
    receipt["field_errors"] = _collect_field_errors(fields, [])
    return _finalize_preflight_digest(receipt)


def _evaluate_fixture_preflight(service, project_id, ctx, *, environment=None, expected_plan_digest=None):
    receipt = evaluate_plan_preflight(
        ctx["plan"], project_id=project_id, model_path=ctx["materialized_model_dir"],
        dtype="float32", route=PREFLIGHT_CPU_ROUTE, environment=environment,
        output_dir=str(service.root), path_guard=_make_exact_path_guard(ctx["materialized_model_dir"]),
        namespace="engineering_fixture", expected_plan_digest=expected_plan_digest)
    return _apply_fixture_bounds(receipt, ctx["params"])


_TEST_CAP = "evaluation.generate_score"
_TEST_STAGE_IDS = ("stage_a", "stage_b", "stage_c")


def _test_recipe():
    stages = []
    for i, sid in enumerate(_TEST_STAGE_IDS):
        stages.append({
            "id": sid, "capability": _TEST_CAP, "tool_group": "METRIC",
            "inputs": {"model": "input.student", "data": "input.dev", "protocol": "input.evaluation_protocol"},
            "outputs": {"report": "EvaluationReport"},
            "parameters": {"max_new_tokens": "param.tokens_" + sid[-1]},
        })
    raw = {
        "schema_version": 1, "recipe_id": "r45-controlled-recovery-worker", "revision": "1.0.0",
        "title": "R4.5 controlled recovery test worker (fault injection, not training)",
        "objective": "domain_specialization", "method_refs": [],
        "inputs": {
            "student": {"type": "ModelRef", "role": "student"},
            "dev": {"type": "DatasetManifest", "role": "DEV_SELECTION", "view": "DEV_SELECTION_EVAL_ONLY"},
            "evaluation_protocol": {"type": "EvaluationProtocol"},
        },
        "parameters": {
            "tokens_a": {"type": "integer", "default": 2, "minimum": 1, "maximum": 1000000},
            "tokens_b": {"type": "integer", "default": 3, "minimum": 1, "maximum": 1000000},
            "tokens_c": {"type": "integer", "default": 4, "minimum": 1, "maximum": 1000000},
        },
        "stages": stages,
        "execution": {
            "gpu_policy": "serial_resource_admission", "acquisition_policy": "NEVER",
            "on_error": "stop_affected_dependents", "approval": "explicit_run",
            "resume": "verified_stage_or_native_checkpoint",
        },
        "status": "CONTRACT_VALIDATED_NOT_EXECUTABLE",
    }
    return RecipeDefinition.from_json(canonical(raw).decode())


def _clean_test_config(test_config):
    require(type(test_config) is dict, "test_config must be a dict")
    require(set(test_config) <= {"stage_steps", "step_tokens"}, "unsupported test_config fields")
    stage_steps = test_config.get("stage_steps") or {"stage_a": 2, "stage_b": 4, "stage_c": 6}
    require(type(stage_steps) is dict and set(stage_steps) == set(_TEST_STAGE_IDS), "stage_steps keys mismatch")
    clean_steps = {}
    prev = 0
    for sid in _TEST_STAGE_IDS:
        v = stage_steps[sid]
        require(type(v) is int and prev < v <= 2000, "stage_steps must be strictly increasing positive ints <=2000")
        clean_steps[sid] = v
        prev = v
    raw_tokens = test_config.get("step_tokens")
    if raw_tokens is None:
        clean_tokens = {str(i): 11 + (i % 7) for i in range(1, prev + 1)}
    else:
        require(type(raw_tokens) is dict, "step_tokens must be a dict")
        try:
            clean_tokens = {str(int(k)): v for k, v in raw_tokens.items()}
        except Exception:
            raise ValueError("step_tokens keys must be integer step numbers") from None
        require(set(clean_tokens) == {str(i) for i in range(1, prev + 1)}, "step_tokens must cover 1..max step exactly")
        for k, v in clean_tokens.items():
            require(type(v) is int and 1 <= v <= 10 ** 8, "step_tokens values must be positive ints")
    return {"stage_steps": clean_steps, "step_tokens": clean_tokens}


def _test_context(service, project_id, *, test_config, params_override=None):
    service.store.project(project_id)
    recipe = _test_recipe()
    cfg = _clean_test_config(test_config)
    params = recipe.resolve_parameters(params_override or {})
    records = {
        "student": ModelRef("r45-test-student", digest({"test_student": 1}), digest({"test_tok": 1}), "student"),
        "dev": DatasetManifest(digest({"test_dev": 1}), "DEV_SELECTION", "DEV_SELECTION_EVAL_ONLY", "engineering_fixture"),
        "evaluation_protocol": EvaluationProtocol(digest({"test_protocol": 1}), "DEV_SELECTION"),
    }
    adapters = {_TEST_CAP: digest({"adapter": "r45-controlled-test-worker-v1", "test_config": cfg})}
    plan = recipe.build_plan(project_id, "engineering_fixture", records, adapters, params)
    return {"recipe": recipe, "plan": plan, "records": records,
            "inputs": {k: Value(v) for k, v in records.items()},
            "test_config": cfg, "params_override": params_override or {},
            "stage_order": list(recipe.order)}


_DF13_OVERRIDE_DEFAULTS = {
    "seed": 42, "rank": 8, "learning_rate": 1e-4, "max_steps": 60, "max_length": 128,
    "row_budget": 60, "near_threshold": 0.85, "check_language": True, "dtype": "float16",
    "namespace_id": "engineering_fixture", "max_new_tokens": 4,
}


def _df13_context(service, project_id, *, model_ref, data_refs, overrides=None):
    from ..contracts.recipe import FieldError
    service.store.project(project_id)
    overrides = {} if overrides is None else overrides
    if type(overrides) is not dict:
        raise FieldError("overrides", "overrides must be a dict", None, code="INVALID_OVERRIDES")
    unknown = sorted(set(overrides) - set(_DF13_OVERRIDE_DEFAULTS))
    if unknown:
        raise FieldError(unknown[0], "unknown DF13 plan parameter", None,
                         code="UNKNOWN_PARAMETER", allowed=sorted(_DF13_OVERRIDE_DEFAULTS))
    opts = {**_DF13_OVERRIDE_DEFAULTS, **overrides}

    def one_ref(value, label):
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        if isinstance(value, dict):
            value = value.get("pilot_dir") or value.get("path")
        require(isinstance(value, str) and bool(value.strip()), label + " path required")
        require(bool(service.approved_roots), "approved_roots required for " + label)
        return service.asset(value)

    student_dir = one_ref(model_ref, "student model")
    pilot_dir = one_ref(data_refs, "pilot directory")
    require(student_dir.is_dir() and pilot_dir.is_dir(), "student and pilot directories required")
    dtype = opts["dtype"]
    require(dtype in ("float16", "float32", "bfloat16"), "unsupported DF13 dtype")
    ns = opts["namespace_id"]
    require(isinstance(ns, str) and bool(ns.strip()), "namespace_id required")
    for key in ("seed", "rank", "max_steps", "max_length", "row_budget"):
        require(type(opts[key]) is int, key + " must be integer")
    require(opts["rank"] >= 1 and opts["max_steps"] >= 1 and 8 <= opts["max_length"] <= 4096
            and opts["row_budget"] >= 2, "invalid DF13 integer parameter")
    require(isinstance(opts["learning_rate"], (int, float)) and not isinstance(opts["learning_rate"], bool)
            and 0 < opts["learning_rate"] <= 1.0, "invalid learning_rate")
    build_kwargs = {
        "student_dir": str(student_dir), "pilot_dir": str(pilot_dir), "project": project_id,
        "namespace_id": ns, "seed": opts["seed"], "rank": opts["rank"],
        "learning_rate": opts["learning_rate"], "max_steps": opts["max_steps"],
        "max_length": opts["max_length"], "row_budget": opts["row_budget"],
        "near_threshold": opts["near_threshold"], "check_language": opts["check_language"], "dtype": dtype,
    }
    return _df13_context_from_kwargs(service, project_id, build_kwargs,
                                     max_new_tokens=opts["max_new_tokens"])


def _df13_context_from_kwargs(service, project_id, build_kwargs, *, max_new_tokens=4):
    from . import df13_arms
    require(build_kwargs.get("project") == project_id, "DF13 build_kwargs project mismatch")
    built = df13_arms.build_plan(**build_kwargs)
    ns = build_kwargs["namespace_id"]
    route = built["plan"]["route"]
    plan = RunSpec.create(
        project_id, ns,
        digest({"df13_recipe": "matched-arms", "version": df13_arms.VERSION, "route": route}),
        inputs={"student": record_identity(built["student"]),
                "fit": built["pilot"]["manifest_digests"]["FIT"],
                "dev": built["pilot"]["manifest_digests"]["DEV_SELECTION"],
                "retention": built["pilot"]["manifest_digests"]["RETENTION"]},
        adapters={"training.lora_sft": digest({
            "df13_plan_id": built["plan_id"], "route": route,
            "specs": {a: built["specs"][a].identity for a in ("reference", "teacher")}})},
        parameters={"rank": build_kwargs["rank"], "learning_rate": build_kwargs["learning_rate"],
                    "max_steps": build_kwargs["max_steps"], "max_length": build_kwargs["max_length"],
                    "seed": build_kwargs["seed"]})
    return {"plan": plan, "built": built, "build_kwargs": dict(build_kwargs), "dtype": build_kwargs["dtype"],
            "route": route, "max_new_tokens": max_new_tokens,
            "stage_order": ["reference_sft", "teacher_sft"]}


def _apply_expected_preflight_digest(receipt, expected_preflight_digest):
    receipt = _finalize_preflight_digest(receipt)
    if expected_preflight_digest is not None and expected_preflight_digest != receipt["preflight_digest"]:
        fields = dict(receipt["fields"])
        fields["preflight"] = _field(
            "preflight", "HOLD", ["PREFLIGHT_DIGEST_MISMATCH"],
            reason="receipt does not match expected_preflight_digest",
            correction="run a fresh preflight and use its exact preflight_digest")
        receipt = dict(receipt)
        receipt["fields"] = fields
        receipt["state"] = "HOLD"
        receipt["plannable"] = False
        receipt["fresh_preflight_required"] = True
        receipt["blocking_fields"] = sorted(k for k, f in fields.items() if f["state"] == "HOLD")
        receipt["reasons"] = list(dict.fromkeys(
            code for k in receipt["blocking_fields"] for code in fields[k]["reasons"]))
        receipt["field_errors"] = _collect_field_errors(fields, [])
        receipt = _finalize_preflight_digest(receipt)
    return receipt


def _run_plan_preflight(service, project_id, kind="fixture", template_id="teacher-assisted-lora",
                        overrides=None, *, version=None, model_ref=None, data_refs=None,
                        environment=None, expected_plan_digest=None, expected_preflight_digest=None,
                        selection_id=None, _test_binding=None):
    from . import df13_cuda
    from ..contracts.recipe import FieldError
    service.store.project(project_id)
    require(isinstance(kind, str) and kind in RUN_KINDS, "unsupported run kind")
    if _test_binding is None:
        require(kind in HTTP_RUN_KINDS, "run kind is not enabled for standard preflight issuance")
    else:
        require(kind == "test_worker" and type(_test_binding) is dict, "invalid controlled test binding")
    _studio_validate_bindings(service, project_id, model_ref=model_ref, data_refs=data_refs)
    _studio_check_binding_claims(overrides if overrides is not None else {}, "overrides")
    if overrides is not None:
        require(type(overrides) is dict, "overrides must be a dict")
    if expected_plan_digest is not None:
        require(_is_hex64(expected_plan_digest), "expected_plan_digest must be 64-hex")

    if kind == "fixture":
        require(model_ref is None and data_refs is None,
                "fixture kind binds server-owned synthetic fixture inputs; model_ref/data_refs not accepted")
        ctx = _fixture_context(service, project_id, template_id=template_id, version=version,
                               overrides=overrides, selection_id=selection_id, materialize=True)
        receipt = _evaluate_fixture_preflight(service, project_id, ctx, environment=environment,
                                              expected_plan_digest=expected_plan_digest)
        binding = {
            "kind": "fixture", "plan_digest": ctx["plan"].identity,
            "template_id": ctx["template_id"], "version": ctx["template_version"],
            "overrides": ctx["overrides"], "selection_id": selection_id,
            "materialized_model_dir": ctx["materialized_model_dir"],
            "model_content_digest": ctx["model_content_digest"],
            "stage_order": ctx["stage_order"], "namespace": "engineering_fixture",
        }
    elif kind == "test_worker":
        cfg = _test_binding.get("test_config") or {
            k: _test_binding[k] for k in ("stage_steps", "step_tokens") if k in _test_binding}
        params_override = _test_binding.get("overrides")
        ctx = _test_context(service, project_id, test_config=cfg, params_override=params_override)
        env_block, measured = df13_cuda.observe_preflight_environment(
            environment=environment, route=PREFLIGHT_CPU_ROUTE, dtype="float32",
            renderer="plain-supervision-v1", disk_path=str(service.root))
        plan_reasons = ["PLAN_DIGEST_MISMATCH"] if expected_plan_digest is not None and \
            expected_plan_digest != ctx["plan"].identity else []
        fields = {
            "plan": _field("plan", "PASS", plan_reasons,
                           correction="re-run controlled test preflight" if plan_reasons else None),
            "environment": _field("environment", "PASS", []),
        }
        summary = {
            "project": project_id, "service_project_id": project_id, "kind": "CONTROLLED_TEST_WORKER",
            "namespace": "engineering_fixture", "parameters": loads(ctx["plan"].parameters_json),
            "test_config": ctx["test_config"], "route": PREFLIGHT_CPU_ROUTE, "dtype": "float32",
            "seed": 42, "base_digest": ctx["records"]["student"].content_digest,
            "tokenizer_digest": ctx["records"]["student"].tokenizer_digest,
            "data": loads(ctx["plan"].input_identities_json),
        }
        blocking = sorted(k for k, f in fields.items() if f["state"] == "HOLD")
        receipt = {
            "scope": TEST_PREFLIGHT_SCOPE, "preflight_version": PREFLIGHT_VERSION, "version": "1.0.0",
            "state": "HOLD" if blocking else "PLANNABLE", "plannable": not blocking,
            "plan_digest": ctx["plan"].identity, "plan_digest_basis": "RUN_SPEC_IDENTITY",
            "plan_summary": summary, "project_id": project_id, "plan_project": project_id,
            "template_id": "r45-controlled-recovery-worker", "template_version": None, "snapshot_digest": None,
            "fields": fields, "blocking_fields": blocking,
            "reasons": list(dict.fromkeys(code for k in blocking for code in fields[k]["reasons"])),
            "field_errors": _collect_field_errors(fields, []), "editable": False, "plan_preserved": True,
            "environment": env_block, "environment_digest": env_block["environment_digest"],
            "dependency_matrix": env_block["dependency_matrix"],
            "resources": {"estimated": {}, "measured": measured},
            "bindings": {
                "plan_digest": ctx["plan"].identity, "route": PREFLIGHT_CPU_ROUTE, "dtype": "float32",
                "renderer": "plain-supervision-v1", "test_config_digest": digest(ctx["test_config"]),
                "environment_digest": env_block["environment_digest"],
            },
            "runnability_status": "CONTROLLED_FAULT_INJECTION_NOT_TRAINING",
            "verified_runnable": False, "runnable": False, "training_authorized": False,
            "run_authorized": False, "execution_authorized": False, "confirmation_required": True,
            "fresh_preflight_required": bool(blocking), "native_training": "CONTROLLED_TEST_ONLY",
            "real_training_evidence": False, "gpu_allocated": False,
        }
        receipt = _finalize_preflight_digest(receipt)
        binding = {
            "kind": "test_worker", "plan_digest": ctx["plan"].identity, "test_config": ctx["test_config"],
            "params_override": ctx["params_override"], "stage_order": ctx["stage_order"],
            "namespace": "engineering_fixture",
        }
    else:
        ctx = _df13_context(service, project_id, model_ref=model_ref, data_refs=data_refs, overrides=overrides)
        guard = (lambda p: str(service.asset(p))) if service.approved_roots else None
        receipt = evaluate_plan_preflight(
            ctx["plan"], project_id=project_id, model_path=ctx["build_kwargs"]["student_dir"],
            dtype=ctx["dtype"], route=ctx["route"], environment=environment,
            output_dir=str(service.root), path_guard=guard, namespace=ctx["plan"].namespace,
            expected_plan_digest=expected_plan_digest)
        receipt = _finalize_preflight_digest(receipt)
        binding = {
            "kind": "df13", "plan_digest": ctx["plan"].identity, "build_kwargs": ctx["build_kwargs"],
            "max_new_tokens": ctx["max_new_tokens"], "dtype": ctx["dtype"], "route": ctx["route"],
            "df13_plan_id": ctx["built"]["plan_id"], "student_dir": ctx["build_kwargs"]["student_dir"],
            "stage_order": ctx["stage_order"], "namespace": ctx["plan"].namespace,
        }

    receipt["run_kind"] = kind
    receipt["candidate_only"] = True
    receipt = _apply_expected_preflight_digest(receipt, expected_preflight_digest)
    _persist_issued_preflight(service, project_id, receipt, binding)
    return receipt


# ----- Preflight verification, live environment and admission for run submit -----

def _require_startup_admission(service, project_id, binding):
    from ..data.typed_registry import TrainingAdmissionVerifier
    registry = service._dataset_registry(project_id)
    verifier = getattr(registry, "_admission_verifier", None)
    if not isinstance(verifier, TrainingAdmissionVerifier):
        raise StateConflict("training admission verifier is not configured at startup; client cannot self-admit")
    raise StateConflict("application training admission is not enabled in candidate-only T03A run service")


def _verify_preflight_for_submit(service, project_id, record, expected_plan_digest):
    from . import df13_cuda
    receipt = record["receipt"]
    binding = record["binding"]
    kind = record["kind"]
    if binding.get("kind") != kind or kind not in RUN_KINDS:
        raise StateConflict("preflight binding kind mismatch")
    if record["project_id"] != project_id or receipt.get("project_id") != project_id or \
            receipt.get("plan_project") not in (None, project_id):
        raise StateConflict("preflight project does not match submit project")
    if not (record["plan_digest"] == expected_plan_digest == receipt.get("plan_digest")
            == binding.get("plan_digest")):
        raise StateConflict("expected_plan_digest does not match issued preflight plan digest")
    if receipt.get("preflight_version") != PREFLIGHT_VERSION:
        raise StateConflict("preflight_version mismatch")
    if receipt.get("state") != "PLANNABLE" or receipt.get("plannable") is not True:
        raise StateConflict("preflight state is not PLANNABLE: " + ",".join(receipt.get("reasons") or []))

    env_block = receipt.get("environment")
    bindings = receipt.get("bindings") or {}
    if not isinstance(env_block, dict) or env_block.get("source") != "LIVE_OBSERVED":
        raise StateConflict("run confirmation requires LIVE_OBSERVED preflight environment, not caller snapshot")
    if receipt.get("environment_digest") != env_block.get("environment_digest"):
        raise StateConflict("preflight environment_digest mismatch")
    live_env, _ = df13_cuda.observe_preflight_environment(
        environment=None, route=bindings.get("route"), dtype=bindings.get("dtype"),
        renderer=bindings.get("renderer"), disk_path=str(service.root))
    if live_env.get("source") != "LIVE_OBSERVED" or live_env["environment_digest"] != env_block.get("environment_digest") \
            or live_env.get("dependency_matrix") != receipt.get("dependency_matrix"):
        raise StateConflict("live environment or live package metadata changed since preflight")

    if kind == "fixture":
        ctx = _fixture_context(service, project_id, template_id=binding["template_id"],
                               version=binding.get("version"), overrides=binding.get("overrides"),
                               selection_id=binding.get("selection_id"), materialize=True)
        run_spec = ctx["plan"]
        if run_spec.identity != expected_plan_digest or run_spec.namespace != "engineering_fixture":
            raise StateConflict("plan drift: rebuilt fixture RunSpec identity differs")
        mdir_now = Path(ctx["materialized_model_dir"]).resolve()
        if mdir_now != Path(binding["materialized_model_dir"]).resolve() or \
                ctx["model_content_digest"] != binding["model_content_digest"]:
            raise StateConflict("fixture model content drift since preflight")
        guard = _make_exact_path_guard(binding["materialized_model_dir"])
        fresh = _evaluate_fixture_preflight(service, project_id, ctx, environment=None)
        if fresh["state"] != "PLANNABLE" or fresh["plan_digest"] != expected_plan_digest or \
                fresh.get("environment_digest") != receipt.get("environment_digest"):
            raise StateConflict("fresh live preflight is not PLANNABLE or plan/environment drifted")
        fr = evaluate_preflight_freshness(
            receipt, project_id=project_id, model_path=binding["materialized_model_dir"],
            environment=None, expected_plan_digest=expected_plan_digest, path_guard=guard)
        if fr.get("valid") is not True:
            raise StateConflict("preflight freshness check failed: " + ",".join(fr.get("reasons") or []))
        return run_spec, binding, "ENGINEERING_FIXTURE_CONFIRMED", list(ctx["stage_order"]), run_spec.namespace

    if kind == "df13":
        ctx = _df13_context_from_kwargs(service, project_id, binding["build_kwargs"],
                                        max_new_tokens=binding.get("max_new_tokens", 4))
        run_spec = ctx["plan"]
        if run_spec.identity != expected_plan_digest or ctx["built"]["plan_id"] != binding["df13_plan_id"]:
            raise StateConflict("plan drift: rebuilt DF13 plan identity differs")
        guard = (lambda p: str(service.asset(p))) if service.approved_roots else None
        fresh = evaluate_plan_preflight(
            run_spec, project_id=project_id, model_path=binding["student_dir"], dtype=binding["dtype"],
            route=binding["route"], environment=None, output_dir=str(service.root), path_guard=guard,
            namespace=run_spec.namespace)
        if fresh["state"] != "PLANNABLE" or fresh["plan_digest"] != expected_plan_digest or \
                fresh.get("environment_digest") != receipt.get("environment_digest"):
            raise StateConflict("fresh live DF13 preflight is not PLANNABLE or drifted")
        fr = evaluate_preflight_freshness(
            receipt, project_id=project_id, model_path=binding["student_dir"], environment=None,
            expected_plan_digest=expected_plan_digest, path_guard=guard)
        if fr.get("valid") is not True:
            raise StateConflict("preflight freshness check failed: " + ",".join(fr.get("reasons") or []))
        if run_spec.namespace == "engineering_fixture":
            admission = "DF13_CANDIDATE_FIXTURE_CONFIRMED"
        else:
            _require_startup_admission(service, project_id, binding)
            admission = "STARTUP_ADMISSION"
        return run_spec, binding, admission, list(ctx["stage_order"]), run_spec.namespace

    if kind == "test_worker":
        if receipt.get("scope") != TEST_PREFLIGHT_SCOPE or binding.get("test_config") is None:
            raise StateConflict("invalid controlled test preflight binding")
        if digest(binding["test_config"]) != bindings.get("test_config_digest"):
            raise StateConflict("controlled test config drift since preflight")
        ctx = _test_context(service, project_id, test_config=binding["test_config"],
                            params_override=binding.get("params_override"))
        run_spec = ctx["plan"]
        if run_spec.identity != expected_plan_digest or run_spec.namespace != "engineering_fixture":
            raise StateConflict("plan drift: rebuilt test RunSpec identity differs")
        return run_spec, binding, "CONTROLLED_TEST_HARNESS", list(ctx["stage_order"]), run_spec.namespace

    # kind == "studio": persisted Studio preflight is real, but application execution stays fail-closed.
    _require_startup_admission(service, project_id, binding)
    raise StateConflict("studio application execution binding is not enabled in candidate-only run service")


# ----- Run views, idempotent submit, project-scoped status/cancel/resume/retry -----

def _run_dir_for(service, run_id):
    root = Path(service.root).resolve()
    rdir = (root / "runs" / str(run_id)).resolve()
    require(rdir.parent == (root / "runs").resolve(), "invalid run id path")
    return rdir


def _project_run_row(service, project_id, run_id):
    row = service.store.run(run_id)
    with service.store._db() as db:
        prow = db.execute("SELECT project_id FROM plans WHERE id=?", (row["plan_id"],)).fetchone()
    if prow is None or prow["project_id"] != project_id:
        raise KeyError("run not found in project")
    return row


def _run_view(service, run_id, *, replayed=None):
    row = service.store.run(run_id)
    with service.store._db() as db:
        prow = db.execute("SELECT project_id FROM plans WHERE id=?", (row["plan_id"],)).fetchone()
    project_id = prow["project_id"] if prow else None
    run_dir = _run_dir_for(service, run_id)
    sub = None
    sub_path = run_dir / "submission.json"
    if sub_path.is_file() and not sub_path.is_symlink():
        try:
            candidate = _read_canonical_json(sub_path, max_bytes=4 * 1024 * 1024, inside=run_dir)
            if digest({k: v for k, v in candidate.items() if k != "submission_digest"}) == candidate.get("submission_digest"):
                sub = candidate
        except Exception:
            sub = None
    stage_order = list(sub["stage_order"]) if sub and isinstance(sub.get("stage_order"), list) else None
    prog = service.store.progress(run_id, stage_order=stage_order)
    view = dict(row)
    view["request_key"] = sub.get("request_key") if sub else row["request_key"]
    view["internal_request_key"] = row["request_key"]
    view["run_id"] = row["id"]
    view["project_id"] = project_id
    view["expected_plan_digest"] = sub.get("expected_plan_digest") if sub else row["plan_id"]
    view["preflight_digest"] = sub.get("preflight_digest") if sub else None
    view["terminal"] = row["state"] in ("COMPLETE", "FAILED", "CANCELLED")
    view["recovery_required"] = row["state"] in ("RECOVERY_REQUIRED", "INTERRUPTED")
    view["cancel_requested"] = bool(row["cancel_requested"])
    view["progress"] = prog
    view["completed"] = prog["completed"]
    view["total"] = prog["total"]
    view["next"] = prog["next"]
    view["completed_stages"] = prog["completed_stages"]
    view["step"] = prog["step"]
    view["supervised_tokens"] = prog["supervised_tokens"]
    view["stage_order"] = stage_order
    view["kind"] = sub.get("kind") if sub else "legacy"
    view["scope"] = sub.get("scope") if sub else row.get("namespace")
    view["namespace"] = sub.get("namespace") if sub else None
    view["summary_digest"] = sub.get("summary_digest") if sub else None
    view["admission_scope"] = sub.get("admission_scope") if sub else None
    view["native_training"] = bool(sub.get("native_training")) if sub else False
    view["application_training_evidence"] = False
    view["candidate_only"] = True
    view["training_authorized"] = False
    view["application_runnable"] = False
    view["runnable"] = False
    if sub and sub["kind"] == "test_worker":
        view["fault_injection_harness"] = True
    complete_events = [e for e in row["events"] if e["kind"] == "COMPLETE"]
    if complete_events:
        view["native_terminal_digest"] = complete_events[-1]["detail"].get("native_terminal_digest")
    if replayed is not None:
        view["replayed"] = bool(replayed)
    return _jsonable(view)


def _project_run_status(service, project_id, run_id):
    service.store.project(project_id)
    service.store.reconcile()
    _project_run_row(service, project_id, run_id)
    return _project_run_view(service, run_id)


def _project_run_view(service, run_id, *, replayed=None):
    view = _run_view(service, run_id, replayed=replayed)
    if view.get("kind") == _DAG_WORKER_KIND or service.store.dag_run(run_id, required=False) is not None:
        return _dag_run_view(service, run_id, base=view, replayed=replayed)
    _t05b_enrich_status_view(service, view)
    return view


def _list_project_runs(service, project_id):
    service.store.project(project_id)
    service.store.reconcile()
    with service.store._db() as db:
        rows = db.execute(
            "SELECT r.id FROM runs r JOIN plans p ON r.plan_id=p.id WHERE p.project_id=? ORDER BY r.rowid DESC LIMIT 200",
            (project_id,)).fetchall()
    out = []
    for r in rows:
        if service.store.dag_run(r["id"], required=False) is not None:
            out.append(_dag_run_summary_view(service, r["id"]))
            continue
        view = _run_view(service, r["id"])
        # Metadata-only listing: never claim byte-verified artifacts or quality from list polling.
        archives = _t05b_list_archives(service, view["project_id"], view["run_id"])
        view["training_status"] = view["state"]
        view["quality_status"] = (archives[-1]["quality_status"] if archives else "UNEVALUATED")
        view["evaluation_status"] = (archives[-1]["evaluation_status"] if archives else "UNEVALUATED")
        view["adoption_status"] = (archives[-1]["adoption_status"] if archives else "NOT_DETERMINED")
        view["artifact_status"] = "NOT_RECHECKED"
        view["verification_scope"] = "METADATA_ONLY_LIST"
        view["base_replaced"] = False
        view["replaces_base"] = False
        view["selected_model_qualified"] = False
        view["archives"] = [_t05b_archive_brief(a) for a in archives]
        out.append(view)
    return out


def _cancel_project_run(service, project_id, run_id):
    service.store.project(project_id)
    _project_run_row(service, project_id, run_id)
    if service.store.dag_run(run_id, required=False) is not None:
        service.store.cancel_dag_run(run_id)
        _cancel_dag_07b_jobs(service, run_id)
        return _project_run_view(service, run_id)
    service.store.request_cancel(run_id)
    return _project_run_view(service, run_id)


def _resolve_expected_plan(expected_plan_id, expected_plan_digest):
    if expected_plan_id is not None and expected_plan_digest is not None:
        if expected_plan_id != expected_plan_digest:
            raise ValueError("conflicting expected plan digests")
    value = expected_plan_digest if expected_plan_digest is not None else expected_plan_id
    if not _is_hex64(value):
        raise ValueError("expected plan digest must be a 64-hex string")
    return value


def _write_submission_and_index(service, project_id, request_key, row, run_spec, binding,
                                admission_scope, namespace, summary, summary_digest, stage_order,
                                preflight_digest):
    run_id = row["id"]
    run_dir = _run_dir_for(service, run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    kind = binding["kind"]
    scope_label = ("CONTROLLED_TEST_WORKER" if kind == "test_worker" else
                   "DF13_CANDIDATE" if kind == "df13" else "engineering_fixture")
    sub_body = {
        "version": RUN_SERVICE_VERSION, "run_id": run_id, "project_id": project_id,
        "request_key": request_key, "kind": kind, "scope": scope_label, "namespace": namespace,
        "expected_plan_digest": summary["expected_plan_digest"], "preflight_digest": preflight_digest,
        "plan_id": run_spec.identity, "summary": summary, "summary_digest": summary_digest,
        "admission_scope": admission_scope, "stage_order": list(stage_order),
        "native_training": kind in ("fixture", "df13"), "binding": _jsonable(binding),
        "binding_digest": digest(_jsonable(binding)), "created_at": time.time(),
        "training_authorized": False, "application_runnable": False, "candidate_only": True,
    }
    sub_body["submission_digest"] = digest(sub_body)
    sub_path = run_dir / "submission.json"
    replayed = False
    try:
        _atomic_write_json(sub_path, sub_body, exclusive=True)
    except FileExistsError:
        replayed = True
        existing = _read_canonical_json(sub_path, max_bytes=4 * 1024 * 1024, inside=run_dir)
        if existing.get("summary_digest") != summary_digest or existing.get("project_id") != project_id or \
                existing.get("request_key") != request_key:
            raise StateConflict("request key bound to another run summary")

    key_hash = digest({"r45_request_index": True, "project_id": project_id, "request_key": request_key})
    idx_dir = Path(service.root) / "run-requests"
    idx_path = idx_dir / (key_hash + ".json")
    idx_body = {
        "version": RUN_SERVICE_VERSION, "project_id": project_id, "request_key": request_key,
        "run_id": run_id, "expected_plan_digest": sub_body["expected_plan_digest"],
        "preflight_digest": sub_body["preflight_digest"], "summary_digest": summary_digest,
    }
    idx_body["index_digest"] = digest(idx_body)
    try:
        _atomic_write_json(idx_path, idx_body, exclusive=True)
    except FileExistsError:
        existing_idx = _read_canonical_json(idx_path, max_bytes=65536, inside=idx_dir)
        if existing_idx.get("run_id") != run_id or existing_idx.get("summary_digest") != summary_digest:
            raise StateConflict("request key bound to another run summary")
        replayed = True
    return replayed


def _submit_run(service, project_id, request_key, expected_plan_digest, expected_preflight_digest,
                *, expected_plan_id=None, confirmed=False, background=True):
    service.store.project(project_id)
    expected_plan_digest = _resolve_expected_plan(expected_plan_id, expected_plan_digest)
    require(isinstance(request_key, str) and 0 < len(request_key.strip()) and len(request_key) <= 128
            and "\x00" not in request_key, "invalid request_key")
    if not _is_hex64(expected_preflight_digest):
        raise ValueError("expected_preflight_digest must be a 64-hex string")
    require(confirmed is True, "explicit run confirmation (confirmed=True) is required")
    require(type(background) is bool, "background must be a boolean")

    key_hash = digest({"r45_request_index": True, "project_id": project_id, "request_key": request_key})
    idx_dir = Path(service.root) / "run-requests"
    idx_path = idx_dir / (key_hash + ".json")
    if idx_path.is_file() and not idx_path.is_symlink():
        idx = _read_canonical_json(idx_path, max_bytes=65536, inside=idx_dir)
        if digest({k: v for k, v in idx.items() if k != "index_digest"}) != idx.get("index_digest") or \
                idx.get("project_id") != project_id or idx.get("request_key") != request_key:
            raise StateConflict("request index integrity check failed")
        if idx.get("expected_plan_digest") != expected_plan_digest:
            raise StateConflict("request key bound to another run summary")
        _project_run_row(service, project_id, idx["run_id"])
        return _project_run_view(service, idx["run_id"], replayed=True)

    record = _load_issued_preflight(service, expected_preflight_digest)
    run_spec, binding, admission_scope, stage_order, namespace = _verify_preflight_for_submit(
        service, project_id, record, expected_plan_digest)
    receipt = record["receipt"]

    # Only persist executable plan authority AFTER preflight + admission checks pass.
    service.store.save_plan(run_spec, executable=True)
    internal_key = digest({"r45_run_request": True, "project_id": project_id, "request_key": request_key})
    row = service.store.start(run_spec.identity, internal_key, expected_plan_id=run_spec.identity)
    summary = {
        "version": RUN_SERVICE_VERSION, "project_id": project_id, "kind": binding["kind"],
        "expected_plan_digest": expected_plan_digest, "run_spec_id": run_spec.identity,
        "namespace": namespace, "plan_summary": _jsonable(receipt.get("plan_summary")),
        "admission_scope": admission_scope,
    }
    summary_digest = digest(summary)
    replayed = _write_submission_and_index(
        service, project_id, request_key, row, run_spec, binding, admission_scope,
        namespace, summary, summary_digest, stage_order, expected_preflight_digest)
    if row["state"] != "QUEUED":
        replayed = True
    if background and row["state"] == "QUEUED":
        service.start_run_supervisor()
    return _project_run_view(service, row["id"], replayed=replayed)


def _resume_or_retry_project_run(service, project_id, run_id, action, *, expected_plan_id,
                                 expected_plan_digest, background=True):
    service.store.project(project_id)
    expected_plan = _resolve_expected_plan(expected_plan_id, expected_plan_digest)
    require(type(background) is bool, "background must be a boolean")
    row = _project_run_row(service, project_id, run_id)
    dag_meta = service.store.dag_run(run_id, required=False)
    if dag_meta is not None:
        if expected_plan not in (dag_meta["plan_digest"], row["plan_id"]):
            raise ValueError("expected plan digest mismatch")
        service.store.reconcile_dag_attempts(run_id)
        if action == "resume":
            nxt = service.store.resume_dag_run(run_id)
        elif action == "retry":
            nxt = service.store.retry_dag_run(run_id)
        else:
            raise ValueError("unknown recovery action")
        if background and nxt["state"] == "QUEUED":
            service.start_run_supervisor()
        return _project_run_view(service, run_id)
    run_dir = _run_dir_for(service, run_id)
    sub_path = run_dir / "submission.json"
    require(sub_path.is_file(), "run was not submitted through candidate run service")
    sub = _read_canonical_json(sub_path, max_bytes=4 * 1024 * 1024, inside=run_dir)
    if expected_plan != sub.get("expected_plan_digest"):
        raise ValueError("expected plan digest mismatch")
    if action == "resume":
        service.store.resume(run_id, verify_checkpoint=_make_run_checkpoint_verifier(service, row["plan_id"]),
                             expected_plan_id=row["plan_id"])
    elif action == "retry":
        service.store.retry(run_id, verify_checkpoint=_make_run_checkpoint_verifier(service, row["plan_id"]),
                            expected_plan_id=row["plan_id"])
    else:
        raise ValueError("unknown recovery action")
    if background:
        service.start_run_supervisor()
    return _project_run_view(service, run_id)


def _set_test_faults(service, run_id, faults):
    require(type(faults) is dict and set(faults) <= _TEST_FAULT_KEYS, "unsupported test fault keys")
    rdir = _run_dir_for(service, run_id)
    sub = _read_canonical_json(rdir / "submission.json", max_bytes=4 * 1024 * 1024, inside=rdir)
    if sub.get("kind") != "test_worker":
        raise ValueError("fault injection can only target a controlled test_worker run")
    clean = _jsonable(faults)
    canonical(clean)
    if "block_stage" in clean:
        require(clean["block_stage"] in _TEST_STAGE_IDS or clean["block_stage"] is None, "invalid block_stage")
    for k in ("kill_stage", "half_write_on_stage"):
        if k in clean:
            require(clean[k] in _TEST_STAGE_IDS or clean[k] is None, "invalid stage in fault: " + k)
    for k in ("kill_step",):
        if k in clean:
            require(clean[k] is None or (type(clean[k]) is int and clean[k] >= 1), "invalid kill_step")
    if "kill_after_step" in clean:
        require(type(clean["kill_after_step"]) in (int, dict), "invalid kill_after_step")
    if "exit_zero_without_terminal" in clean:
        require(type(clean["exit_zero_without_terminal"]) is bool, "exit_zero_without_terminal must be bool")
    _atomic_write_json(rdir / "test-faults.json", clean)
    return clean


def _reap_verified_dead_orphans(service):
    service.store.reconcile()
    with service.store._db() as db:
        rows = [dict(r) for r in db.execute("SELECT * FROM runs WHERE state='RECOVERY_REQUIRED' ORDER BY rowid").fetchall()]
    reaped, still_running, unknown = [], [], []
    for row in rows:
        run_dir = _run_dir_for(service, row["id"])
        info_path = run_dir / "worker-process.json"
        pid = None
        if info_path.is_file() and not info_path.is_symlink():
            try:
                info = _read_canonical_json(info_path, max_bytes=65536, inside=run_dir)
                if info.get("owner") == row["owner"] and info.get("generation") == row["generation"]:
                    pid = info.get("pid")
            except Exception:
                pid = None
        if type(pid) is not int or pid <= 0:
            unknown.append(row["id"])
            continue
        if _pid_alive(pid):
            still_running.append({"run_id": row["id"], "pid": pid})
            continue
        try:
            service.store.acknowledge_reaped(row["id"], row["owner"], row["generation"])
            reaped.append({"run_id": row["id"], "pid": pid})
        except StateConflict:
            pass
    return {"reaped": reaped, "still_running": still_running, "unverified": unknown,
            "busy": service.store.busy()}


# ----- Worker-side persist helper shared by fixture / test_worker / DF13 runtimes -----

def _publish_after_stage_commit(run_dir, plan, submission, evidence, *, base_digest, data_digest,
                                adapter_version, role):
    run_dir = Path(run_dir)
    prev_manifest = None
    try:
        _, prev_manifest, _ = _load_verified_pointer(run_dir, plan.identity, "latest.json")
    except Exception:
        prev_manifest = None
    step = evidence.get("step") if type(evidence.get("step")) is int else \
        (prev_manifest["step"] if prev_manifest else 0)
    tokens = evidence.get("supervised_tokens") if type(evidence.get("supervised_tokens")) is int else \
        (prev_manifest["supervised_tokens"] if prev_manifest else 0)
    backend_extra = {}
    if evidence.get("native_checkpoint"):
        native_step = evidence.get("native_step", step)
        native_tokens = evidence.get("native_tokens", tokens)
        backend_extra = {
            "native_checkpoint_dir": str(Path(evidence["native_checkpoint"]).resolve()),
            "native_step": native_step, "native_tokens": native_tokens,
            "spec_identity": evidence.get("spec_identity"),
        }
    elif prev_manifest is not None:
        for key in ("native_checkpoint_dir", "native_step", "native_tokens", "spec_identity"):
            val = (prev_manifest["components"].get("backend") or {}).get(key)
            if val is not None:
                backend_extra[key] = val
    extra = {"base_digest": base_digest, "data_digest": data_digest, "adapter_version": adapter_version,
             "device": "cpu", "role": role}
    if submission.get("kind") == "test_worker":
        st_tokens = (submission.get("binding") or {}).get("test_config", {}).get("step_tokens") or {}
        if type(step) is int and step >= 0 and all(str(i) in st_tokens for i in range(1, step + 1)):
            extra["sampler"] = {
                "updates": list(range(1, step + 1)),
                "tokens_per_step": [st_tokens[str(i)] for i in range(1, step + 1)],
            }
    if backend_extra.get("native_checkpoint_dir"):
        _native_checkpoint_verify(
            backend_extra["native_checkpoint_dir"], expected_step=backend_extra["native_step"],
            expected_tokens=backend_extra["native_tokens"], expected_spec=backend_extra.get("spec_identity"))
        extra["backend"] = backend_extra
    return _publish_run_checkpoint(
        run_dir, plan, submission, scope="stage_commit",
        stage_id=evidence.get("stage_id") if isinstance(evidence.get("stage_id"), str) else None,
        step=step, supervised_tokens=tokens, extra_components=extra)


def _make_run_persist(store, run_dir, plan, submission, run_id, owner, generation, check, *,
                      base_digest, data_digest, adapter_version, role="FIT"):
    def persist(sid, input_digest, version, upstream, identities, result):
        check()
        _, stored, _ = _commit_stage(store, run_dir, plan, run_id, owner, generation, sid,
                                     input_digest, version, upstream, identities, result)
        _publish_after_stage_commit(
            run_dir, plan, submission, stored["evidence"], base_digest=base_digest,
            data_digest=data_digest, adapter_version=adapter_version, role=role)
        return stored["receipt_digest"]

    return persist


# ----- Controlled fault-injection test runtime (run_graph; NOT training evidence) -----

def _append_jsonl(path, entry):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical(_jsonable(entry)) + b"\n"
    with p.open("ab") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def _load_test_faults(run_dir):
    p = Path(run_dir) / "test-faults.json"
    if not p.exists():
        return {}
    obj = _read_canonical_json(p, max_bytes=65536, inside=run_dir)
    require(set(obj) <= _TEST_FAULT_KEYS, "unsupported test fault keys in file")
    return obj


def _run_test_graph(service, store, run_dir, plan, submission, run_id, owner, generation,
                    check, active):
    binding = submission["binding"]
    ctx = _test_context(service, submission["project_id"], test_config=binding["test_config"],
                        params_override=binding.get("params_override"))
    require(ctx["plan"].identity == plan.identity, "test worker plan rebuild mismatch")
    cfg = ctx["test_config"]
    stage_steps = cfg["stage_steps"]
    step_tokens = cfg["step_tokens"]
    order = list(ctx["recipe"].order)
    require(order == list(submission["stage_order"]), "test stage order mismatch")
    base_digest = ctx["records"]["student"].content_digest
    data_digest = ctx["records"]["dev"].manifest_digest
    version = loads(plan.adapter_versions_json)[_TEST_CAP]

    persist = _make_run_persist(store, run_dir, plan, submission, run_id, owner, generation, check,
                                base_digest=base_digest, data_digest=data_digest,
                                adapter_version=version, role="DEV_SELECTION")

    def handler(sid, values, params):
        active["stage"] = sid
        check()
        idx = order.index(sid)
        stage_base = 0 if idx == 0 else stage_steps[order[idx - 1]]
        target = stage_steps[sid]
        _append_jsonl(run_dir / ("stage-calls-gen-%d.jsonl" % generation), {
            "stage_id": sid, "generation": generation, "kind": "test_worker",
        })

        # Resume mid-stage only from an immutable, verified training_step checkpoint.
        start_step = stage_base
        stage_ptr = run_dir / "checkpoints" / ("stage-" + sid + ".json")
        if stage_ptr.is_file() and not stage_ptr.is_symlink():
            pointer, manifest, _ = _load_verified_pointer(
                run_dir, plan.identity, "stage-" + sid + ".json", stage_id=sid, scope="training_step")
            ck_step = manifest["step"]
            require(stage_base <= ck_step <= target, "in-stage checkpoint step out of bounds")
            expected_tokens = sum(step_tokens[str(i)] for i in range(1, ck_step + 1))
            require(manifest["supervised_tokens"] == expected_tokens, "in-stage checkpoint token mismatch")
            sampler = manifest["components"].get("sampler") or {}
            require(sampler.get("updates") == list(range(1, ck_step + 1)) and
                    sampler.get("tokens_per_step") == [step_tokens[str(i)] for i in range(1, ck_step + 1)],
                    "checkpoint sampler ledger mismatch")
            if ck_step < target:
                start_step = ck_step

        faults = _load_test_faults(run_dir)
        if faults.get("half_write_on_stage") == sid:
            staging = run_dir / "checkpoints" / (".staging-%s-half-%s" % (sid, uuid.uuid4().hex[:10]))
            staging.mkdir(parents=False, exist_ok=False)
            (staging / "manifest.json").write_bytes(b'{"plan_id":"truncated')
            (staging / "partial.bin").write_bytes(b"partial")

        if faults.get("block_stage") == sid:
            _atomic_write_json(run_dir / ("blocked-%s-gen-%d.json" % (sid, generation)), {
                "stage_id": sid, "generation": generation, "pid": os.getpid(), "step": start_step,
            })
            deadline = time.monotonic() + 300.0
            while True:
                check()
                cur_faults = _load_test_faults(run_dir)
                released = (run_dir / ("release-" + sid)).exists() or cur_faults.get("block_stage") != sid
                if released:
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError("block_stage never released")
                time.sleep(0.05)
            faults = _load_test_faults(run_dir)

        tokens_total = sum(step_tokens[str(i)] for i in range(1, start_step + 1))
        seg_updates, seg_tokens = [], []
        for n in range(start_step + 1, target + 1):
            check()
            tok_n = step_tokens[str(n)]
            tokens_total += tok_n
            seg_updates.append(n)
            seg_tokens.append(tok_n)
            _append_jsonl(run_dir / "updates.jsonl", {
                "step": n, "tokens": tok_n, "generation": generation, "stage_id": sid,
            })
            _publish_run_checkpoint(
                run_dir, plan, submission, scope="training_step", stage_id=sid, step=n,
                supervised_tokens=tokens_total, extra_components={
                    "base_digest": base_digest, "data_digest": data_digest,
                    "adapter_version": version, "device": "cpu", "role": "DEV_SELECTION",
                    "sampler": {
                        "updates": list(range(1, n + 1)),
                        "tokens_per_step": [step_tokens[str(i)] for i in range(1, n + 1)],
                    },
                    "backend": {"in_stage": sid},
                })

            faults = _load_test_faults(run_dir)
            kstage, kstep, kafter = faults.get("kill_stage"), faults.get("kill_step"), faults.get("kill_after_step")
            hit_after = (type(kafter) is int and kafter == n) or (
                type(kafter) is dict and str(kafter.get(sid, "")) == str(n))
            if (kstage == sid and (kstep is None or kstep == n)) or hit_after:
                partial = run_dir / "stages" / ("uncommitted-%s-gen-%d-step-%d.partial" % (sid, generation, n))
                partial.parent.mkdir(parents=True, exist_ok=True)
                partial.write_bytes(b'{"incomplete":')
                # Leave an unpublished staging checkpoint sibling behind as well.
                stg = run_dir / "checkpoints" / (".staging-killed-%s-%d-%s" % (sid, n, uuid.uuid4().hex[:8]))
                stg.mkdir(parents=True, exist_ok=False)
                (stg / "manifest.json").write_bytes(b'{"truncated":')
                _crash_process(137)

        check()
        report = EvaluationReport(
            plan.namespace, "DEV_SELECTION", digest({"test_protocol": 1}), base_digest,
            data_digest, digest({"stage": sid, "step": target, "tokens": tokens_total, "updates": seg_updates}))
        evidence = {
            "stage_id": sid, "start_step": start_step, "step": target, "updates": seg_updates,
            "tokens_per_step": seg_tokens, "stage_tokens": sum(seg_tokens),
            "supervised_tokens": tokens_total, "resumed_from_step": start_step if start_step != stage_base else None,
        }
        return StageResult({"report": Value(report)}, evidence)

    completed = {s["stage_id"]: s["receipt"] for s in store.run(run_id)["stages"]}
    verify_completed, restore = _stage_skip_callbacks(store, run_dir, plan)
    run_graph(ctx["recipe"], plan, ctx["inputs"], {_TEST_CAP: handler},
              check=check, persist=persist, completed=completed,
              verify_completed=verify_completed, restore=restore,
              expected_plan_id=plan.identity)
    return order


# ----- Native engineering fixture runtime (run_graph + train_cpu native checkpoints) -----

def _run_fixture_graph(service, store, run_dir, plan, submission, run_id, owner, generation,
                       check, active):
    import torch
    from peft import PeftModel
    from .fixture import _render
    from ..data.generation import GenerationRequest, TransformersAdapter, teacher_responses
    from ..data.inventory import fit_prompts, match_supervision
    from ..evaluation.directional import score, teacher_qualification, compare
    from ..adapters.training import TrainingSpec, train_cpu, reload_cpu, _files, verify_checkpoint as native_verify
    from ..models.inspector import model_file_snapshot

    binding = submission["binding"]
    torch.set_num_threads(1)
    ctx = _fixture_context(service, submission["project_id"], template_id=binding["template_id"],
                           version=binding.get("version"), overrides=binding.get("overrides"),
                           selection_id=binding.get("selection_id"), materialize=True)
    require(ctx["plan"].identity == plan.identity, "fixture worker plan rebuild mismatch")
    snap_now = model_file_snapshot(ctx["materialized_model_dir"])
    require(snap_now.get("content_digest") == binding["model_content_digest"],
            "materialized fixture student bytes changed since preflight")

    controls, route, tok, tr, sr, selected = (
        ctx["controls"], ctx["route"], ctx["tok"], ctx["tr"], ctx["sr"], ctx["selected"])
    student_base = ctx["student_base"]
    root = Path(run_dir)
    version_map = loads(plan.adapter_versions_json)

    def fresh_base():
        m = student_base()
        require(_fixture_model_digest(m) == sr.content_digest, "student content drift")
        return m

    def loaded(value):
        if isinstance(value.record, ModelRef):
            require(_fixture_model_digest(value.payload) == value.record.content_digest, "loaded model identity changed")
            return value.payload, value.record
        t = value.payload["training"]
        export = Path(t["export"]).resolve()
        require(export.is_relative_to(root.resolve()) and export.is_dir(), "export outside run root")
        require(digest(_files(export)) == value.record.artifact_digest, "export content changed")
        model = PeftModel.from_pretrained(fresh_base(), str(export), is_trainable=False, local_files_only=True).eval()
        return model, ModelRef("fixture-adapter", value.record.artifact_digest, sr.tokenizer_digest, "student")

    def score_handler(stage, v, p):
        model, ref = loaded(v["model"])
        dev = v["data"].payload
        protocol = v["protocol"].record
        adapter = TransformersAdapter(model, tok, ref, route(ref))
        outputs = [adapter.generate(GenerationRequest(ref, route(ref), r["id"], _render(r), p["max_new_tokens"]))
                   for r in dev.rows]
        by = {r["id"]: r for r in dev.rows}
        labels = {o["id"]: "CLEAR" if o["status"] == "COMPLETE" and o["text"].strip() == by[o["id"]]["target"] else "SEVERE"
                  for o in outputs}
        value = score(dev.manifest, dev.rows, dev.source_digest, protocol, ref.content_digest, outputs,
                      route_digest=route(ref), controls={"max_new_tokens": p["max_new_tokens"], "do_sample": False},
                      severe_labels=labels)
        return StageResult({"report": Value(value.receipt, value)}, {"receipt": value.receipt, "report": value.report})

    def qualify_handler(stage, v, p):
        q, report = teacher_qualification(v["teacher"].payload, v["baseline"].payload, v["selection"].record,
                                          min_margin=1, completion_floor=1, severe_ceiling=0)
        return StageResult({"qualification": Value(q)}, {"receipt": q, "report": report})

    def generation_handler(stage, v, p):
        model, ref = loaded(v["teacher"])
        adapter = TransformersAdapter(model, tok, ref, route(ref))
        generated, raw = teacher_responses(fit_prompts(v["fit"].payload), ref, v["qualification"].record, selected,
                                           teacher_route_digest=route(ref), student_route_digest=route(sr),
                                           infer=adapter.generate, render_prompt=_render, max_new_tokens=p["max_new_tokens"])
        return StageResult({"raw": Value(generated, raw)}, {"receipt": generated, "rows": raw})

    def match_handler(stage, v, p):
        m = match_supervision(v["fit"].payload, v["raw"].record, v["raw"].payload, v["protocol"].record, sr, controls)
        require(m["state"] == "MATCHED_PLAN", "fixture matched data missing")
        return StageResult({"reference": Value(m["reference"].manifest, m["reference"]),
                            "teacher": Value(m["teacher"].manifest, m["teacher"]),
                            "budget": Value(m["budget"])},
                           {"state": m["state"], "report": m["report"], "budget": m["budget"]})

    def _publish_native_chunk_ckpt(stage_id, res, spec):
        native_ckpt = Path(res["checkpoint"])
        _native_checkpoint_verify(native_ckpt, expected_step=res["step"],
                                  expected_tokens=res["actual_tokens"], expected_spec=spec.identity)
        comp = _checkpoint_components(
            step=res["step"], base_digest=sr.content_digest, data_digest=spec.data.manifest.manifest_digest,
            adapter_version=version_map["training.lora_sft"], device_label="cpu", role="FIT")
        extra = {"base_digest": sr.content_digest, "data_digest": spec.data.manifest.manifest_digest,
                 "adapter_version": version_map["training.lora_sft"], "device": "cpu", "role": "FIT",
                 "backend": {
                     "native_checkpoint_dir": str(native_ckpt.resolve()),
                     "native_step": res["step"], "native_tokens": res["actual_tokens"],
                     "spec_identity": spec.identity, "native_marker_digest": digest(
                         {"checkpoint_digest": res["checkpoint_digest"]}),
                 }}
        rel, manifest = _publish_run_checkpoint(
            root, plan, submission, scope="training_step", stage_id=stage_id, step=res["step"],
            supervised_tokens=res["actual_tokens"], extra_components=extra)
        return rel, manifest

    def training_handler(stage, v, p):
        active["stage"] = stage
        require(all(p[k] == controls[k] for k in p), "native matched controls drift")
        data = v["data"].payload
        arm = "reference" if data.manifest.view == "FIT_MATCHED_REFERENCE" else "teacher"
        spec = TrainingSpec(v["student"].record, v["budget"].record, data, arm,
                            canonical(controls).decode(), ("q_proj", "v_proj"), 32)
        max_steps = controls["max_steps"]
        chunk = max(1, max_steps // 2)
        boundaries = sorted(set(list(range(chunk, max_steps, chunk)) + [max_steps]))

        cur_start = 0
        resume_native_dir = None
        stage_ptr = root / "checkpoints" / ("stage-" + stage + ".json")
        if stage_ptr.is_file() and not stage_ptr.is_symlink():
            _, manifest, ckpt_dir = _load_verified_pointer(
                root, plan.identity, "stage-" + stage + ".json", stage_id=stage, scope="training_step")
            backend = manifest["components"].get("backend") or {}
            native_dir = Path(backend.get("native_checkpoint_dir") or "")
            if 0 < manifest["step"] < max_steps and backend.get("native_checkpoint_dir"):
                nd = native_dir.resolve()
                require(nd.is_relative_to(root.resolve()), "native checkpoint outside run dir")
                _native_checkpoint_verify(nd, expected_step=manifest["step"],
                                          expected_tokens=manifest["supervised_tokens"],
                                          expected_spec=spec.identity)
                cur_start = manifest["step"]
                resume_native_dir = nd

        out = root / "attempts" / str(generation) / stage
        initial_start = cur_start
        if cur_start > 0 and resume_native_dir is not None:
            cdest = out / ("checkpoint-%d" % cur_start)
            cdest.mkdir(parents=True, exist_ok=False)
            for src_file in resume_native_dir.rglob("*"):
                if src_file.is_file():
                    target_file = cdest / src_file.relative_to(resume_native_dir)
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src_file, target_file)
            native_verify(str(cdest), spec, cur_start)

        chunks = []
        for target_step in [b for b in boundaries if b > cur_start]:
            is_final = target_step == max_steps
            seg_start = cur_start
            check()
            res = train_cpu(spec, fresh_base(), tok, out, render_prompt=_render,
                            stop_at=None if is_final else target_step,
                            resume_step=None if seg_start == 0 else seg_start)
            require(res["updates"] == list(range(seg_start + 1, target_step + 1)), "train_cpu update sequence mismatch")
            chunks.append(res)
            _publish_native_chunk_ckpt(stage, res, spec)
            cur_start = target_step

        final = chunks[-1]
        artifact = ModelArtifact(sr.content_digest, final["artifact_digest"], sr.tokenizer_digest)
        all_updates = [u for c in chunks for u in c["updates"]]
        rel_ck, manifest = _load_latest_rel_manifest(root, plan.identity)
        evidence = {
            "stage_id": stage, "start_step": initial_start, "step": final["step"],
            "updates": all_updates, "supervised_tokens": final["actual_tokens"],
            "actual_tokens": final["actual_tokens"], "stage_tokens": None,
            "checkpoint": rel_ck, "checkpoint_digest": digest(manifest),
            "native_checkpoint": str(Path(final["checkpoint"]).resolve()),
            "native_step": final["step"], "native_tokens": final["actual_tokens"],
            "spec_identity": spec.identity,
            "chunks": [_jsonable(c) for c in chunks],
            "export": final["export"], "artifact_digest": final["artifact_digest"],
        }
        return StageResult({"model": Value(artifact, {"training": final, "spec": spec}),
                            "receipt": Value(final["training_receipt"], final["actual_controls"])}, evidence)

    def compare_handler(stage, v, p):
        c, report = compare(v["base"].payload, v["teacher"].payload, v["reference"].payload, v["candidate"].payload,
                            v["reference_training"].record, v["candidate_training"].record, v["budget"].record,
                            controls, reference_actual_controls=v["reference_training"].payload,
                            candidate_actual_controls=v["candidate_training"].payload)
        return StageResult({"report": Value(c, report)}, {"receipt": c, "report": report})

    def export_handler(stage, v, p):
        require(v["comparison"].record.comparable, "fixture comparison budget mismatch")
        t = v["model"].payload["training"]
        ex, report = reload_cpu(v["model"].payload["spec"], fresh_base(), tok, t["export"], "fit_src", t["artifact_digest"])
        return StageResult({"artifact": v["model"], "receipt": Value(ex)},
                           {"receipt": ex, "report": report, "scientific_adoption": "NOT_DETERMINED",
                            "namespace": "engineering_fixture"})

    raw_handlers = {
        "evaluation.generate_score": score_handler, "evaluation.teacher_qualification": qualify_handler,
        "generation.teacher_response": generation_handler, "data.match_supervision": match_handler,
        "training.lora_sft": training_handler, "evaluation.compare": compare_handler,
        "model.export_reload": export_handler,
    }

    def tracked(handler):
        def invoke(sid, values, params):
            active["stage"] = sid
            check()
            return handler(sid, values, params)
        return invoke

    handlers = {k: tracked(h) for k, h in raw_handlers.items()}
    persist = _make_run_persist(
        store, root, plan, submission, run_id, owner, generation, check,
        base_digest=sr.content_digest,
        data_digest=ctx["inputs"]["fit"].record.manifest_digest if "fit" in ctx["inputs"] else sr.content_digest,
        adapter_version=version_map["training.lora_sft"], role="FIT")
    completed = {s["stage_id"]: s["receipt"] for s in store.run(run_id)["stages"]}
    verify_completed, restore = _stage_skip_callbacks(store, root, plan)
    run_graph(ctx["recipe"], plan, ctx["inputs"], handlers, check=check, persist=persist,
              completed=completed, verify_completed=verify_completed, restore=restore,
              expected_plan_id=plan.identity)
    return list(ctx["stage_order"])


def _load_latest_rel_manifest(run_dir, plan_id):
    _, manifest, ckpt_dir = _load_verified_pointer(run_dir, plan_id, "latest.json")
    return Path(ckpt_dir).relative_to(Path(run_dir)).as_posix(), manifest


# ----- DF13 native matched-arm runtime (train_cuda entrypoint per verified arm stage) -----

def _run_df13_arms(service, store, run_dir, plan, submission, run_id, owner, generation,
                   check, active):
    from . import df13_cuda
    from .df13_arms import render_prompt
    from ..adapters.training import _files

    binding = submission["binding"]
    ctx = _df13_context_from_kwargs(service, submission["project_id"], binding["build_kwargs"],
                                    max_new_tokens=binding.get("max_new_tokens", 4))
    require(ctx["plan"].identity == plan.identity and ctx["built"]["plan_id"] == binding["df13_plan_id"],
            "DF13 worker plan rebuild mismatch")
    import torch
    built = ctx["built"]
    root = Path(run_dir)
    stage_order = list(submission["stage_order"])
    adapter_version = loads(plan.adapter_versions_json)["training.lora_sft"]
    fit_md = built["pilot"]["manifest_digests"]["FIT"]

    for sid, arm in (("reference_sft", "reference"), ("teacher_sft", "teacher")):
        active["stage"] = sid
        check()
        spec = built["specs"][arm]
        sr_input = digest({"plan": plan.identity, "stage": sid, "arm": arm,
                           "spec": spec.identity, "manifest": spec.data.manifest.manifest_digest})
        current = store.run(run_id)
        existing = next((s for s in current["stages"] if s["stage_id"] == sid), None)
        if existing is not None:
            receipt_entry = existing["receipt"]
            require(receipt_entry.get("input_digest") == sr_input and
                    _verify_stage_entry(root, plan.identity, sid, receipt_entry),
                    "committed DF13 arm stage artifact failed verification")
            export_dir = Path(receipt_entry["evidence"]["export"]).resolve()
            require(export_dir.is_relative_to(root.resolve()) and
                    digest(_files(export_dir)) == receipt_entry["evidence"]["artifact_digest"],
                    "completed DF13 arm export bytes changed")
            continue

        stage_out = root / "attempts" / str(generation) / sid
        require(not stage_out.exists(), "DF13 arm attempt output already exists")
        base = df13_cuda.load_base_cuda(ctx["build_kwargs"]["student_dir"], ctx["dtype"])
        try:
            result = df13_cuda.train_cuda(spec, base, built["tokenizer"], str(stage_out))
        finally:
            del base
            torch.cuda.empty_cache()
        check()

        eval_base = df13_cuda.load_base_cuda(ctx["build_kwargs"]["student_dir"], ctx["dtype"])
        try:
            export_receipt, reload_evidence = df13_cuda.reload_cuda(
                spec, eval_base, built["tokenizer"], result["export"], result["artifact_digest"],
                render_prompt(built["arm_rows"][arm][0]))
        finally:
            del eval_base
            torch.cuda.empty_cache()

        committed_now = store.run(run_id)["stages"]
        upstream = [s["receipt"]["receipt_digest"] for s in committed_now]
        artifact = ModelArtifact(built["student"].content_digest, result["artifact_digest"],
                                 built["student"].tokenizer_digest)
        outputs = {
            "model": Value(artifact, {"export": result["export"], "artifact_digest": result["artifact_digest"]}),
            "receipt": Value(result["training_receipt"], result["actual_controls"]),
        }
        sr_result = StageResult(outputs, {            "stage_id": sid, "arm": arm, "step": result["step"], "supervised_tokens": result["actual_tokens"],
            "updates": result["updates"], "artifact_digest": result["artifact_digest"], "export": result["export"],
            "native_checkpoint": result["checkpoint"], "native_step": result["step"],
            "native_tokens": result["actual_tokens"], "spec_identity": spec.identity,
            "checkpoint_digest": result["checkpoint_digest"],
            "export_receipt": _jsonable(export_receipt), "reload_digest": digest(reload_evidence),
            "scientific_adoption": "NOT_DETERMINED",
        })
        identities = {k: record_identity(v.record) for k, v in sr_result.outputs.items()}
        _commit_stage(store, root, plan, run_id, owner, generation, sid, sr_input, adapter_version,
                      upstream, identities, sr_result)
        _publish_after_stage_commit(root, plan, submission, sr_result.evidence,
                                    base_digest=built["student"].content_digest, data_digest=fit_md,
                                    adapter_version=adapter_version, role="FIT")
    return stage_order


# ----- Real Popen worker supervisor -----

def _worker_package_root():
    """Return the directory containing the xmodel_ext package, independent of cwd.

    service.py lives at <package_root>/xmodel_ext/workflow/service.py, so the package
    import root is three levels up from this file (not two, which yields .../xmodel_ext).
    """
    here = Path(__file__).resolve()
    candidate = here.parents[2]
    require((candidate / "xmodel_ext" / "__init__.py").is_file(),
            "cannot locate xmodel_ext package root for worker subprocess")
    return candidate


def _worker_subprocess_env():
    """Build child environment with absolute package root and absolute PYTHONPATH entries.

    Resolves inherited relative PYTHONPATH entries against the PARENT cwd before the
    child changes cwd to its state root, and always puts this checkout's package root first.
    """
    env = dict(os.environ)
    pkg_root = _worker_package_root()
    dirs = [pkg_root]
    parent_cwd = Path(os.getcwd()).resolve()
    for raw in env.get("PYTHONPATH", "").split(os.pathsep):
        if not raw:
            continue
        p = Path(raw)
        if not p.is_absolute():
            p = parent_cwd / p
        try:
            rp = p.resolve()
        except OSError:
            rp = p.absolute()
        if rp.is_dir() and rp not in dirs:
            dirs.append(rp)
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in dirs)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    return env


def _safe_terminate(proc):
    try:
        proc.terminate()
    except OSError:
        pass


def _safe_kill(proc):
    try:
        proc.kill()
    except OSError:
        pass


def _transition_released_run(store, run_id, from_state, to_state, detail, event_detail, *, extra_where=""):
    with store._tx() as db:
        cur = db.execute(
            "UPDATE runs SET state=?, detail=? WHERE id=? AND state=? AND owner IS NULL " + extra_where,
            (to_state, detail, run_id, from_state))
        if cur.rowcount == 1:
            store._event(db, run_id, to_state, event_detail)
            return True
    return False


class RunSupervisor:
    """Real subprocess (Popen) worker supervisor for single-resource serial execution.

    - Never runs a shell command or caller-supplied argv: argv is fixed module invocation.
    - Maintains SQLite lease heartbeats in parent around child lifetime and in child
      around run_graph/native execution; never preempts RUNNING/RECOVERY_REQUIRED owners.
    - Records every observed child exit code via StateStore.record_worker_exit.
      Only exit_code==0 with a server-verified native terminal becomes COMPLETE;
      exit 0 without verified terminal becomes INTERRUPTED. After owner/lease release,
      cancel_requested runs are acknowledged CANCELLED and verified stage-failure
      evidence is reconciled to FAILED (all events appended, never deleted).
    """

    def __init__(self, service, *, lease_ttl=60, poll_interval=0.05, idle_interval=0.1, terminate_grace=2.0):
        self.service = service
        self.store = service.store
        self.root = Path(service.root)
        self.lease_ttl = lease_ttl
        self.poll_interval = poll_interval
        self.idle_interval = idle_interval
        self.terminate_grace = terminate_grace
        self.owner = uuid.uuid4().hex
        self._stop = threading.Event()
        self._thread = None
        self._start_lock = threading.Lock()
        self._active_lock = threading.Lock()
        self._active = {}
        self.last_error = None
        self.exit_codes = {}

    def _light_state(self, run_id):
        with self.store._db() as db:
            r = db.execute("SELECT state, cancel_requested, owner, generation FROM runs WHERE id=?",
                           (run_id,)).fetchone()
            return tuple(r) if r is not None else None

    def _read_cancel(self, run_id):
        with self.store._db() as db:
            r = db.execute("SELECT cancel_requested FROM runs WHERE id=?", (run_id,)).fetchone()
            return bool(r[0]) if r is not None else False

    def _spawn(self, run_id, owner, generation, plan_id, project_id, lease_ttl):
        run_dir = _run_dir_for(self.service, run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        spec_body = {
            "version": RUN_SERVICE_VERSION, "root": str(self.root.resolve()),
            "approved_roots": [str(p) for p in self.service.approved_roots],
            "run_id": run_id, "plan_id": plan_id, "project_id": project_id,
            "owner": owner, "generation": int(generation), "lease_ttl": int(lease_ttl),
        }
        spec_path = run_dir / ("worker-spec-%d.json" % generation)
        _atomic_write_json(spec_path, spec_body)

        env = _worker_subprocess_env()

        argv = [sys.executable, "-m", "xmodel_ext.workflow.service", "--run-worker", str(spec_path)]
        log_out = open(run_dir / ("worker-%d.stdout.log" % generation), "ab", buffering=0)
        log_err = open(run_dir / ("worker-%d.stderr.log" % generation), "ab", buffering=0)
        try:
            proc = subprocess.Popen(
                argv, shell=False, stdin=subprocess.DEVNULL, stdout=log_out, stderr=log_err,
                env=env, cwd=str(self.root), close_fds=True,
                start_new_session=(os.name != "nt"),
                creationflags=(getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0))
        finally:
            log_out.close()
            log_err.close()

        with self._active_lock:
            self._active[run_id] = {"proc": proc, "owner": owner, "generation": generation}
        try:
            _atomic_write_json(run_dir / "worker-process.json", {
                "run_id": run_id, "owner": owner, "generation": generation,
                "pid": proc.pid, "started_at": time.time(),
            })
        except Exception:
            pass
        return proc

    def supervise_run(self, run_id, *, expected_plan_id=None, owner=None, lease_ttl=60, timeout=None):
        lease_owner = owner or uuid.uuid4().hex
        self.store.claim(run_id, lease_owner, ttl=lease_ttl, expected_plan_id=expected_plan_id)
        row = self.store.run(run_id)
        final = self._supervise_claimed(row, lease_ttl=lease_ttl, timeout=timeout)
        return _run_view(self.service, final["id"])

    def supervise_next(self, *, owner=None, lease_ttl=60, timeout=None):
        lease_owner = owner or uuid.uuid4().hex
        claimed = self.store.claim_next(lease_owner, ttl=lease_ttl)
        if claimed is None:
            return None
        final = self._supervise_claimed(claimed, lease_ttl=lease_ttl, timeout=timeout)
        return _run_view(self.service, final["id"])

    def _supervise_claimed(self, row, *, lease_ttl, timeout=None):
        run_id, owner, generation, plan_id = row["id"], row["owner"], int(row["generation"]), row["plan_id"]
        run_dir = _run_dir_for(self.service, run_id)
        is_dag = self.store.dag_run(run_id, required=False) is not None
        lease_ttl = int(lease_ttl)
        try:
            sub = _read_canonical_json(run_dir / "submission.json", max_bytes=4 * 1024 * 1024, inside=run_dir)
            stage_order = sub.get("stage_order") if isinstance(sub.get("stage_order"), list) else []
        except Exception:
            stage_order = []

        try:
            proc = self._spawn(run_id, owner, generation, plan_id, row.get("project_id") or
                               self._plan_project_id(plan_id), lease_ttl)
        except Exception as exc:
            try:
                self.store.finish(run_id, owner, generation, "INTERRUPTED",
                                  "worker spawn failed: " + type(exc).__name__)
            except Exception:
                pass
            raise

        try:
            try:
                with self.store.maintain_lease(
                        run_id, owner, generation, ttl=lease_ttl,
                        interval=min(max(lease_ttl / 8.0, 0.05), 5.0)) as lease:
                    deadline = time.monotonic() + timeout if timeout is not None else None
                    term_at = None
                    while True:
                        rc = proc.poll()
                        if rc is not None:
                            break
                        st = self._light_state(run_id)
                        cancel_flag = bool(st[1]) if st is not None else False
                        settled_by_worker = bool(
                            is_dag and st is not None and
                            st[0] in ("COMPLETE", "FAILED", "CANCELLED", "PAUSED", "WAITING_EXTERNAL"))
                        if settled_by_worker:
                            # 06A worker already committed terminal/parked state and released
                            # runs lease itself; do not misclassify its exit as stale preemption.
                            stale = False
                        else:
                            stale = (st is None or st[0] != "RUNNING" or st[2] != owner or
                                     st[3] != generation or lease.lost is not None)
                        timed_out = deadline is not None and time.monotonic() > deadline
                        pause_flag = self.store.dag_pause_requested(run_id) if is_dag else False
                        if settled_by_worker:
                            should_stop = timed_out or self._stop.is_set()
                        else:
                            should_stop = cancel_flag or stale or timed_out or self._stop.is_set() or pause_flag
                        if should_stop and term_at is None:
                            term_at = time.monotonic()
                            if stale:
                                _safe_kill(proc)
                            else:
                                _safe_terminate(proc)
                        elif term_at is not None and time.monotonic() - term_at > self.terminate_grace:
                            _safe_kill(proc)
                        if term_at is not None and time.monotonic() - term_at > max(self.terminate_grace * 5, 15.0) \
                                and proc.poll() is None:
                            _safe_kill(proc)
                        time.sleep(self.poll_interval)
            except Exception as exc:
                self.last_error = type(exc).__name__ + ": " + str(exc)[:200]
        finally:
            if proc.poll() is None:
                _safe_kill(proc)
            try:
                proc.wait(timeout=20)
            except Exception:
                pass
            with self._active_lock:
                cur = self._active.get(run_id)
                if cur is not None and cur["proc"] is proc:
                    self._active.pop(run_id, None)

        exit_code = proc.returncode
        if type(exit_code) is not int:
            exit_code = -1
        self.exit_codes[run_id] = exit_code

        cancel_now = self._read_cancel(run_id)
        nt_candidate = None
        if not cancel_now:
            nt_path = run_dir / ("native-terminal-receipt-%d.json" % generation)
            if nt_path.is_file() and not nt_path.is_symlink():
                try:
                    nt_candidate = _read_canonical_json(nt_path, max_bytes=4 * 1024 * 1024, inside=run_dir)
                except Exception:
                    nt_candidate = None
        verifier = _make_terminal_verifier(self.store, run_dir, plan_id, run_id, owner, generation, stage_order)
        if is_dag:
            try:
                self.store.prepare_dag_worker_exit(run_id, owner, generation, cancelled=cancel_now)
            except Exception:
                pass
        try:
            exited = self.store.record_worker_exit(
                run_id, owner, generation, exit_code, native_terminal=nt_candidate,
                verify_artifact=verifier, expected_plan_id=plan_id)
        except StateConflict:
            exited = self.store.run(run_id)
            allowed = ("COMPLETE", "FAILED", "CANCELLED", "INTERRUPTED")
            if is_dag:
                allowed = allowed + ("WAITING_EXTERNAL", "PAUSED", "QUEUED")
            if exited["state"] not in allowed:
                raise

        if exited["state"] == "INTERRUPTED":
            if self._read_cancel(run_id):
                detail = "cancel acknowledged after worker exit"
                if is_dag:
                    self.store.cancel_remaining_dag_tasks_for_exit(run_id)
                _transition_released_run(
                    self.store, run_id, "INTERRUPTED", "CANCELLED", detail,
                    {"detail": detail, "exit_code": exit_code, "worker_exit_recorded": True},
                    extra_where="AND cancel_requested=1")
            else:
                ff = None
                ff_path = run_dir / ("worker-failure-%d.json" % generation)
                if ff_path.is_file() and not ff_path.is_symlink():
                    try:
                        ff = _read_canonical_json(ff_path, max_bytes=65536, inside=run_dir)
                    except Exception:
                        ff = None
                if isinstance(ff, dict) and ff.get("run_id") == run_id and ff.get("plan_id") == plan_id and \
                        ff.get("generation") == generation and isinstance(ff.get("error_type"), str):
                    full_now = self.store.run(run_id)
                    has_failed_event = any(
                        e["kind"] == "STAGE_FAILED" and
                        isinstance(e["detail"].get("evidence"), dict) and
                        e["detail"]["evidence"].get("generation") == generation
                        for e in full_now["events"])
                    if has_failed_event:
                        detail = "stage failed (%s) and worker exited with code %s" % (ff["error_type"], exit_code)
                        if is_dag:
                            self.store.mark_remaining_tasks_blocked_for_failed_exit(run_id)
                        _transition_released_run(
                            self.store, run_id, "INTERRUPTED", "FAILED", detail,
                            {"detail": detail, "exit_code": exit_code, "stage_id": ff.get("stage_id"),
                             "worker_exit_recorded": True})

        if is_dag:
            try:
                self.store.reconcile_dag_after_exit(run_id, generation=generation)
            except Exception:
                pass

        try:
            (run_dir / "worker-process.json").unlink()
        except OSError:
            pass
        return self.store.run(run_id)

    def _plan_project_id(self, plan_id):
        with self.store._db() as db:
            r = db.execute("SELECT project_id FROM plans WHERE id=?", (plan_id,)).fetchone()
        return r[0] if r is not None else ""

    def _run_loop(self):
        while not self._stop.is_set():
            try:
                self.store.reconcile()
                claimed = self.store.claim_next(uuid.uuid4().hex, ttl=self.lease_ttl)
                if claimed is None:
                    self._stop.wait(self.idle_interval)
                    continue
                self._supervise_claimed(claimed, lease_ttl=self.lease_ttl)
            except Exception as exc:
                self.last_error = type(exc).__name__ + ": " + str(exc)[:240]
                self._stop.wait(self.idle_interval)

    def start(self):
        with self._start_lock:
            if self._thread is not None and self._thread.is_alive():
                return self
            require(not self._stop.is_set(), "supervisor has been stopped; create a fresh supervisor")
            self._thread = threading.Thread(target=self._run_loop, name="r45-run-supervisor", daemon=True)
            self._thread.start()
        return self

    def stop(self, timeout=20.0):
        self._stop.set()
        with self._active_lock:
            active_ids = list(self._active.keys())
        for rid in active_ids:
            try:
                self.store.request_cancel(rid)
            except Exception:
                pass
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=max(0.1, float(timeout)))
            if t.is_alive():
                with self._active_lock:
                    procs = [v["proc"] for v in self._active.values()]
                for p in procs:
                    _safe_kill(p)
                t.join(timeout=5.0)
        return not (self._thread is not None and self._thread.is_alive())

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()


def _shared_run_supervisor(service):
    with _SUPERVISOR_INIT_LOCK:
        sup = service.__dict__.get("_r45_run_supervisor")
        if sup is None or sup._stop.is_set():
            sup = RunSupervisor(service)
            service.__dict__["_r45_run_supervisor"] = sup
        return sup


def _set_dag_test_faults(service, run_id, faults):
    from ..contracts import canonical as _canonical
    require(type(faults) is dict and set(faults) <= _DAG_FAULT_KEYS, "unsupported DAG fault keys")
    require(service.store.dag_run(run_id, required=False) is not None,
            "fault injection can only target plan_dag runs")
    clean = _jsonable(faults)
    _canonical(clean)
    for k in ("kill_task", "kill_after_task", "kill_before_commit", "half_write_task"):
        if k in clean and clean[k] is not None:
            require(isinstance(clean[k], str) and bool(clean[k]), "fault task id must be string")
    for k in ("exit_zero_without_terminal",):
        if k in clean:
            require(type(clean[k]) is bool, k + " must be boolean")
    _atomic_write_json(_run_dir_for(service, run_id) / "dag-faults.json", clean)
    return clean


def _load_dag_faults(run_dir):
    p = Path(run_dir) / "dag-faults.json"
    if not p.is_file() or p.is_symlink():
        return {}
    try:
        obj = _read_canonical_json(p, max_bytes=65536, inside=run_dir)
        if isinstance(obj, dict) and set(obj) <= _DAG_FAULT_KEYS:
            return obj
    except Exception:
        pass
    return {}


def _run_plan_dag_worker(service, store, run_dir, plan, sub, run_id, owner, generation,
                         lease_ttl, lease, active):
    """Child-process runtime for kind='plan_dag' using engine.run_dag_graph + 07B CPU leases."""
    from .engine import default_cpu_engineering_handlers, run_dag_graph
    dr = store.dag_run(run_id)
    require(dr is not None and dr["plan_digest"] == sub.get("plan_digest"),
            "dag run metadata mismatch")
    graph = dr["graph"]
    facts = dr.get("facts") or {}
    binding = sub.get("binding") or {}
    handler_bindings = binding.get("handler_bindings") or {}

    def check():
        if lease.lost is not None:
            raise StateConflict("run lease heartbeat lost")

    def fault_hook(hook_stage, info):
        faults = _load_dag_faults(run_dir)
        if not faults:
            return
        tid = info.get("task_id")
        if hook_stage == "in_handler":
            if faults.get("half_write_task") == tid:
                stg = Path(run_dir) / "staging"
                stg.mkdir(parents=True, exist_ok=True)
                (stg / ("partial-%s-%s.json" % (tid, uuid.uuid4().hex[:8]))).write_bytes(
                    b'{"partial_artifact":')
            if faults.get("kill_task") == tid:
                stg = Path(run_dir) / "staging"
                stg.mkdir(parents=True, exist_ok=True)
                (stg / ("killed-%s-%d.json" % (tid, info.get("attempt") or 0))).write_bytes(
                    b'{"uncommitted_attempt":')
                _crash_process(137)
        elif hook_stage == "before_commit" and faults.get("kill_before_commit") == tid:
            _crash_process(137)
        elif hook_stage == "after_commit" and faults.get("kill_after_task") == tid:
            _crash_process(137)

    handlers=dict(default_cpu_engineering_handlers())
    if binding.get("execution_mode")=="native_hf" or dr.get("execution_mode")=="native_hf":
        # Re-validate allowlist in child worker and rebuild only server-registered
        # native handler callables from server-owned JSON static options. Callables
        # (probe / launch_fn) are never deserialized; absent server probe fails closed.
        clean_hb=_06a_validate_handler_bindings(handler_bindings,execution_mode="native_hf")
        # Registered native handlers are available by capability default; explicit
        # bindings only override per node (the dispatch coverage gate already verified
        # that every required node resolves to one of them).
        native_handlers=_build_native_dag_handlers_for_service(
            service,native_bindings=binding.get("native_bindings") or {},
            launch_fn=getattr(service,"native_launch_fn",None),only_names=None,
            store=store)
        handlers.update(native_handlers)

    out = run_dag_graph(
        graph, store=store, run_id=run_id, owner=owner, generation=generation,
        run_dir=run_dir, handlers=handlers,
        handler_bindings=handler_bindings, facts=facts, expected_plan_id=plan.identity,
        lease_ttl=int(lease_ttl), check=check, fault_hook=fault_hook, active=active)
    # run_dag_graph already committed terminal/park state + cursor + events in SQLite.
    return 0


# ----- Child worker entrypoint (invoked only via Popen argv list; no shell) -----

def _worker_main(argv):
    argv = list(argv)
    if len(argv) != 2 or argv[0] != "--run-worker":
        return 64
    try:
        spec_path = Path(argv[1])
        if not spec_path.is_absolute() or not spec_path.is_file() or spec_path.is_symlink():
            return 64
        spec = _read_canonical_json(spec_path, max_bytes=262144)
    except Exception:
        return 64
    if set(spec) != _WORKER_SPEC_KEYS or spec.get("version") != RUN_SERVICE_VERSION:
        return 64
    run_id, plan_id, project_id = spec.get("run_id"), spec.get("plan_id"), spec.get("project_id")
    owner, generation, lease_ttl = spec.get("owner"), spec.get("generation"), spec.get("lease_ttl")
    if not (isinstance(run_id, str) and len(run_id) == 32 and isinstance(owner, str) and owner and
            type(generation) is int and generation >= 1 and type(lease_ttl) is int and 1 <= lease_ttl <= 3600 and
            isinstance(plan_id, str) and _is_hex64(plan_id) and isinstance(project_id, str) and project_id and
            isinstance(spec.get("approved_roots"), list)):
        return 64
    try:
        root = Path(spec["root"]).resolve()
        run_dir = (root / "runs" / run_id).resolve()
        expected_spec = (run_dir / ("worker-spec-%d.json" % generation)).resolve()
        if spec_path.resolve() != expected_spec or run_dir.parent != (root / "runs").resolve():
            return 64
    except Exception:
        return 64

    store = StateStore(root / "workspace.sqlite3")
    try:
        row = store.run(run_id)
    except Exception:
        return 65
    if row["state"] != "RUNNING" or row["owner"] != owner or row["generation"] != generation or row["plan_id"] != plan_id:
        return 65

    try:
        sub = _read_canonical_json(run_dir / "submission.json", max_bytes=4 * 1024 * 1024, inside=run_dir)
        if digest({k: v for k, v in sub.items() if k != "submission_digest"}) != sub.get("submission_digest"):
            return 66
        if sub.get("run_id") != run_id or sub.get("plan_id") != plan_id or sub.get("project_id") != project_id:
            return 66
        binding = sub["binding"]
        if digest(binding) != sub.get("binding_digest") or binding.get("kind") != sub.get("kind"):
            return 66
        with store._db() as db:
            prow = store._plan_row(db, plan_id)
            if prow["project_id"] != project_id:
                return 66
            plan = RunSpec(**loads(prow["spec_json"]))
        if plan.identity != plan_id:
            return 66
        service = ApplicationService(root, approved_roots=spec["approved_roots"])
        # Server-owned native configuration (probes / credential providers / reviewers)
        # is rebuilt in this worker process; nothing of it comes from spec or submission files.
        _apply_native_service_configurators(service, worker_bootstrap=True)
    except Exception:
        return 66

    if os.name != "nt" and hasattr(signal, "SIGTERM"):
        def _on_sigterm(signum, frame):
            raise _WorkerTerminated()
        signal.signal(signal.SIGTERM, _on_sigterm)

    stage_order = sub.get("stage_order")
    if not isinstance(stage_order, list) or not stage_order:
        return 67
    active = {"stage": None}

    try:
        with store.maintain_lease(
                run_id, owner, generation, ttl=lease_ttl,
                interval=min(max(lease_ttl / 8.0, 0.05), 5.0)) as lease:
            def check():
                if lease.lost is not None:
                    raise StateConflict("lease heartbeat lost")
                if store.cancelled(run_id, owner, generation):
                    raise _WorkerCancelled("cancel requested")

            kind = sub["kind"]
            if kind == "plan_dag":
                return _run_plan_dag_worker(service, store, run_dir, plan, sub, run_id, owner,
                                            generation, lease_ttl, lease, active)
            if kind == "test_worker":
                _run_test_graph(service, store, run_dir, plan, sub, run_id, owner, generation, check, active)
            elif kind == "fixture":
                _run_fixture_graph(service, store, run_dir, plan, sub, run_id, owner, generation, check, active)
            elif kind == "df13":
                _run_df13_arms(service, store, run_dir, plan, sub, run_id, owner, generation, check, active)
            else:
                raise ValueError("unsupported worker runtime kind")

            check()
            faults = _load_test_faults(run_dir) if kind == "test_worker" else {}
            if not faults.get("exit_zero_without_terminal"):
                _write_native_terminal(store, run_dir, plan, run_id, generation, stage_order)
        return 0
    except _WorkerTerminated:
        return 143
    except _WorkerCancelled:
        return 30
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        if sub.get("kind")=="plan_dag":
            # Concurrent external completion/handoff requeue/cancel or newer owner claim
            # must never turn a losing worker into exit(1) with a false worker-failure file.
            try:
                cur=store.run(run_id)
            except Exception:
                cur=None
            if cur is not None and not (cur["state"]=="RUNNING" and cur["owner"]==owner and
                                        cur["generation"]==generation):
                return 0
        try:
            with store._db() as db:
                r = db.execute("SELECT cancel_requested FROM runs WHERE id=?", (run_id,)).fetchone()
            if r is not None and r[0]:
                return 30
        except Exception:
            pass
        stage_id = active.get("stage") if isinstance(active.get("stage"), str) and active.get("stage") else "worker"
        err_type = type(exc).__name__
        detail_txt = str(exc)[:300]
        try:
            store.record_failure(run_id, owner, generation, stage_id, {
                "generation": generation, "error_type": err_type, "detail": detail_txt,
            })
        except Exception:
            pass
        try:
            _atomic_write_json(run_dir / ("worker-failure-%d.json" % generation), {
                "run_id": run_id, "plan_id": plan_id, "generation": generation,
                "stage_id": stage_id, "error_type": err_type, "detail": detail_txt,
            })
        except Exception:
            pass
        return 1


# ----- R4.5 T05B workbench delivery helpers (additive; reuse T03A run receipts and DF13 receipts) -----

_T05B_DIRECTIONS = ("zh-my", "my-zh")
_T05B_ARCHIVE_DB = "run-archives.sqlite3"
_T05B_ARCHIVE_VERSION = "r45-t05b-run-archive-v1"


def _t05b_archive_connect(service):
    db_path = Path(service.root) / _T05B_ARCHIVE_DB
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(db_path, timeout=10, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA busy_timeout=10000")
    db.execute("""CREATE TABLE IF NOT EXISTS run_archives (
        project_id TEXT NOT NULL, run_id TEXT NOT NULL, arm TEXT NOT NULL,
        asset_id TEXT NOT NULL, record_json TEXT NOT NULL, record_digest TEXT NOT NULL,
        created_at REAL NOT NULL, PRIMARY KEY(project_id, run_id, arm))""")
    return db


@contextmanager
def _t05b_archive_tx(service):
    db = _t05b_archive_connect(service)
    try:
        db.execute("BEGIN IMMEDIATE")
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
    finally:
        db.close()


def _t05b_archive_valid(rec):
    if not isinstance(rec, dict) or rec.get("scope") != "RUN_ARTIFACT_ARCHIVE":
        return False
    d = rec.get("archive_receipt_digest")
    if not _is_hex64(d):
        return False
    body = {k: v for k, v in rec.items() if k != "archive_receipt_digest"}
    return digest(body) == d


def _t05b_list_archives(service, project_id, run_id, *, strict=False):
    try:
        db = _t05b_archive_connect(service)
        try:
            rows = db.execute(
                "SELECT record_json, record_digest FROM run_archives WHERE project_id=? AND run_id=? ORDER BY rowid",
                (project_id, run_id)).fetchall()
        finally:
            db.close()
        out = []
        for r in rows:
            rec = loads(r["record_json"])
            if _t05b_archive_valid(rec) and rec.get("archive_receipt_digest") == r["record_digest"] and \
                    rec.get("project_id") == project_id and rec.get("run_id") == run_id:
                out.append(rec)
            elif strict:
                raise StateConflict("stored run archive record integrity check failed")
        return out
    except StateConflict:
        raise
    except Exception:
        if strict:
            raise
        return []


def _t05b_archive_brief(rec):
    return {
        "asset_id": rec.get("asset_id"), "base_asset_id": rec.get("base_asset_id"),
        "arm": rec.get("arm"), "root": rec.get("root"), "path": rec.get("path"),
        "export_path": rec.get("path"), "artifact_digest": rec.get("artifact_digest"),
        "quality_status": rec.get("quality_status"), "training_status": rec.get("training_status"),
        "adoption_status": rec.get("adoption_status"), "adoption_decision": rec.get("adoption_decision"),
        "base_replaced": False, "replaces_base": False, "archive_receipt_digest": rec.get("archive_receipt_digest"),
        "selected_model_qualified": False, "runnable": False,
    }


def _t05b_load_submission(service, run_id):
    row = service.store.run(run_id)
    run_dir = _run_dir_for(service, run_id)
    sub = None
    p = run_dir / "submission.json"
    if p.is_file() and not p.is_symlink():
        candidate = _read_canonical_json(p, max_bytes=4 * 1024 * 1024, inside=run_dir)
        if not isinstance(candidate, dict) or \
                digest({k: v for k, v in candidate.items() if k != "submission_digest"}) != candidate.get("submission_digest") or \
                candidate.get("run_id") != run_id or candidate.get("plan_id") != row["plan_id"]:
            raise StateConflict("run submission.json integrity check failed")
        sub = candidate
    return row, run_dir, sub


def _t05b_preflight_record(service, sub):
    if not sub or not sub.get("preflight_digest"):
        return None
    try:
        rec = _load_issued_preflight(service, sub["preflight_digest"])
        if rec.get("project_id") != sub.get("project_id"):
            return None
        return rec
    except Exception:
        return None


def _t05b_num(x):
    import math
    if type(x) in (int, float) and not isinstance(x, bool) and math.isfinite(x):
        return x
    return None


def _t05b_file_info(p, run_dir):
    path = Path(p)
    info = {"path": str(path), "name": path.name, "bytes": None, "sha256": None, "exists": path.is_file()}
    try:
        if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(Path(run_dir).resolve()):
            raw = path.read_bytes()
            if len(raw) <= 32 * 1024 * 1024:
                info["bytes"] = len(raw)
                info["sha256"] = hashlib.sha256(raw).hexdigest()
    except OSError:
        pass
    return info


def _t05b_logs_view(run_dir, run_id):
    run_dir = Path(run_dir)
    gens = set()
    for p in run_dir.glob("worker-*.stdout.log"):
        m = re.fullmatch(r"worker-(\d+)\.stdout\.log", p.name)
        if m:
            gens.add(int(m.group(1)))
    for p in run_dir.glob("native-terminal-receipt-*.json"):
        m = re.fullmatch(r"native-terminal-receipt-(\d+)\.json", p.name)
        if m:
            gens.add(int(m.group(1)))
    stdout_logs, stderr_logs, terminals, failures = [], [], [], []
    for g in sorted(gens):
        out_p = run_dir / ("worker-%d.stdout.log" % g)
        err_p = run_dir / ("worker-%d.stderr.log" % g)
        if out_p.is_file():
            stdout_logs.append({**_t05b_file_info(out_p, run_dir), "generation": g, "kind": "worker_stdout"})
        if err_p.is_file():
            stderr_logs.append({**_t05b_file_info(err_p, run_dir), "generation": g, "kind": "worker_stderr"})
        nt_p = run_dir / ("native-terminal-%d.json" % g)
        ntr_p = run_dir / ("native-terminal-receipt-%d.json" % g)
        if ntr_p.is_file() or nt_p.is_file():
            entry = {"generation": g, "kind": "native_terminal",
                     "receipt_file": _t05b_file_info(ntr_p, run_dir) if ntr_p.is_file() else None,
                     "payload_file": _t05b_file_info(nt_p, run_dir) if nt_p.is_file() else None,
                     "verified": False, "receipt_digest": None}
            try:
                if ntr_p.is_file() and nt_p.is_file():
                    rec_obj = _read_canonical_json(ntr_p, max_bytes=4 * 1024 * 1024, inside=run_dir)
                    raw_nt = nt_p.read_bytes()
                    entry["receipt_digest"] = digest(rec_obj)
                    entry["verified"] = (
                        isinstance(rec_obj, dict) and rec_obj.get("run_id") == run_id and
                        rec_obj.get("path") == nt_p.name and rec_obj.get("bytes") == len(raw_nt) and
                        rec_obj.get("sha256") == hashlib.sha256(raw_nt).hexdigest())
            except Exception:
                entry["verified"] = False
            terminals.append(entry)
    for p in sorted(run_dir.glob("worker-failure-*.json")):
        failures.append(_t05b_file_info(p, run_dir))
    nt_verified = [t for t in terminals if t["verified"]]
    latest_nt = nt_verified[-1] if nt_verified else (terminals[-1] if terminals else None)
    return {
        "worker_stdout": stdout_logs, "worker_stderr": stderr_logs,
        "native_terminals": terminals, "native_terminal_receipt_digest": latest_nt["receipt_digest"] if latest_nt else None,
        "native_terminal_file_verified": bool(nt_verified), "worker_failures": failures,
    }


def _t05b_arm_view(run_dir, plan_id, stage_map, arm, sid):
    entry = stage_map.get(sid)
    base = {
        "arm": arm, "stage_id": sid, "committed": entry is not None, "stage_verified": False,
        "export_path": None, "artifact_digest": None, "export_verified": False, "verified": False,
        "step": None, "supervised_tokens": None, "actual_tokens": None, "updates": None,
        "spec_identity": None, "checkpoint_digest": None, "reload_digest": None,
        "export_receipt": None, "scientific_adoption": "NOT_DETERMINED", "scientific_adoption_note": None,
    }
    if entry is None:
        return base
    stage_ok = bool(_verify_stage_entry(run_dir, plan_id, sid, entry))
    base["stage_verified"] = stage_ok
    ev = entry.get("evidence") if isinstance(entry.get("evidence"), dict) else {}
    declared = ev.get("artifact_digest") if _is_hex64(ev.get("artifact_digest")) else None
    base["artifact_digest"] = declared
    raw_export = ev.get("export") if isinstance(ev.get("export"), str) else None
    export_ok = False
    export_str = None
    if stage_ok and raw_export:
        try:
            ep = Path(raw_export).resolve()
            if ep.is_relative_to(Path(run_dir).resolve()) and ep.is_dir() and not ep.is_symlink():
                export_str = str(ep)
                if declared is not None:
                    from ..adapters.training import _files
                    export_ok = (digest(_files(ep)) == declared)
        except Exception:
            export_ok = False
    base["export_path"] = export_str
    base["export_verified"] = bool(export_ok)
    base["verified"] = bool(stage_ok and export_ok)
    if type(ev.get("step")) is int:
        base["step"] = ev["step"]
    tok = ev.get("supervised_tokens") if type(ev.get("supervised_tokens")) is int else ev.get("actual_tokens")
    if type(tok) is int:
        base["supervised_tokens"] = tok
    if type(ev.get("actual_tokens")) is int:
        base["actual_tokens"] = ev["actual_tokens"]
    if isinstance(ev.get("updates"), list):
        base["updates"] = len(ev["updates"])
    if isinstance(ev.get("spec_identity"), str):
        base["spec_identity"] = ev["spec_identity"]
    if _is_hex64(ev.get("checkpoint_digest")):
        base["checkpoint_digest"] = ev["checkpoint_digest"]
    if _is_hex64(ev.get("reload_digest")):
        base["reload_digest"] = ev["reload_digest"]
    if isinstance(ev.get("export_receipt"), dict):
        base["export_receipt"] = _jsonable(ev["export_receipt"])
    base["scientific_adoption"] = "NOT_DETERMINED"
    return base


def _t05b_dir_metrics(m, *, ref_chrfpp=None, cand_chrfpp=None, reasons=()):
    if not isinstance(m, dict):
        return {
            "direction": None, "state": "UNEVALUATED", "n": None,
            "delta_corpus_chrfpp": None, "delta_sentence_chrfpp": None, "delta_completion": None,
            "reference_chrfpp": _t05b_num(ref_chrfpp), "candidate_chrfpp": _t05b_num(cand_chrfpp),
            "candidate_severe_rate": None, "reference_severe_rate": None,
            "candidate_semantic_status": None, "reference_semantic_status": None,
            "sentence_positive_corpus_negative": None, "reasons": list(reasons),
        }
    dc = _t05b_num(m.get("candidate_minus_reference_chrfpp"))
    if dc is None:
        dc = _t05b_num(m.get("delta_corpus_chrfpp"))
    if dc is None:
        dc = _t05b_num(m.get("delta_chrfpp"))
    ds = _t05b_num(m.get("candidate_minus_reference_sentence_chrfpp"))
    if ds is None:
        ds = _t05b_num(m.get("delta_sentence_chrfpp"))
    dcomp = _t05b_num(m.get("candidate_minus_reference_completion"))
    if dcomp is None:
        dcomp = _t05b_num(m.get("delta_completion"))
    rch = _t05b_num(m.get("reference_chrfpp"))
    if rch is None:
        rch = _t05b_num(m.get("baseline_chrfpp"))
    if rch is None:
        rch = _t05b_num(ref_chrfpp)
    cch = _t05b_num(m.get("candidate_chrfpp"))
    if cch is None:
        cch = _t05b_num(cand_chrfpp)
    csem = m.get("candidate_semantic_status") if isinstance(m.get("candidate_semantic_status"), str) else None
    rsem = m.get("reference_semantic_status") if isinstance(m.get("reference_semantic_status"), str) else None
    if rsem is None and isinstance(m.get("baseline_semantic_status"), str):
        rsem = m.get("baseline_semantic_status")
    spcn = m.get("sentence_positive_corpus_negative") if type(m.get("sentence_positive_corpus_negative")) is bool else None
    rsr = _t05b_num(m.get("reference_severe_rate"))
    if rsr is None:
        rsr = _t05b_num(m.get("baseline_severe_rate"))
    out_reasons = list(reasons)
    return {
        "direction": None, "state": "EVALUATED",
        "n": m.get("n") if type(m.get("n")) is int else None,
        "delta_corpus_chrfpp": dc, "delta_sentence_chrfpp": ds, "delta_completion": dcomp,
        "reference_chrfpp": rch, "candidate_chrfpp": cch,
        "candidate_severe_rate": _t05b_num(m.get("candidate_severe_rate")),
        "reference_severe_rate": rsr,
        "candidate_semantic_status": csem, "reference_semantic_status": rsem,
        "sentence_positive_corpus_negative": spcn, "reasons": out_reasons,
    }


def _t05b_score_dir_map(ev, direction):
    report = ev.get("report") if isinstance(ev, dict) else None
    dirs = report.get("directions") if isinstance(report, dict) else None
    d = dirs.get(direction) if isinstance(dirs, dict) else None
    if isinstance(d, dict):
        return _t05b_num(d.get("strict_chrfpp")), d.get("semantic_status") if isinstance(d.get("semantic_status"), str) else None
    return None, None


def _t05b_build_summary(service, row, run_dir, sub, pf_record, *, direction_contract=None):
    project_id = sub.get("project_id") if sub else None
    kind = sub.get("kind") if sub else "legacy"
    run_state = row["state"]
    plan_id = row["plan_id"]
    stage_map = {s["stage_id"]: s["receipt"] for s in row["stages"]}
    logs = _t05b_logs_view(run_dir, row["id"])
    native_terminal_digest = None
    complete_events = [e for e in row["events"] if e["kind"] == "COMPLETE"]
    if complete_events:
        native_terminal_digest = complete_events[-1]["detail"].get("native_terminal_digest")
    nt_file_verified = False
    for t in logs["native_terminals"]:
        if t["verified"] and t["receipt_digest"] == native_terminal_digest:
            nt_file_verified = True
    native_terminal_verified = bool(native_terminal_digest) and nt_file_verified

    stage_files_verified = True
    for sid, entry in stage_map.items():
        if not _verify_stage_entry(run_dir, plan_id, sid, entry):
            stage_files_verified = False
            break

    arms = {"reference": _t05b_arm_view(run_dir, plan_id, stage_map, "reference", "reference_sft"),
            "teacher": _t05b_arm_view(run_dir, plan_id, stage_map, "teacher", "teacher_sft")}
    committed_arms = [a for a in arms.values() if a["committed"]]
    any_arm_export_bad = any(a["committed"] and not a["verified"] for a in committed_arms)
    if not stage_files_verified or any_arm_export_bad:
        artifact_status = "MISSING_OR_CHANGED"
    elif committed_arms:
        artifact_status = "VERIFIED"
    elif kind in ("fixture", "df13"):
        artifact_status = "NOT_COMMITTED"
    else:
        artifact_status = "NOT_APPLICABLE"

    binding = (sub or {}).get("binding") if isinstance((sub or {}).get("binding"), dict) else {}
    plan_summary = ((sub or {}).get("summary") or {}).get("plan_summary")
    if not isinstance(plan_summary, dict) and pf_record:
        plan_summary = pf_record["receipt"].get("plan_summary")
    if not isinstance(plan_summary, dict):
        plan_summary = {}

    # T07B parameterization: default (no explicit contract) keeps legacy two-direction
    # assumptions unchanged; an explicit DirectionSetContract selects expected directions.
    expected_dirs = list(_T05B_DIRECTIONS)
    if direction_contract is None and isinstance(sub, dict):
        raw_dc = sub.get("direction_contract")
        if raw_dc is None and isinstance(sub.get("binding"), dict):
            raw_dc = sub["binding"].get("direction_contract")
        if isinstance(raw_dc, dict):
            direction_contract = raw_dc
    if direction_contract is not None:
        from .six_direction import coerce_direction_contract
        direction_contract = coerce_direction_contract(direction_contract)
        expected_dirs = list(direction_contract.directions)
    expected_set = set(expected_dirs)

    directions = {}
    comparable = None
    comp_reasons = []
    comparison_source = None
    comparison_receipt_digest = None
    ledger_sha256 = None
    retention = {"state": "UNEVALUATED", "reasons": ["NO_SEPARATE_RETENTION_COMPARISON_COMMITTED"], "metrics": None}

    ref_entry = stage_map.get("score_reference")
    cand_entry = stage_map.get("score_teacher")
    ref_ev = ref_entry["evidence"] if ref_entry and _verify_stage_entry(run_dir, plan_id, "score_reference", ref_entry) and isinstance(ref_entry.get("evidence"), dict) else {}
    cand_ev = cand_entry["evidence"] if cand_entry and _verify_stage_entry(run_dir, plan_id, "score_teacher", cand_entry) and isinstance(cand_entry.get("evidence"), dict) else {}

    # 1. Fixture verified compare stage receipt (canonical r45-stage-artifact-v1, sha256-pinned in SQLite).
    cmp_entry = stage_map.get("compare")
    cmp_stage_ok = bool(cmp_entry and _verify_stage_entry(run_dir, plan_id, "compare", cmp_entry))
    cmp_ev = cmp_entry.get("evidence") if cmp_stage_ok and isinstance(cmp_entry.get("evidence"), dict) else None
    if cmp_ev is not None and isinstance(cmp_ev.get("report"), dict):
        report = cmp_ev["report"]
        receipt_obj = cmp_ev.get("receipt")
        receipt_match = (isinstance(receipt_obj, dict) and _is_hex64(receipt_obj.get("result_digest")) and
                         receipt_obj.get("result_digest") == digest(report) and
                         receipt_obj.get("comparable") == report.get("comparable") and
                         receipt_obj.get("budget_digest") == report.get("budget"))
        if receipt_match:
            comparison_source = "FIXTURE_COMPARE_STAGE"
            comparison_receipt_digest = receipt_obj["result_digest"]
            comparable = report.get("comparable") if type(report.get("comparable")) is bool else False
            comp_reasons = [str(r) for r in (report.get("reasons") or [])]
            metrics = report.get("metrics") if isinstance(report.get("metrics"), dict) else {}
            known_dirs = list(expected_dirs) + sorted(d for d in metrics if d not in expected_set)
            for d in known_dirs:
                r_ch = _t05b_score_dir_map(ref_ev, d)[0]
                c_ch = _t05b_score_dir_map(cand_ev, d)[0]
                entry = _t05b_dir_metrics(metrics.get(d), ref_chrfpp=r_ch, cand_chrfpp=c_ch)
                entry["direction"] = d
                if entry["state"] != "EVALUATED":
                    entry["reasons"] = ["DIRECTION_NOT_IN_VERIFIED_COMPARISON"]
                directions[d] = entry
        else:
            comp_reasons.append("COMPARE_RECEIPT_DIGEST_MISMATCH")

    # 2. DF13 ledger.json inside run_dir (produced by df13_arms.execute_run when reused/present).
    if comparison_source is None and kind == "df13":
        ledger_path = Path(run_dir) / "ledger.json"
        if ledger_path.is_file() and not ledger_path.is_symlink():
            try:
                raw_l = ledger_path.read_bytes()
                if len(raw_l) <= 64 * 1024 * 1024:
                    ledger = loads(raw_l.decode("utf-8"))
                    comp_l = ledger.get("comparison") if isinstance(ledger, dict) else None
                    plan_l_ok = (isinstance(ledger, dict) and ledger.get("scope") == "DF13_MATCHED_ARMS_RUN" and
                                 (not binding.get("df13_plan_id") or ledger.get("plan_id") == binding.get("df13_plan_id")))
                    comp_l_ok = (isinstance(comp_l, dict) and comp_l.get("scope") == "DATA_CONTRIBUTION_CANDIDATE" and
                                 _is_hex64(comp_l.get("report_id")) and
                                 comp_l.get("report_id") == digest({k: v for k, v in comp_l.items() if k != "report_id"}))
                    if plan_l_ok and comp_l_ok:
                        comparison_source = "DF13_RUN_LEDGER"
                        ledger_sha256 = hashlib.sha256(raw_l).hexdigest()
                        comparison_receipt_digest = comp_l["report_id"]
                        comparable = comp_l.get("comparable") if type(comp_l.get("comparable")) is bool else False
                        comp_reasons = [str(r) for r in (comp_l.get("reasons") or [])]
                        dev = comp_l.get("dev") if isinstance(comp_l.get("dev"), dict) else {}
                        metrics = dev.get("metrics") if isinstance(dev.get("metrics"), dict) else {}
                        known_dirs = list(expected_dirs) + sorted(d for d in metrics if d not in expected_set)
                        for d in known_dirs:
                            entry = _t05b_dir_metrics(metrics.get(d))
                            entry["direction"] = d
                            if entry["state"] != "EVALUATED":
                                entry["reasons"] = ["DIRECTION_NOT_IN_DF13_DEV_COMPARISON"]
                            directions[d] = entry
                        ret = comp_l.get("retention") if isinstance(comp_l.get("retention"), dict) else None
                        if ret and isinstance(ret.get("metrics"), dict):
                            retention = {"state": "REPORTED_SEPARATELY",
                                         "note": "RETENTION reported separately; never merged into DEV quality or next-FIT demand",
                                         "comparison_digest": ret.get("comparison_digest"),
                                         "metrics": ret.get("metrics"), "includes_reference_text": False}
                        elif isinstance(comp_l.get("retention_capability"), dict):
                            retention = {"state": "REPORTED_SEPARATELY", "retention_capability": comp_l.get("retention_capability"),
                                         "includes_reference_text": False}
            except Exception:
                comp_reasons.append("DF13_LEDGER_UNREADABLE_OR_INVALID")

    # Ensure expected contract/legacy direction keys are always present even when unevaluated.
    all_dirs_order = list(expected_dirs) + sorted(d for d in directions if d not in expected_set)
    for d in list(expected_dirs):
        if d not in directions:
            rsn = ["DIRECTION_NOT_EVALUATED_IN_VERIFIED_RECEIPTS"]
            if kind == "df13" and comparison_source is None:
                rsn = ["DF13_RUN_COMMITS_ARM_TRAINING_AND_RELOAD_ONLY_NO_DEV_COMPARISON"]
            directions[d] = _t05b_dir_metrics(None, ref_chrfpp=_t05b_score_dir_map(ref_ev, d)[0],
                                              cand_chrfpp=_t05b_score_dir_map(cand_ev, d)[0], reasons=rsn)
            directions[d]["direction"] = d
    ordered_dirs = {}
    for d in all_dirs_order:
        ordered_dirs[d] = directions[d]
        ordered_dirs[d]["in_expected_set"] = d in expected_set
    directions = ordered_dirs
    evaluated_dirs = sorted(d for d, v in directions.items() if v["state"] == "EVALUATED")
    missing_dirs = [d for d in expected_dirs if d not in evaluated_dirs]
    if not evaluated_dirs:
        evaluation_status = "UNEVALUATED"
        quality_status = "UNEVALUATED"
    else:
        evaluation_status = "EVALUATED" if not missing_dirs else "PARTIAL"
        non_improving = []
        improving = []
        for d in evaluated_dirs:
            m = directions[d]
            dc, ds, sem = m["delta_corpus_chrfpp"], m["delta_sentence_chrfpp"], m["candidate_semantic_status"]
            if ds is None:
                m["reasons"].append("SENTENCE_COMPONENT_MISSING")
                if "SENTENCE_COMPONENT_MISSING" not in comp_reasons:
                    comp_reasons.append("SENTENCE_COMPONENT_MISSING")
            ok = (dc is not None and dc > 0 and ds is not None and ds > 0 and sem != "DEGRADED")
            (improving if ok else non_improving).append(d)
        if comparable is False:
            quality_status = "INCOMPARABLE"
        elif len(non_improving) == len(evaluated_dirs):
            quality_status = "NEGATIVE"
        elif non_improving:
            quality_status = "MIXED"
        elif evaluation_status == "EVALUATED":
            quality_status = "POSITIVE"
        else:
            quality_status = "MIXED"
            comp_reasons.append("PARTIAL_DIRECTION_COVERAGE_NOT_FULL_QUALITY_PASS")

    archives = _t05b_list_archives(service, project_id, row["id"])
    adoption_status = archives[-1]["adoption_status"] if archives else "NOT_DETERMINED"
    adoption_decision = archives[-1]["adoption_decision"] if archives else None

    pf_receipt = pf_record["receipt"] if pf_record else {}
    pf_model = pf_receipt.get("model") if isinstance(pf_receipt.get("model"), dict) else {}
    input_ids = plan_summary.get("input_identities") if isinstance(plan_summary.get("input_identities"), dict) else {}
    parent_model_digest = (binding.get("model_content_digest") if _is_hex64(binding.get("model_content_digest")) else None) or \
        (pf_model.get("content_digest") if _is_hex64(pf_model.get("content_digest")) else None) or \
        (input_ids.get("student") if _is_hex64(input_ids.get("student")) else None)
    tokenizer_digest = (pf_model.get("tokenizer_digest") if _is_hex64(pf_model.get("tokenizer_digest")) else None) or \
        (plan_summary.get("tokenizer_digest") if _is_hex64(plan_summary.get("tokenizer_digest")) else None) or \
        (input_ids.get("tokenizer") if _is_hex64(input_ids.get("tokenizer")) else None)
    dataset_digest = input_ids.get("fit") if _is_hex64(input_ids.get("fit")) else None
    if dataset_digest is None:
        try:
            _, ck_manifest, _ = _load_verified_pointer(run_dir, plan_id)
            dcomp = ck_manifest["components"].get("data") or {}
            if _is_hex64(dcomp.get("manifest_digest")):
                dataset_digest = dcomp["manifest_digest"]
        except Exception:
            pass
    params = plan_summary.get("parameters") if isinstance(plan_summary.get("parameters"), dict) else {}
    recipe_digest = plan_summary.get("recipe_digest") if _is_hex64(plan_summary.get("recipe_digest")) else None
    digests = {
        "parent_model_digest": parent_model_digest,
        "base_model_content_digest": parent_model_digest,
        "tokenizer_digest": tokenizer_digest,
        "dataset_digest": dataset_digest,
        "recipe_digest": recipe_digest,
        "config_parameters": _jsonable(params),
        "config_digest": digest(params) if params else None,
        "plan_digest": (sub or {}).get("expected_plan_digest") or plan_id,
        "expected_plan_digest": (sub or {}).get("expected_plan_digest") or plan_id,
        "run_spec_digest": plan_id,
        "preflight_digest": (sub or {}).get("preflight_digest"),
        "summary_digest": (sub or {}).get("summary_digest"),
        "submission_digest": (sub or {}).get("submission_digest"),
        "binding_digest": (sub or {}).get("binding_digest"),
        "artifact_digests": {"reference": arms["reference"]["artifact_digest"], "teacher": arms["teacher"]["artifact_digest"]},
        "candidate_artifact_digest": arms["teacher"]["artifact_digest"],
        "native_terminal_digest": native_terminal_digest,
        "comparison_receipt_digest": comparison_receipt_digest,
    }

    export_entry = stage_map.get("export")
    export_ev = export_entry.get("evidence") if export_entry and _verify_stage_entry(run_dir, plan_id, "export", export_entry) and isinstance(export_entry.get("evidence"), dict) else None
    export_rep = export_ev.get("report") if export_ev and isinstance(export_ev.get("report"), dict) else {}
    export_stage = {
        "committed": export_entry is not None,
        "verified": export_ev is not None,
        "finite": export_rep.get("finite") if type(export_rep.get("finite")) is bool else None,
        "artifact_digest": (export_ev.get("receipt") or {}).get("artifact_digest") if export_ev and isinstance(export_ev.get("receipt"), dict) else None,
        "scientific_adoption": "NOT_DETERMINED",
    }

    reasons_all = list(comp_reasons)
    if not stage_files_verified:
        reasons_all.append("COMMITTED_STAGE_FILE_MISSING_OR_CHANGED")
    if any_arm_export_bad:
        reasons_all.append("ARM_EXPORT_BYTES_MISSING_OR_CHANGED")
    if kind in ("fixture", "df13") and run_state == "COMPLETE" and not native_terminal_verified:
        reasons_all.append("NATIVE_TERMINAL_FILE_NOT_VERIFIED_ON_DISK")

    return {
        "scope": "PROJECT_RUN_COMPARISON", "project_id": project_id, "run_id": row["id"],
        "kind": kind, "run_state": run_state, "run_scope": (sub or {}).get("scope"),
        "scope_label": (sub or {}).get("scope"), "namespace": (sub or {}).get("namespace") or row.get("namespace"),
        "admission_scope": (sub or {}).get("admission_scope"),
        "candidate_only": True, "runnable": False, "training_authorized": False, "application_runnable": False,
        "training_status": run_state, "quality_status": quality_status, "evaluation_status": evaluation_status,
        "adoption_status": adoption_status, "adoption_decision": adoption_decision,
        "artifact_status": artifact_status, "stage_files_verified": stage_files_verified,
        "native_terminal_verified": native_terminal_verified, "native_terminal_digest": native_terminal_digest,
        "verified": bool(stage_files_verified and (artifact_status == "VERIFIED" or artifact_status == "NOT_APPLICABLE")),
        "comparable": comparable, "reasons": list(dict.fromkeys(reasons_all)),
        "directions": directions, "evaluated_directions": evaluated_dirs, "missing_directions": missing_dirs,
        "expected_directions": list(expected_dirs), "direction_coverage_complete": not missing_dirs,
        "direction_contract_digest": direction_contract.contract_digest if direction_contract is not None else None,
        "two_direction_complete": all(d in evaluated_dirs for d in _T05B_DIRECTIONS),
        "retention": retention, "sealed_independent_eval_read": False,
        "comparison_source": comparison_source, "comparison_receipt_digest": comparison_receipt_digest,
        "ledger_sha256": ledger_sha256,
        "reference": arms["reference"], "candidate": arms["teacher"], "arms": arms,
        "export_stage": export_stage,
        "digests": digests, "logs": logs, "archives": archives,
        "base_replaced": False, "replaces_base": False, "selected_model_qualified": False,
        "scientific_adoption": "NOT_DETERMINED",
        "summary_digest": (sub or {}).get("summary_digest"),
    }


def _t05b_enrich_status_view(service, view):
    run_id = view["run_id"]
    view["resume_available"] = view["state"] in ("PAUSED", "INTERRUPTED")
    view["retry_available"] = view["state"] in ("FAILED", "CANCELLED")
    view["cancel_available"] = view["state"] in ("QUEUED", "RUNNING") and not bool(view.get("cancel_requested"))
    view["base_replaced"] = False
    view["replaces_base"] = False
    view["selected_model_qualified"] = False
    view["scientific_adoption"] = "NOT_DETERMINED"
    view["training_authorized"] = False
    view["runnable"] = False
    view["candidate_only"] = True
    try:
        row, run_dir, sub = _t05b_load_submission(service, run_id)
        pf_record = _t05b_preflight_record(service, sub)
        summary = _t05b_build_summary(service, row, run_dir, sub, pf_record)
        view["comparison"] = summary
        for k in ("training_status", "quality_status", "evaluation_status", "adoption_status",
                  "artifact_status", "digests", "archives", "logs", "native_terminal_verified"):
            view[k] = summary[k]
        view["verification_scope"] = "RUN_AND_COMMITTED_BYTES"
    except Exception as exc:
        view["comparison"] = None
        view["delivery_error"] = type(exc).__name__
        view["training_status"] = view["state"]
        view["quality_status"] = "UNEVALUATED"
        view["evaluation_status"] = "UNEVALUATED"
        archives = _t05b_list_archives(service, view.get("project_id"), run_id)
        view["adoption_status"] = archives[-1]["adoption_status"] if archives else "NOT_DETERMINED"
        view["artifact_status"] = "UNVERIFIED"
        view["archives"] = archives
        view["digests"] = {"plan_digest": view.get("plan_id"), "expected_plan_digest": view.get("expected_plan_digest"),
                           "preflight_digest": view.get("preflight_digest"), "summary_digest": view.get("summary_digest")}
        view["verification_scope"] = "ERROR_FAIL_CLOSED"
    return view


def _project_run_comparison(service, project_id, run_id, *, direction_contract=None):
    service.store.project(project_id)
    service.store.reconcile()
    row = _project_run_row(service, project_id, run_id)
    row, run_dir, sub = _t05b_load_submission(service, run_id)
    pf_record = _t05b_preflight_record(service, sub)
    return _t05b_build_summary(service, row, run_dir, sub, pf_record, direction_contract=direction_contract)


def _project_run_archives(service, project_id, run_id):
    service.store.project(project_id)
    _project_run_row(service, project_id, run_id)
    records = _t05b_list_archives(service, project_id, run_id, strict=True)
    return {"scope": "PROJECT_RUN_ARCHIVES", "project_id": project_id, "run_id": run_id,
            "records": records, "count": len(records), "base_replaced": False,
            "runnable": False, "training_authorized": False}


def _t05b_copy_tree_immutable(src, dst):
    """Copy a directory tree to an immutable destination without overwriting.

    Existing destination is accepted only if its exact file manifest matches src.
    """
    from ..adapters.training import _files
    src = Path(src)
    dst = Path(dst)
    require(src.is_dir() and not src.is_symlink(), "source directory required")
    src_files = _files(src)
    if dst.exists() or dst.is_symlink():
        require(dst.is_dir() and not dst.is_symlink(), "existing target is not a plain directory")
        require(_files(dst) == src_files, "immutable target directory exists with different content")
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    staging = dst.parent / (".staging-%s-%s" % (dst.name[:24], uuid.uuid4().hex[:12]))
    staging.mkdir(parents=False, exist_ok=False)
    try:
        for entry in src_files:
            rel = PurePosixPath(entry["path"])
            s = src / Path(*rel.parts)
            t = staging / Path(*rel.parts)
            t.parent.mkdir(parents=True, exist_ok=True)
            with s.open("rb") as rf, t.open("xb") as wf:
                shutil.copyfileobj(rf, wf, length=1024 * 1024)
        require(_files(staging) == src_files, "staged export copy bytes mismatch")
        renamed = False
        for attempt in range(25):
            try:
                os.rename(staging, dst)
                renamed = True
                break
            except PermissionError:
                if dst.is_dir():
                    try:
                        if _files(dst) == src_files:
                            return False
                    except Exception:
                        pass
                time.sleep(min(0.02 * (attempt + 1), 0.2))
            except OSError:
                if dst.is_dir() and _files(dst) == src_files:
                    return False
                raise
        require(renamed or (dst.is_dir() and _files(dst) == src_files),
                "atomic export directory publish failed")
        return True
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def _archive_project_run_artifact(service, project_id, run_id, *, root, arm="teacher",
                                  expected_artifact_digest, expected_plan_digest,
                                  confirmed=False, note=None):
    from ..models.inspector import model_file_snapshot
    service.store.project(project_id)
    _project_run_row(service, project_id, run_id)
    require(confirmed is True, "explicit archive confirmation (confirmed=True) is required")
    require(arm in ("teacher", "reference"), "arm must be teacher or reference")
    require(isinstance(expected_artifact_digest, str) and _is_hex64(expected_artifact_digest),
            "expected_artifact_digest must be 64-hex")
    require(isinstance(expected_plan_digest, str) and _is_hex64(expected_plan_digest),
            "expected_plan_digest must be 64-hex")
    if note is not None:
        require(isinstance(note, str) and len(note) <= 500, "archive note must be <=500 chars")

    root_path = service.asset(root)
    require(root_path.is_dir(), "archive root must be an approved directory")

    row, run_dir, sub = _t05b_load_submission(service, run_id)
    require(sub is not None, "run was not submitted through candidate run service")
    if sub.get("expected_plan_digest") != expected_plan_digest:
        raise StateConflict("expected_plan_digest does not match run plan digest (stale summary)")

    kind = sub.get("kind")
    require(kind in ("fixture", "df13"), "run kind does not expose native adapter export arms")

    existing = _t05b_list_archives(service, project_id, run_id, strict=True)
    pf_record = _t05b_preflight_record(service, sub)
    summary = _t05b_build_summary(service, row, run_dir, sub, pf_record)
    arm_info = summary["arms"][arm]
    require(arm_info["committed"], "selected arm stage has not committed an artifact")
    require(arm_info["verified"] and arm_info["export_verified"] and arm_info["stage_verified"],
            "selected run artifact is missing or failed byte verification; archive refused")
    if arm_info["artifact_digest"] != expected_artifact_digest:
        raise StateConflict("expected_artifact_digest does not match verified run artifact digest")

    for prev in existing:
        if prev.get("arm") == arm:
            if prev.get("artifact_digest") != expected_artifact_digest:
                raise StateConflict("run arm already archived with a different artifact digest")
            reg = service._artifact_index(project_id, str(root_path))
            st = reg.status(project_id, prev["asset_id"])
            if st["availability"] != "LOCAL_BYTES_VERIFIED" or st["asset_id"] != prev["asset_id"]:
                raise StateConflict("previously archived artifact bytes are missing or changed")
            base_st = reg.status(project_id, prev["base_asset_id"])
            if base_st["availability"] != "LOCAL_BYTES_VERIFIED":
                raise StateConflict("archived parent base artifact bytes are missing or changed")
            return {**prev, "replayed": True, "runnable": False, "training_authorized": False}

    binding = sub.get("binding") or {}
    target_dir = (root_path / "run-exports" / ("%s-%s-%s" % (run_id[:16], arm, expected_artifact_digest[:12]))).resolve()
    require(target_dir.is_relative_to(root_path.resolve()) and target_dir != root_path.resolve(),
            "archive target escapes asset root")
    target_dir.mkdir(parents=True, exist_ok=True)
    adapter_src = Path(arm_info["export_path"]).resolve()
    require(adapter_src.is_relative_to(Path(run_dir).resolve()), "adapter source outside run directory")
    adapter_dst = target_dir / "adapter"
    _t05b_copy_tree_immutable(adapter_src, adapter_dst)

    reg = service._artifact_index(project_id, str(root_path))
    if kind == "fixture":
        src_base = Path(binding["materialized_model_dir"]).resolve()
        require(src_base.is_relative_to(Path(service.root).resolve()), "fixture base outside service state root")
        snap_before = model_file_snapshot(str(src_base))
        require(snap_before.get("content_digest") == binding.get("model_content_digest"),
                "fixture parent base bytes drifted since preflight")
        base_dst = target_dir / "base"
        _t05b_copy_tree_immutable(src_base, base_dst)
        base_rec = reg.register(project_id, str(base_dst), "BASE_MODEL")
        base_source_mode = "MATERIALIZED_FIXTURE_BASE_COPY"
    else:
        src_base = service.asset(str(binding.get("student_dir"))).resolve()
        require(src_base.is_relative_to(root_path.resolve()) and src_base != root_path.resolve(),
                "asset root must contain the DF13 student base directory for in-place parent lineage (no base weight copies)")
        snap_before = model_file_snapshot(str(src_base))
        base_rec = reg.register(project_id, str(src_base), "BASE_MODEL")
        base_source_mode = "EXISTING_BASE_IN_PLACE"

    dig = summary["digests"]
    recipe_digest = dig["recipe_digest"] if _is_hex64(dig.get("recipe_digest")) else sub["expected_plan_digest"]
    dataset_digest = dig.get("dataset_digest") if _is_hex64(dig.get("dataset_digest")) else None
    evaluation_digest = summary["comparison_receipt_digest"] if _is_hex64(summary.get("comparison_receipt_digest")) else None

    ad_rec = reg.register(project_id, str(adapter_dst), "PEFT_ADAPTER",
                          parent_id=base_rec["asset_id"], recipe_digest=recipe_digest,
                          dataset_digest=dataset_digest, evaluation_digest=evaluation_digest)
    require(ad_rec["artifact_digest"] == expected_artifact_digest, "registered adapter content digest mismatch")
    # Verify parent base is still byte-identical and never replaced.
    reg.verify(project_id, base_rec["asset_id"])
    snap_after = model_file_snapshot(str(src_base))
    require(snap_after.get("content_digest") == snap_before.get("content_digest"),
            "parent base bytes changed during archive")

    qs = summary["quality_status"]
    if qs in ("NEGATIVE", "INCOMPARABLE"):
        adoption_status = "ARCHIVED_NEGATIVE"
    elif qs == "UNEVALUATED":
        adoption_status = "ARCHIVED_UNEVALUATED"
    else:
        adoption_status = "ARCHIVED_CANDIDATE"

    body = {
        "version": _T05B_ARCHIVE_VERSION, "scope": "RUN_ARTIFACT_ARCHIVE",
        "project_id": project_id, "run_id": run_id, "kind": kind, "arm": arm, "stage_id": arm_info["stage_id"],
        "asset_id": ad_rec["asset_id"], "base_asset_id": base_rec["asset_id"],
        "artifact_digest": ad_rec["artifact_digest"], "base_artifact_digest": base_rec["artifact_digest"],
        "root": str(root_path.resolve()), "path": str(adapter_dst), "export_path": str(adapter_dst),
        "base_path": str(src_base.resolve()), "base_source_mode": base_source_mode,
        "parent_model_digest": dig.get("parent_model_digest"), "tokenizer_digest": dig.get("tokenizer_digest"),
        "recipe_digest": recipe_digest, "dataset_digest": dataset_digest, "evaluation_digest": evaluation_digest,
        "training_status": summary["training_status"], "quality_status": qs,
        "evaluation_status": summary["evaluation_status"], "comparable": summary["comparable"],
        "artifact_status": "VERIFIED", "run_state_at_archive": row["state"],
        "adoption_status": adoption_status, "adoption_decision": "ARCHIVE_ONLY_NO_BASE_REPLACEMENT",
        "base_replaced": False, "replaces_base": False, "base_model_unchanged": True,
        "candidate_only": True, "run_scope": summary["run_scope"], "scope_label": summary["run_scope"],
        "namespace": summary["namespace"], "expected_plan_digest": sub["expected_plan_digest"],
        "plan_digest": sub["expected_plan_digest"], "preflight_digest": sub.get("preflight_digest"),
        "summary_digest": sub.get("summary_digest"), "native_terminal_digest": summary.get("native_terminal_digest"),
        "note": note, "confirmed_by_user": True,
        "runnable": False, "training_authorized": False, "application_runnable": False,
        "selected_model_qualified": False, "scientific_adoption": "NOT_DETERMINED",
        "created_at": time.time(),
    }
    rec = {**body, "archive_receipt_digest": digest(body)}
    sidecar = target_dir / "archive.json"
    if sidecar.exists():
        prev_side = _read_canonical_json(sidecar, max_bytes=2 * 1024 * 1024, inside=target_dir)
        require(prev_side.get("asset_id") == rec["asset_id"] and prev_side.get("run_id") == run_id,
                "archive sidecar belongs to a different artifact")
    else:
        _atomic_write_json(sidecar, rec, exclusive=True)

    replayed = False
    with _t05b_archive_tx(service) as db:
        row_prev = db.execute("SELECT record_json FROM run_archives WHERE project_id=? AND run_id=? AND arm=?",
                              (project_id, run_id, arm)).fetchone()
        if row_prev is not None:
            prev_rec = loads(row_prev["record_json"])
            require(_t05b_archive_valid(prev_rec) and prev_rec.get("asset_id") == rec["asset_id"],
                    "conflicting existing archive row")
            rec = prev_rec
            replayed = True
        else:
            db.execute("INSERT INTO run_archives(project_id,run_id,arm,asset_id,record_json,record_digest,created_at) VALUES(?,?,?,?,?,?,?)",
                       (project_id, run_id, arm, rec["asset_id"], canonical(rec).decode("utf-8"),
                        rec["archive_receipt_digest"], time.time()))
    final_st = reg.status(project_id, rec["asset_id"])
    if final_st["availability"] != "LOCAL_BYTES_VERIFIED":
        raise StateConflict("registered archive artifact failed byte verification after write")
    return {**rec, "replayed": bool(replayed), "runnable": False, "training_authorized": False}


def _artifact_reload_probe(service, project_id, root, asset_id, prompt, *, mode="new_process",
                           expected_artifact_digest=None):
    service.store.project(project_id)
    root_path = service.asset(root)
    require(isinstance(asset_id, str) and _is_hex64(asset_id), "asset_id must be 64-hex")
    require(isinstance(prompt, str) and 0 < len(prompt.strip()) <= 512, "bounded prompt required")
    require(mode in ("new_process", "in_process"), "reload mode must be new_process or in_process")
    reg = service._artifact_index(project_id, str(root_path))
    require(any(r["asset_id"] == asset_id for r in reg.catalog(project_id)["records"]),
            "asset outside selected root")
    result = reg.reload_probe_checked_mode(project_id, asset_id, prompt, mode=mode,
                                           expected_artifact_digest=expected_artifact_digest)
    st = reg.status(project_id, asset_id)
    require(st["availability"] == "LOCAL_BYTES_VERIFIED", "artifact bytes changed after reload")
    return {
        "scope": "ARTIFACT_RELOAD_PROBE", "project_id": project_id, "root": str(root_path.resolve()),
        "mode": result["mode"], "process_isolated": result["process_isolated"],
        "server_pid": result["server_pid"], "child_pid": result["child_pid"], "exit_code": result["exit_code"],
        "availability": st["availability"], "asset_id": asset_id, "artifact_digest": result["artifact_digest"],
        "receipt": result["receipt"], "receipt_digest": result["receipt"]["receipt_digest"],
        "lineage": reg.lineage(project_id, asset_id),
        "selected_model_qualified": False, "base_replaced": False, "replaces_base": False,
        "scientific_adoption": "NOT_DETERMINED", "runnable": False, "training_authorized": False,
    }


PARAMETER_EVIDENCE_SCOPE = "STUDIO_PARAMETER_EVIDENCE_RECEIPT_T06B"
PARAMETER_EVIDENCE_VERSION = "t06b-persisted-evidence-v1"
_T06B_CONDITION_NAMES = ("model", "directions", "backend", "data_distribution", "budget")
_T06B_ENVELOPE_ALLOWED = {
    "scope", "schema_version", "project_id", "run_id", "origin", "provenance", "synthetic",
    "method", "template_id", "conditions", "model", "directions", "backend", "data_distribution",
    "budget", "seed", "parameters", "execution", "evaluation", "outcome", "adoption", "notes",
    "training_receipt_digest", "source", "evidence_receipt_digest",
}
_T06B_REPLAY_ALLOWED = {
    "conditions", "proposal", "template_id", "base_overrides", "overrides", "version",
    "model_ref", "data_refs",
}
_T06B_FORBIDDEN_CLIENT_KEYS = {
    "trusted_receipts", "structured_records", "structured_experiences", "records", "receipts",
    "allow_synthetic_fixtures", "historical_records", "runnable", "training_authorized",
    "training_admission_granted", "run_authorized", "execution_authorized", "verified_runnable",
    "selected_model_qualified", "auto_execute", "auto_apply", "authority", "prior_preflight",
}


def _t06b_reject_extra(extra):
    if extra:
        forbidden = sorted(_T06B_FORBIDDEN_CLIENT_KEYS & {str(k) for k in extra})
        detail = (" (forbidden client trusted_receipts/structured_records/authority keys: " + ", ".join(forbidden) + ")"
                  if forbidden else "")
        raise ValueError("unsupported parameter-advisor request fields: " + ", ".join(sorted(str(k) for k in extra)) + detail)


def _t06b_evidence_dir(service, project_id):
    root = Path(service.root).resolve()
    d = (root / "parameter-evidence" / str(project_id)).resolve()
    require(d.parent == (root / "parameter-evidence").resolve(), "invalid project evidence directory")
    return d


def build_parameter_evidence_receipt(project_id, *, run_id, seed, parameters, execution,
                                     evaluation, outcome, conditions=None, model=None,
                                     directions=None, backend=None, data_distribution=None,
                                     budget=None, origin="LOCAL", provenance=None,
                                     method="lora_sft", template_id=None, adoption=None,
                                     notes=None, training_receipt_digest=None, source=None,
                                     synthetic=False):
    """Pure builder for a canonical persisted run/evaluation evidence envelope.

    Seals the envelope with evidence_receipt_digest. Trust still requires the
    server-side store path (persist_parameter_evidence_receipt on ApplicationService)
    plus advise_parameters trusted_receipt cross-verification for LOCAL_RUN records.
    """
    vals = {"model": model, "directions": directions, "backend": backend,
            "data_distribution": data_distribution, "budget": budget}
    if conditions is not None:
        require(isinstance(conditions, dict), "conditions must be an object")
        bad = sorted(str(k) for k in set(conditions) - set(_T06B_CONDITION_NAMES))
        require(not bad, "unknown advisor condition fields: " + ", ".join(bad))
        for k in _T06B_CONDITION_NAMES:
            if vals[k] is None:
                vals[k] = conditions.get(k)
            elif conditions.get(k) is not None:
                require(vals[k] == conditions[k], "conflicting condition field " + k)
    body = {
        "scope": PARAMETER_EVIDENCE_SCOPE, "schema_version": PARAMETER_EVIDENCE_VERSION,
        "project_id": project_id, "run_id": run_id, "origin": origin,
        "provenance": provenance or ("LOCAL_RUN" if origin == "LOCAL" else "EXTERNAL_IMPORT"),
        "synthetic": synthetic, "method": method, "seed": seed,
        "parameters": _jsonable(parameters), "execution": _jsonable(execution),
        "evaluation": _jsonable(evaluation), "outcome": outcome,
    }
    if all(vals[k] is not None for k in _T06B_CONDITION_NAMES):
        body["conditions"] = _jsonable({k: vals[k] for k in _T06B_CONDITION_NAMES})
    for k, v in (("template_id", template_id), ("adoption", adoption), ("notes", notes),
                 ("training_receipt_digest", training_receipt_digest), ("source", source)):
        if v is not None:
            body[k] = _jsonable(v)
    body = _jsonable(body)
    return {**body, "evidence_receipt_digest": digest(body)}


def _t06b_validate_evidence_envelope(env, project_id):
    from ..contracts.experience import (
        validate_structured_experience, normalize_advisor_conditions, build_trusted_receipt,
    )
    require(isinstance(env, dict), "evidence envelope must be an object")
    extra = sorted(str(k) for k in set(env) - _T06B_ENVELOPE_ALLOWED)
    require(not extra, "unknown envelope fields: " + ", ".join(extra))
    require(env.get("scope") == PARAMETER_EVIDENCE_SCOPE, "evidence envelope scope mismatch")
    require(env.get("schema_version") == PARAMETER_EVIDENCE_VERSION,
            "evidence envelope schema_version mismatch")
    require(env.get("project_id") == project_id, "evidence envelope project_id mismatch")
    run_id = env.get("run_id")
    require(isinstance(run_id, str) and 0 < len(run_id.strip()) <= 128 and "\x00" not in run_id,
            "evidence envelope run_id invalid")
    if "synthetic" in env:
        require(type(env["synthetic"]) is bool, "envelope synthetic must be a bool")
    tr_digest = env.get("training_receipt_digest")
    require(tr_digest is None or _is_hex64(tr_digest), "training_receipt_digest must be 64-hex")
    claimed = env.get("evidence_receipt_digest")
    require(_is_hex64(claimed), "evidence_receipt_digest must be 64-hex")
    body = {k: v for k, v in env.items() if k != "evidence_receipt_digest"}
    require(digest(body) == claimed, "evidence_receipt_digest mismatch (tampered persisted envelope)")

    raw_source = env.get("source")
    src = {"run_id": run_id}
    if raw_source is not None:
        require(isinstance(raw_source, dict), "envelope source must be an object")
        allowed_src = {"run_id", "plan_digest", "snapshot_digest", "comparison_report_digest"}
        bad_src = sorted(str(k) for k in set(raw_source) - allowed_src)
        require(not bad_src, "envelope source has forbidden fields: " + ", ".join(bad_src))
        if raw_source.get("run_id") is not None:
            require(raw_source["run_id"] == run_id, "envelope source.run_id differs from run_id")
        for dk in ("plan_digest", "snapshot_digest", "comparison_report_digest"):
            if raw_source.get(dk) is not None:
                require(_is_hex64(raw_source[dk]), "invalid source." + dk)
                src[dk] = raw_source[dk]

    cdict = env.get("conditions")
    if cdict is not None:
        require(isinstance(cdict, dict), "envelope conditions must be an object")
        bad_c = sorted(str(k) for k in set(cdict) - set(_T06B_CONDITION_NAMES))
        require(not bad_c, "unknown envelope condition fields: " + ", ".join(bad_c))
    vals = {}
    for k in _T06B_CONDITION_NAMES:
        kv = env.get(k)
        cv = cdict.get(k) if isinstance(cdict, dict) else None
        if kv is not None and cv is not None:
            require(kv == cv, "conflicting envelope condition field " + k)
        vals[k] = kv if kv is not None else cv
        require(vals[k] is not None, "envelope missing condition field " + k)
    q_rec = normalize_advisor_conditions(**vals)

    origin = env.get("origin") or "LOCAL"
    provenance = env.get("provenance") or ("LOCAL_RUN" if origin == "LOCAL" else "EXTERNAL_IMPORT")
    rec = {
        "schema_version": "structured-experience-v1", "origin": origin, "provenance": provenance,
        "method": env.get("method") or "lora_sft", **q_rec,
        "seed": env.get("seed"), "parameters": env.get("parameters"),
        "execution": env.get("execution"), "evaluation": env.get("evaluation"),
        "outcome": env.get("outcome"), "source": src,
    }
    for k in ("template_id", "adoption", "notes"):
        if env.get(k) is not None:
            rec[k] = env[k]
    row = validate_structured_experience(rec)
    record = row.to_dict()
    tr = None
    if origin == "LOCAL" and provenance == "LOCAL_RUN":
        tr = build_trusted_receipt(record, run_id=run_id, training_receipt_digest=tr_digest)
    meta = {
        "run_id": run_id, "origin": origin, "provenance": provenance,
        "record_digest": row.record_digest, "evidence_receipt_digest": claimed,
        "synthetic": bool(env.get("synthetic", False)), "verified_receipt_digest": tr["receipt_digest"] if tr else None,
    }
    return record, meta, tr


def _t06b_load_project_evidence(service, project_id):
    ev_dir = _t06b_evidence_dir(service, project_id)
    records, tr_map, items, rejected = [], {}, [], []
    scanned = 0
    if ev_dir.is_dir():
        all_files = sorted(p for p in ev_dir.glob("*.json"))
        require(len(all_files) <= 2000,
                "parameter evidence file count " + str(len(all_files)) +
                " exceeds maximum 2000; refusing truncated evidence load (fail closed)")
        files = all_files
        scanned = len(files)
        for p in files:
            try:
                env = _read_canonical_json(p, max_bytes=2 * 1024 * 1024, inside=ev_dir)
                record, meta, tr = _t06b_validate_evidence_envelope(env, project_id)
                items.append({"record": record, "meta": meta, "trusted_receipt": tr})
                if tr is not None:
                    tr_map[tr["receipt_digest"]] = tr
            except Exception as exc:
                rejected.append({"file": p.name, "error": type(exc).__name__,
                                 "reason": str(exc)[:240]})
    items.sort(key=lambda x: (x["meta"]["record_digest"], x["meta"]["evidence_receipt_digest"]))
    # Deduplicate identical records while keeping every distinct source record visible.
    seen_rec = set()
    dedup_items = []
    for item in items:
        rd = item["meta"]["record_digest"]
        if rd not in seen_rec:
            seen_rec.add(rd)
            dedup_items.append(item)
    records = [it["record"] for it in dedup_items]
    trusted = [tr_map[k] for k in sorted(tr_map)]
    return dedup_items, records, trusted, {
        "directory": "parameter-evidence/" + str(project_id), "scanned_files": scanned,
        "accepted_envelope_count": len(items), "accepted_record_count": len(records),
        "trusted_receipt_count": len(trusted),
        "trusted_receipt_digests": [t["receipt_digest"] for t in trusted],
        "synthetic_persisted_record_count": sum(1 for it in dedup_items if it["meta"]["synthetic"]),
        "contains_synthetic_persisted_receipts": any(it["meta"]["synthetic"] for it in dedup_items),
        "rejected_receipt_count": len(rejected), "rejected_receipts": rejected,
        "client_trusted_receipts_accepted": False, "client_structured_records_accepted": False,
        "synthetic_fixture_admission_enabled": False,
        "source": "SERVICE_PERSISTED_RUN_EVALUATION_RECEIPTS_ONLY",
    }


def _t06b_df13_persisted_negative_risk(service, project_id):
    out = []
    try:
        with service.store._db() as db:
            rows = db.execute(
                "SELECT r.id FROM runs r JOIN plans p ON r.plan_id=p.id "
                "WHERE p.project_id=? ORDER BY r.rowid DESC LIMIT 200", (project_id,)).fetchall()
    except Exception:
        return out
    import hashlib
    for r in rows:
        try:
            rid = r["id"]
            lp = _run_dir_for(service, rid) / "ledger.json"
            if not lp.is_file() or lp.is_symlink():
                continue
            raw = lp.read_bytes()
            if not (0 < len(raw) <= 64 * 1024 * 1024):
                continue
            ledger = loads(raw.decode("utf-8"))
            comp = ledger.get("comparison") if isinstance(ledger, dict) else None
            if not isinstance(ledger, dict) or ledger.get("scope") != "DF13_MATCHED_ARMS_RUN":
                continue
            if not isinstance(comp, dict) or comp.get("scope") != "DATA_CONTRIBUTION_CANDIDATE":
                continue
            report_id = comp.get("report_id")
            if not _is_hex64(report_id) or digest({k: v for k, v in comp.items() if k != "report_id"}) != report_id:
                continue
            dev = comp.get("dev") if isinstance(comp.get("dev"), dict) else {}
            metrics = dev.get("metrics") if isinstance(dev.get("metrics"), dict) else {}
            deltas, sems = {}, {}
            for d, m in sorted(metrics.items()):
                if not isinstance(m, dict):
                    continue
                dc = m.get("candidate_minus_reference_chrfpp")
                if dc is None:
                    dc = m.get("delta_corpus_chrfpp")
                deltas[str(d)] = dc if type(dc) in (int, float) else None
                sems[str(d)] = m.get("candidate_semantic_status") if isinstance(m.get("candidate_semantic_status"), str) else None
            comparable = comp.get("comparable") if type(comp.get("comparable")) is bool else False
            non_positive = (not comparable) or (not deltas) or any(v is None or v <= 0 for v in deltas.values())
            if not non_positive:
                continue
            out.append({
                "run_id": rid, "source_kind": "PERSISTED_DF13_NEGATIVE_LEDGER",
                "ledger_sha256": hashlib.sha256(raw).hexdigest(),
                "comparison_report_id": report_id, "comparable": comparable,
                "direction_deltas": deltas, "candidate_semantic_status": sems,
                "outcome": "NEGATIVE", "is_df13_negative": True,
                "role": "RISK_AND_COUNTEREXAMPLE_ONLY", "numeric_suggestion_allowed": False,
            })
        except Exception:
            continue
    return out


def _t06b_prepare_proposal(service, project_id, *, proposal, template_id, base_overrides,
                           overrides, version, model_ref, data_refs):
    from ..contracts.studio import resolve_template
    for label, m in (("base_overrides", base_overrides), ("overrides", overrides)):
        require(m is None or type(m) is dict, label + " must be a dict or None")
    _studio_validate_bindings(service, project_id, model_ref=model_ref, data_refs=data_refs)
    _studio_check_binding_claims(overrides, "overrides")
    _studio_check_binding_claims(base_overrides, "base_overrides")

    if proposal is None:
        tid = template_id or "teacher-assisted-lora"
        require(isinstance(tid, str) and bool(tid.strip()), "template_id must be a non-empty string")
        merged_ov = {**(base_overrides or {}), **(overrides or {})}
        res = resolve_template(tid, merged_ov, version=version, model_ref=model_ref, data_refs=data_refs)
        return res.to_dict(), {}

    require(isinstance(proposal, dict), "proposal must be a JSON object")
    for pk in ("project_id", "service_project_id"):
        if proposal.get(pk) is not None:
            require(proposal[pk] == project_id, "proposal project does not match route project")
    _studio_check_binding_claims(proposal.get("resource_bindings"), "proposal.resource_bindings")
    _studio_check_binding_claims(proposal.get("overrides"), "proposal.overrides")
    rb = proposal.get("resource_bindings") if isinstance(proposal.get("resource_bindings"), dict) else {}
    if isinstance(rb, dict) and (rb.get("model_ref") is not None or rb.get("data_refs") is not None):
        _studio_validate_bindings(service, project_id, model_ref=rb.get("model_ref"), data_refs=rb.get("data_refs"))

    snap_src = proposal["snapshot"] if isinstance(proposal.get("snapshot"), dict) else proposal
    if isinstance(snap_src.get("snapshot_digest"), str) and "template_id" in snap_src and "parameters" in snap_src:
        require(snap_src.get("runnable") is not True and snap_src.get("training_authorized") is not True,
                "proposal claims runnable/training_authorized")
        ptid = snap_src["template_id"]
        pb_ov = {**dict(snap_src.get("base_overrides") or {}), **dict(snap_src.get("overrides") or {})}
        prb = snap_src.get("resource_bindings") if isinstance(snap_src.get("resource_bindings"), dict) else {}
        res = resolve_template(ptid, pb_ov, version=snap_src.get("source_template_version"),
                               model_ref=prb.get("model_ref"), data_refs=prb.get("data_refs"))
        expected = res.to_dict()
        require(expected["snapshot_digest"] == snap_src["snapshot_digest"]
                and expected["parameters"] == snap_src["parameters"],
                "proposal snapshot_digest/parameters do not match canonical T01 resolution")
        return expected, {}

    # Goal proposal (plan_goal style with proposal_id self-digest).
    pid = proposal.get("proposal_id")
    require(isinstance(pid, str) and _is_hex64(pid), "proposal must be a T01 snapshot or digest-sealed goal proposal")
    require(proposal.get("runnable") is not True and proposal.get("training_authorized") is not True,
            "proposal claims runnable/training_authorized")
    require(digest({k: v for k, v in proposal.items() if k != "proposal_id"}) == pid,
            "proposal_id digest mismatch (tampered proposal)")
    replay_extra = {"template_id": template_id or "teacher-assisted-lora"}
    for k, v in (("base_overrides", base_overrides), ("overrides", overrides), ("version", version),
                 ("model_ref", model_ref), ("data_refs", data_refs)):
        if v is not None:
            replay_extra[k] = _jsonable(v)
    return loads(canonical(proposal).decode("utf-8")), replay_extra


def _t06b_resolve_conditions(loaded_items, *, conditions, model, directions, backend,
                             data_distribution, budget, run_id):
    from ..contracts.experience import normalize_advisor_conditions
    if run_id is not None:
        require(isinstance(run_id, str) and 0 < len(run_id.strip()) <= 128 and "\x00" not in run_id,
                "run_id must be a bounded non-empty string")
    vals = {"model": model, "directions": directions, "backend": backend,
            "data_distribution": data_distribution, "budget": budget}
    if conditions is not None:
        require(isinstance(conditions, dict), "conditions must be an object")
        bad = sorted(str(k) for k in set(conditions) - set(_T06B_CONDITION_NAMES))
        require(not bad, "unknown advisor condition fields: " + ", ".join(bad))
        for k in _T06B_CONDITION_NAMES:
            cv = conditions.get(k)
            if vals[k] is None:
                vals[k] = cv
            elif cv is not None:
                require(vals[k] == cv, "conflicting advisor condition field " + k)

    ref_rec = None
    if run_id is not None:
        for it in loaded_items:
            if it["record"]["source"].get("run_id") == run_id:
                ref_rec = it["record"]
                break
        require(ref_rec is not None,
                "no persisted run/evaluation evidence receipt found for run_id in this project")
    elif any(vals[k] is None for k in _T06B_CONDITION_NAMES) and loaded_items:
        ref_rec = loaded_items[0]["record"]

    if ref_rec is not None:
        for k in _T06B_CONDITION_NAMES:
            if vals[k] is None:
                vals[k] = loads(canonical(ref_rec[k]).decode("utf-8"))
    missing = [k for k in _T06B_CONDITION_NAMES if vals[k] is None]
    require(not missing,
            "missing advisor conditions (supply conditions or a persisted run_id carrying them): " + ", ".join(missing))
    return normalize_advisor_conditions(
        model=vals["model"], directions=vals["directions"], backend=vals["backend"],
        data_distribution=vals["data_distribution"], budget=vals["budget"])


def _t06b_build_advice(service, project_id, *, loaded_items, records, trusted, conditions, model,
                       directions, backend, data_distribution, budget, proposal, template_id,
                       base_overrides, overrides, version, model_ref, data_refs, run_id):
    from ..contracts.advisor import advise_parameters
    q = _t06b_resolve_conditions(
        loaded_items, conditions=conditions, model=model, directions=directions, backend=backend,
        data_distribution=data_distribution, budget=budget, run_id=run_id)
    canonical_proposal, replay_extra = _t06b_prepare_proposal(
        service, project_id, proposal=proposal, template_id=template_id, base_overrides=base_overrides,
        overrides=overrides, version=version, model_ref=model_ref, data_refs=data_refs)
    replay_kwargs = {"conditions": q, "proposal": canonical_proposal, **replay_extra}
    pure = advise_parameters(**replay_kwargs, structured_records=records,
                             trusted_receipts=trusted, allow_synthetic_fixtures=False)
    return pure, replay_kwargs


def _t06b_service_evidence_summary(service, project_id, load_summary, loaded_items, pure):
    import copy
    summary = load_summary
    summary = copy.deepcopy(summary)
    summary["df13_persisted_negative_risk"] = _t06b_df13_persisted_negative_risk(service, project_id)
    summary["df13_historical_risk_count"] = sum(
        1 for n in pure.get("risk_notes", []) if n.get("is_df13_negative") is True)
    summary["synthetic_persisted_receipts_are_model_recommendations"] = False
    n_syn = summary["synthetic_persisted_record_count"]
    if n_syn:
        disclosure = (
            f"Service evidence includes {n_syn} explicitly labeled SYNTHETIC persisted test receipt(s); "
            "they are synthetic persisted fixtures, NOT real model training measurements or real model "
            "recommendations. Numeric values still passed service trusted_receipt cross-verification only."
        )
    elif pure["state"] == "SUGGESTED":
        disclosure = (
            "Suggestions come from service-persisted local run/evaluation receipts verified against "
            "server-minted trusted receipts. Review sources, sample counts, counterexamples and uncertainty; "
            "application creates a new T01 snapshot and requires fresh preflight plus user run confirmation."
        )
    else:
        disclosure = (
            "Current persisted evidence has no verified comparable local positive support for suggestion: "
            "existing preset is retained and unsupported parameters are UNKNOWN. Historical, external and "
            "DF13 negative evidence explains risk/counterexamples only."
        )
    return summary, disclosure


def _studio_parameter_advice(service, project_id, *, conditions=None, model=None, directions=None,
                             backend=None, data_distribution=None, budget=None, proposal=None,
                             template_id="teacher-assisted-lora", base_overrides=None, overrides=None,
                             version=None, model_ref=None, data_refs=None, run_id=None, _extra=None):
    _t06b_reject_extra(_extra or {})
    service.store.project(project_id)
    loaded_items, records, trusted, load_summary = _t06b_load_project_evidence(service, project_id)
    pure, replay_kwargs = _t06b_build_advice(
        service, project_id, loaded_items=loaded_items, records=records, trusted=trusted,
        conditions=conditions, model=model, directions=directions, backend=backend,
        data_distribution=data_distribution, budget=budget, proposal=proposal, template_id=template_id,
        base_overrides=base_overrides, overrides=overrides, version=version, model_ref=model_ref,
        data_refs=data_refs, run_id=run_id)
    service_evidence, disclosure = _t06b_service_evidence_summary(service, project_id, load_summary, loaded_items, pure)
    # Pure advisor fields stay at top level (state/suggestions/preset_overrides/advice_digest...),
    # while replay context binds apply to the exact server-side computation.
    return _jsonable({
        **pure,
        "project_id": project_id,
        "proposal_snapshot": replay_kwargs["proposal"],
        "advice_context": replay_kwargs,
        "service_evidence": service_evidence,
        "evidence_disclosure": disclosure,
        "client_trusted_receipts_accepted": False,
        "client_structured_records_accepted": False,
        "auto_executed": False, "runnable": False, "training_authorized": False,
    })


def _studio_parameter_suggestion_apply(service, project_id, *, accepted=False, suggestion_ids=None,
                                       suggestion_id=None, advice_digest=None, advice=None,
                                       advice_context=None, proposal=None, conditions=None, model=None,
                                       directions=None, backend=None, data_distribution=None, budget=None,
                                       template_id="teacher-assisted-lora", base_overrides=None,
                                       overrides=None, version=None, model_ref=None, data_refs=None,
                                       run_id=None, edited_overrides=None, prior_preflight_digest=None,
                                       run_preflight=False, _extra=None):
    from ..contracts.advisor import (
        apply_parameter_suggestion, apply_parameter_suggestions, verify_applied_preflight,
        describe_parameter_advisor,
    )
    _t06b_reject_extra(_extra or {})
    service.store.project(project_id)
    require(accepted is True, "explicit user acceptance (accepted=True) is required; suggestions never auto-apply")
    require(type(run_preflight) is bool, "run_preflight must be a bool")
    if advice is not None:
        require(isinstance(advice, dict), "advice must be an object when supplied")
        inner_digest = advice.get("advice_digest")
        if advice_digest is None:
            advice_digest = inner_digest
        elif inner_digest is not None:
            require(inner_digest == advice_digest, "conflicting advice_digest and advice.advice_digest")
    require(isinstance(advice_digest, str) and _is_hex64(advice_digest),
            "a valid 64-hex advice_digest from prior parameter advice is required")

    # Build replay kwargs from server-validated context only (never client advice suggestions/sources).
    if advice_context is not None:
        require(isinstance(advice_context, dict), "advice_context must be an object")
        bad_ctx = sorted(str(k) for k in set(advice_context) - _T06B_REPLAY_ALLOWED)
        require(not bad_ctx, "forbidden or unknown advice_context fields: " + ", ".join(bad_ctx))
        ctx_conditions = advice_context.get("conditions")
        require(isinstance(ctx_conditions, dict), "advice_context requires conditions")
        ctx_proposal = advice_context.get("proposal")
        ctx = dict(advice_context, conditions=ctx_conditions, proposal=ctx_proposal)
        loaded_items, records, trusted, load_summary = _t06b_load_project_evidence(service, project_id)
        q = _t06b_resolve_conditions(
            loaded_items, conditions=ctx_conditions, model=None, directions=None, backend=None,
            data_distribution=None, budget=None, run_id=None)
        canonical_proposal, replay_extra = _t06b_prepare_proposal(
            service, project_id, proposal=ctx.get("proposal"),
            template_id=ctx.get("template_id") or "teacher-assisted-lora",
            base_overrides=ctx.get("base_overrides"), overrides=ctx.get("overrides"),
            version=ctx.get("version"), model_ref=ctx.get("model_ref"), data_refs=ctx.get("data_refs"))
        replay_kwargs = {"conditions": q, "proposal": canonical_proposal}
        # Preserve goal-proposal extras deterministically from validated context only.
        if "snapshot_digest" not in canonical_proposal and "snapshot" not in canonical_proposal:
            for k in ("template_id", "base_overrides", "overrides", "version", "model_ref", "data_refs"):
                if ctx.get(k) is not None:
                    replay_kwargs[k] = replay_extra.get(k, ctx.get(k))
        # If caller also supplies explicit proposal/conditions alongside advice_context,
        # they must agree (never silently ignore conflicting caller intent).
        if proposal is not None:
            explicit_prop, _ = _t06b_prepare_proposal(
                service, project_id, proposal=proposal, template_id=template_id,
                base_overrides=base_overrides, overrides=overrides, version=version,
                model_ref=model_ref, data_refs=data_refs)
            require(canonical(explicit_prop) == canonical(canonical_proposal),
                    "explicit proposal conflicts with advice_context proposal")
        if conditions is not None or model is not None or directions is not None or backend is not None or data_distribution is not None or budget is not None:
            q_explicit = _t06b_resolve_conditions(
                loaded_items, conditions=conditions, model=model, directions=directions, backend=backend,
                data_distribution=data_distribution, budget=budget, run_id=run_id)
            require(q_explicit == q, "explicit conditions conflict with advice_context conditions")
        from ..contracts.advisor import advise_parameters
        current_advice = advise_parameters(**replay_kwargs, structured_records=records,
                                           trusted_receipts=trusted, allow_synthetic_fixtures=False)
    else:
        loaded_items, records, trusted, load_summary = _t06b_load_project_evidence(service, project_id)
        current_advice, replay_kwargs = _t06b_build_advice(
            service, project_id, loaded_items=loaded_items, records=records, trusted=trusted,
            conditions=conditions, model=model, directions=directions, backend=backend,
            data_distribution=data_distribution, budget=budget, proposal=proposal, template_id=template_id,
            base_overrides=base_overrides, overrides=overrides, version=version, model_ref=model_ref,
            data_refs=data_refs, run_id=run_id)

    if current_advice["advice_digest"] != advice_digest:
        raise StateConflict("advice_digest does not match current persisted evidence and proposal; re-run parameter advice")

    sids = []
    if suggestion_ids is not None:
        require(isinstance(suggestion_ids, (list, tuple)), "suggestion_ids must be a list of strings")
        for sid in suggestion_ids:
            require(isinstance(sid, str) and bool(sid.strip()), "suggestion_ids entries must be non-empty strings")
            if sid not in sids:
                sids.append(sid)
    if suggestion_id is not None:
        require(isinstance(suggestion_id, str) and bool(suggestion_id.strip()),
                "suggestion_id must be a non-empty string")
        if suggestion_id not in sids:
            sids.append(suggestion_id)
    require(bool(sids), "explicit non-empty suggestion_ids selection is required; never auto-applied")
    require(current_advice["state"] == "SUGGESTED" and bool(current_advice["suggestions"]),
            "parameter advice state is UNKNOWN (preset retained); no numeric suggestion may be applied")

    edited = {} if edited_overrides is None else edited_overrides
    require(isinstance(edited, dict), "edited_overrides must be an object or None")
    editable_names = list(describe_parameter_advisor()["editable_parameters"])
    selected_items = [s for s in current_advice["suggestions"] if s["suggestion_id"] in sids]
    require(len(selected_items) == len(sids), "unknown suggestion_id for this server-recomputed advice report")
    selected_fields = {s["field"] for s in selected_items}
    for f, v in edited.items():
        require(f in editable_names, f"edited field {f!r} is not a T01 editable parameter")
        require(f in selected_fields, f"edited field {f!r} must belong to a selected suggestion")
        require(type(v) in (int, float), f"edited_overrides.{f} must be a number")

    apply_advice = loads(canonical(current_advice).decode("utf-8"))
    user_edited_fields = []
    if edited:
        for item in apply_advice["suggestions"]:
            f = item.get("field")
            if item.get("suggestion_id") in sids and f in edited:
                nv = edited[f]
                if nv != item["value"]:
                    item["value"] = nv
                    item["suggested_value"] = nv
                    item["overrides"] = {f: nv}
                    item["explanation"] = str(item.get("explanation", "")) + " Value explicitly edited by user before apply."
                    user_edited_fields.append(f)
        apply_advice["advice_digest"] = digest({k: v for k, v in apply_advice.items() if k != "advice_digest"})
    user_edited_fields = sorted(set(user_edited_fields))

    prior_pf = None
    if prior_preflight_digest is not None:
        require(_is_hex64(prior_preflight_digest), "prior_preflight_digest must be 64-hex")
        rec = _load_issued_preflight(service, prior_preflight_digest)
        require(rec.get("project_id") == project_id, "prior preflight belongs to another project")
        prior_pf = rec["receipt"]

    proposal_arg = replay_kwargs["proposal"]
    proposal_bytes_before = canonical(proposal_arg)
    if len(sids) == 1:
        applied = apply_parameter_suggestion(
            proposal_arg, apply_advice, sids[0], accepted=True, prior_preflight=prior_pf, project_id=project_id)
    else:
        applied = apply_parameter_suggestions(
            proposal_arg, apply_advice, suggestion_ids=sids, accepted=True,
            prior_preflight=prior_pf, project_id=project_id)
    require(canonical(proposal_arg) == proposal_bytes_before, "original proposal bytes were mutated")
    require(applied["original_proposal_preserved"] is True, "contract did not preserve original proposal")

    fresh_pf, fresh_pf_check = None, None
    if run_preflight:
        sk = applied["preflight_request"]["studio_kwargs"]
        fresh_pf = service.studio_plan_preflight(
            project_id, sk["template_id"], sk.get("overrides"), version=sk.get("version"),
            model_ref=sk.get("model_ref"), data_refs=sk.get("data_refs"),
            expected_snapshot_digest=sk.get("expected_snapshot_digest"))
        fresh_pf_check = verify_applied_preflight(applied, fresh_pf)

    return _jsonable({
        **applied,
        "applied_result": applied,  # intact pure contract receipt (applied_digest self-consistent; applied stays bool True)
        "project_id": project_id,
        "advice_digest": advice_digest,  # original reviewed server advice digest
        "applied_advice_digest": apply_advice["advice_digest"],
        "server_rederived_advice_digest": current_advice["advice_digest"],
        "advice_digest_verified": True,
        "user_edited_fields": user_edited_fields,
        "proposal": proposal_arg,
        "proposal_immutable_verified": True,
        "fresh_preflight": fresh_pf,
        "fresh_preflight_check": fresh_pf_check,
        "preflight_instruction": (
            "Prior preflight is invalidated for this new snapshot. Run service.studio_plan_preflight "
            "(or POST .../studio/plan-preflight with preflight_request.studio_kwargs) for a fresh observation; "
            "even PLANNABLE never authorizes a run without explicit user run confirmation and admission."
        ),
        "client_trusted_receipts_accepted": False,
        "client_structured_records_accepted": False,
        "auto_executed": False, "auto_execute": False, "runnable": False,
        "training_authorized": False, "training_admission_granted": False,
        "fresh_preflight_required": True, "requires_fresh_preflight": True,
    })


if __name__ == "__main__":
    raise SystemExit(_worker_main(sys.argv[1:]))
