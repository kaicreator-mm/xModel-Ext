"""Local application service used by both HTTP and CLI."""
from pathlib import Path
from ..contracts import require, teacher_assisted_lora, RecipeDefinition, loads
from ..models.registry import register_local, discover_local
from ..data.inventory import import_jsonl, preview
from .state import StateStore


class ApplicationService:
    def __init__(self, state_root, *, approved_roots=()):
        root=Path(state_root).expanduser().resolve()
        root.mkdir(parents=True,exist_ok=True)
        self.root=root
        self.approved_roots=tuple(Path(p).expanduser().resolve(strict=True) for p in approved_roots)
        require(all(p.is_dir() for p in self.approved_roots),"approved roots must be directories")
        self.store=StateStore(root/"workspace.sqlite3")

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
                                "recipes":"SUPPORTED","generation":"PENDING","runs":"PENDING",
                                "evaluation":"PENDING","artifacts":"PENDING",
                                "pruning":"UNSUPPORTED","quantization":"UNSUPPORTED"}}

    def create_project(self,name,domain):
        return self.store.create_project(name,domain)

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

    def _dataset_registry(self,project_id):
        self.store.project(project_id)
        from ..data.registry import DatasetRegistry
        return DatasetRegistry(self.root/"dataset-registry.sqlite3",self.root/"dataset-candidates")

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
                "runnable":False}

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
        root=(self.root/"runs"/row["id"]).resolve(strict=True)
        require(root.is_relative_to(self.root),"run root drift")
        path=(root/receipt["path"]).resolve(strict=True)
        require(path.is_relative_to(root) and path.is_file(),"stage artifact unavailable")
        raw=path.read_bytes()
        require(len(raw)==receipt["bytes"] and hashlib.sha256(raw).hexdigest()==receipt["sha256"],"stage artifact changed")
        return {"stage_id":stage_id,"receipt":receipt,"result":loads(raw.decode())}

    def run_status(self,run_id):
        self.store.reconcile()
        return self.store.run(run_id)

    def cancel_run(self,run_id):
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
