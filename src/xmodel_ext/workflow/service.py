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
        return self.plan_preflight(template_id=template_id,
            overrides={} if overrides is None else overrides,project_id=project_id,
            version=version,model_ref=model_ref,data_refs=data_refs,
            expected_snapshot_digest=expected_snapshot_digest,
            expected_plan_digest=expected_plan_digest)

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
    item.update(extra)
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
        "scope":PREFLIGHT_SCOPE,"version":PREFLIGHT_VERSION,"state":state,"plannable":state=="PLANNABLE",
        "plan_digest":n["plan_digest"],"plan_digest_basis":n["plan_digest_basis"],"plan_summary":n["summary"],
        "project_id":project_id,"plan_project":n["plan_project"],
        "template_id":n["template_id"],"version":n["template_version"],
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
        receipt["field_errors"]=_collect_field_errors(fields,n["config_errors"])
        receipt["fresh_preflight_required"]=True
    receipt["preflight_digest"]=digest(receipt)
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
    recomputed=digest({k:v for k,v in receipt.items() if k!="preflight_digest"})
    digest_ok=recomputed==receipt.get("preflight_digest")
    if not digest_ok:
        reasons.append("PREFLIGHT_RECEIPT_TAMPERED");changed_fields.append("receipt")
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
    if mpath is not None and bindings.get("model_content_digest"):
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
    strings=set()
    _studio_binding_strings(data_refs,strings)
    if _studio_foreign_dataset_versions(Path(service.root)/"dataset-registry.sqlite3",project_id,strings):
        raise FieldError("data_refs","dataset version belongs to another project",None,
                         code="CROSS_PROJECT_DATA_REFERENCE",allowed=[project_id])
