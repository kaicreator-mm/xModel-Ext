"""Real browser acceptance against an already running native W01 service + Vite.

Run with a fresh isolated state root and explicitly approved synthetic fixture
directories. Requires an existing Playwright/Chromium installation. No browser or
model download. Do not run against an existing application workspace.
"""
import argparse
import json
import pathlib
import uuid


def ready_button(page,name):
    # AntD may prepend a loading icon to the accessible name during rerender.
    # Wait for the actual control, never force-click or bypass a disabled state.
    button=page.get_by_role("button",name=name)
    from playwright.sync_api import expect
    expect(button).to_be_visible()
    expect(button).to_be_enabled()
    return button


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--url",default="http://127.0.0.1:41782")
    p.add_argument("--data",required=True,help="approved synthetic JSONL fixture")
    p.add_argument("--empty-data",required=True,help="approved empty JSONL fixture")
    p.add_argument("--model-root",required=True,help="approved parent of a tiny local model")
    p.add_argument("--empty-model-root",required=True)
    p.add_argument("--denied-root",required=True)
    p.add_argument("--evidence",required=True)
    p.add_argument("--browser-executable")
    p.add_argument("--selection",action="store_true",help="exercise explicit M03 native pair selection")
    args=p.parse_args()
    from urllib.parse import urlsplit
    from playwright.sync_api import sync_playwright,expect
    u=urlsplit(args.url)
    assert u.scheme=="http" and u.hostname in {"127.0.0.1","localhost"},"loopback only"
    out=pathlib.Path(args.evidence)
    out.mkdir(parents=True,exist_ok=False)
    events=[]
    console=[]
    with sync_playwright() as pw:
        opts={"headless":True}
        if args.browser_executable:opts["executable_path"]=args.browser_executable
        browser=pw.chromium.launch(**opts)
        page=None
        try:
            page=browser.new_page(viewport={"width":1440,"height":1000})
            page.set_default_timeout(120000)
            page.on("pageerror",lambda e:events.append(str(e)))
            page.on("console",lambda m:console.append(m.type+": "+m.text) if m.type=="error" else None)
            page.goto(args.url)
            expect(page.get_by_text("服务已连接",exact=True)).to_be_visible()
            expect(page.get_by_text("暂无项目",exact=True)).to_be_visible()
            expect(page.get_by_text("GPU selected route not qualified",exact=False)).to_be_visible()
            page.screenshot(path=str(out/"initial.png"),full_page=True)
            name="native-ui-"+uuid.uuid4().hex[:8]
            page.get_by_label("项目名称").fill(name)
            page.get_by_label("特化领域").fill("synthetic engineering fixture")
            with page.expect_response(lambda r:r.url.endswith("/api/v1/projects") and r.request.method=="POST") as project_response:
                ready_button(page,"创建项目").click()
            assert project_response.value.status==201
            project=project_response.value.json()
            expect(page.get_by_role("cell",name=name,exact=True)).to_be_visible()
            ready_button(page,"打开").click()
            expect(page.get_by_text("本地模型发现",exact=True)).to_be_visible()
            page.screenshot(path=str(out/"project.png"),full_page=True)

            page.get_by_label("模型目录").fill(args.empty_model_root)
            with page.expect_response(lambda r:r.url.endswith("/models/scan")) as empty:
                ready_button(page,"扫描目录").click()
            assert empty.value.status==200 and empty.value.json()["records"]==[]
            expect(page.get_by_text("目录中没有发现模型",exact=True)).to_be_visible()
            page.screenshot(path=str(out/"models-empty.png"),full_page=True)

            page.get_by_label("模型目录").fill(args.model_root)
            with page.expect_response(lambda r:r.url.endswith("/models/scan")) as models:
                ready_button(page,"扫描目录").click()
            model_records=models.value.json()["records"]
            assert models.value.status==200 and len(model_records)==1 and model_records[0]["model_id"]=="tiny-local"
            expect(page.get_by_role("cell",name="tiny-local",exact=True)).to_be_visible()
            page.screenshot(path=str(out/"models.png"),full_page=True)

            page.get_by_label("模型目录").fill(args.denied_root)
            with page.expect_response(lambda r:r.url.endswith("/models/scan")) as denied:
                ready_button(page,"扫描目录").click()
            assert denied.value.status==400
            expect(page.get_by_text("HTTP 400",exact=False).first).to_be_visible()
            page.screenshot(path=str(out/"models-denied.png"),full_page=True)

            selection=None
            if args.selection:
                with page.expect_response(lambda r:r.url.endswith("/selection/evaluate"),timeout=120000) as evaluated:
                    ready_button(page,"实际评价候选模型").click()
                assessment=evaluated.value.json()
                assert evaluated.value.status==200 and assessment["state"]=="PAIR_CONFIRMATION_REQUIRED",assessment
                assert assessment["fixture_only"] and not assessment["training_authorized"]
                assert len(assessment["evidence"])==2
                page.get_by_role("combobox",name="候选教师学生组合").click()
                page.get_by_role("option",name="fixture-teacher → fixture-student").click()
                expect(page.get_by_role("button",name="确认选型")).to_be_disabled()
                page.get_by_role("checkbox",name="确认此工程模型组合").check()
                with page.expect_response(lambda r:r.url.endswith("/selection/confirm")) as chosen:
                    ready_button(page,"确认选型").click()
                selection=chosen.value.json()
                assert chosen.value.status==200 and not selection["application_runnable"],selection
                expect(page.get_by_text("已确认工程选型",exact=True)).to_be_visible()
                (out/"selection-assessment.json").write_text(json.dumps(assessment,ensure_ascii=False,indent=2))
                (out/"selection-confirmation.json").write_text(json.dumps(selection,ensure_ascii=False,indent=2))
                page.screenshot(path=str(out/"selection.png"),full_page=True)

            page.get_by_role("menuitem",name="数据管理").click()
            page.get_by_label("数据文件").fill(args.empty_data)
            with page.expect_response(lambda r:r.url.endswith("/data/preview")) as empty_data:
                ready_button(page,"预览数据").click()
            empty_data_status=empty_data.value.status
            if empty_data_status==200:
                assert empty_data.value.json()["preview"]["total"]==0
                expect(page.get_by_text("实际匹配 0 条",exact=False)).to_be_visible()
            else:
                assert empty_data_status==400,empty_data.value.text()
                expect(page.get_by_text("HTTP 400",exact=False).first).to_be_visible()
            page.screenshot(path=str(out/"data-empty.png"),full_page=True)

            page.get_by_label("数据文件").fill(args.data)
            with page.expect_response(lambda r:r.url.endswith("/data/preview")) as data:
                ready_button(page,"预览数据").click()
            assert data.value.status==200 and data.value.json()["preview"]["total"]>0
            expect(page.get_by_text("实际匹配",exact=False)).to_be_visible()
            page.screenshot(path=str(out/"data.png"),full_page=True)

            page.get_by_role("menuitem",name="特化配方").click()
            ready_button(page,"查看默认教师辅助 LoRA").click()
            expect(page.get_by_text("实际配方校验结果")).to_be_visible()
            page.get_by_label("LoRA Rank").fill("2")
            page.get_by_label("训练步数").fill("4")
            if not args.selection:
                page.get_by_label("生成 Token 上限").fill("3")
            page.get_by_label("学习率").fill("0.0002")
            with page.expect_response(lambda r:r.url.endswith("/engineering-fixture/plan"),timeout=120000) as plan_response:
                ready_button(page,"生成运行计划").click()
            plan=plan_response.value.json()
            assert plan_response.value.status==200 and plan["namespace"]=="engineering_fixture"
            assert plan["application_runnable"] is False and len(plan["stages"])==11
            assert plan["parameters"]["rank"]==2 and plan["parameters"]["max_steps"]==4
            assert plan["parameters"]["max_new_tokens"]==(4 if args.selection else 3) and plan["parameters"]["learning_rate"]==.0002
            if args.selection:assert plan["selection_id"]==selection["selection_id"]
            start=page.get_by_role("button",name="启动工程验证",exact=True)
            expect(start).to_be_disabled()
            page.get_by_role("checkbox",name="我确认执行微型合成 CPU 工程测试").check()
            expect(start).to_be_enabled()
            page.screenshot(path=str(out/"plan.png"),full_page=True)
            with page.expect_response(lambda r:r.url.endswith("/engineering-fixture") and r.request.method=="POST",timeout=180000) as started:
                start.click()
            run=started.value.json()
            assert started.value.status==200 and run["state"]=="COMPLETE",run
            assert len(run["stages"])==11 and run["plan_id"]==plan["plan_id"]
            with page.expect_response(lambda r:r.url.endswith("/engineering-fixture") and r.request.method=="POST",timeout=120000) as repeated:
                ready_button(page,"启动工程验证").click()
            assert repeated.value.status==200 and repeated.value.json()["id"]==run["id"]

            page.get_by_role("menuitem",name="运行管理").click()
            expect(page.get_by_text("COMPLETE",exact=True).first).to_be_visible()
            expect(page.get_by_text("已持久化阶段：11",exact=False)).to_be_visible()
            expect(page.get_by_text("外部中断运行的跨进程续跑接口尚未提供",exact=False)).to_be_visible()
            page.screenshot(path=str(out/"run.png"),full_page=True)
            reports={}
            stage_pages={"score_reference":"评价与对比","score_teacher":"评价与对比","compare":"评价与对比",
                         "reference_sft":"产物与经验","teacher_sft":"产物与经验","export":"产物与经验"}
            for stage,menu in stage_pages.items():
                page.get_by_role("menuitem",name=menu).click()
                row=page.get_by_role("row").filter(has=page.get_by_role("cell",name=stage,exact=True))
                with page.expect_response(lambda r:r.url.endswith("/stages/"+stage)) as result:
                    row.get_by_role("button",name="查看实际结果",exact=True).click()
                assert result.value.status==200
                body=result.value.json()
                assert body["stage_id"]==stage
                if stage=="compare":assert body["result"]["receipt"]["comparable"]
                if stage=="export":assert body["result"]["report"]["finite"]
                if stage in {"reference_sft","teacher_sft"}:
                    assert body["result"]["phase1"]["updates"]==[1,2]
                    assert body["result"]["phase2"]["updates"]==[3,4]
                    assert body["result"]["phase2"]["training_receipt"]["actual_updates"]==4
                reports[stage]=body
                (out/(stage+".json")).write_text(json.dumps(body,ensure_ascii=False,indent=2))
                page.screenshot(path=str(out/(stage+".png")),full_page=True)
            assert not events,events
            assert not any("rowKey" in message for message in console),console
            assert not any("404 (Not Found)" in message for message in console),console
            (out/"receipt.json").write_text(json.dumps({"project":project,"plan":plan,"run":run,
                "browser":browser.version,"page_errors":events,"console_errors":console,
                "scope":"engineering_fixture_only","selection":selection,"denied_root_http":400,"empty_model_count":0,
                "discovered_models":[r["model_id"] for r in model_records],"empty_data_http":empty_data_status,
                "data_preview_rows":data.value.json()["preview"]["total"],"viewed_stages":list(reports)},
                ensure_ascii=False,indent=2))
            print("BROWSER_NATIVE_WORKFLOW_PASS",run["id"],len(run["stages"]),flush=True)
        except Exception:
            if page is not None:
                page.screenshot(path=str(out/"failure.png"),full_page=True)
                (out/"failure.txt").write_text(page.locator("body").inner_text(),encoding="utf-8")
            raise
        finally:
            (out/"browser-events.json").write_text(json.dumps({"page_errors":events,"console_errors":console},
                ensure_ascii=False,indent=2))
            browser.close()


if __name__=="__main__":main()
