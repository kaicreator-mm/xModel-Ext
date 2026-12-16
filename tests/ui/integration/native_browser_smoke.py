"""Real browser acceptance against an already running native W01 service + Vite.

Run with a fresh isolated state root and explicitly approved synthetic fixture
directory. Requires an existing Playwright/Chromium installation. No browser or
model download. Do not run against an existing application workspace.
"""
import argparse
import json
import pathlib
import uuid

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--url",default="http://127.0.0.1:41782")
    p.add_argument("--data",required=True,help="approved synthetic JSONL fixture")
    p.add_argument("--empty-model-root",required=True)
    p.add_argument("--denied-root",required=True)
    p.add_argument("--evidence",required=True)
    p.add_argument("--browser-executable")
    args=p.parse_args()
    from urllib.parse import urlsplit
    from playwright.sync_api import sync_playwright,expect
    u=urlsplit(args.url)
    assert u.scheme=="http" and u.hostname in {"127.0.0.1","localhost"},"loopback only"
    out=pathlib.Path(args.evidence)
    out.mkdir(parents=True,exist_ok=False)
    events=[]
    with sync_playwright() as pw:
        opts={"headless":True}
        if args.browser_executable:opts["executable_path"]=args.browser_executable
        browser=pw.chromium.launch(**opts)
        try:
            page=browser.new_page(viewport={"width":1440,"height":1000})
            page.set_default_timeout(120000)
            page.on("pageerror",lambda e:events.append(str(e)))
            page.goto(args.url)
            expect(page.get_by_text("服务已连接",exact=True)).to_be_visible()
            expect(page.get_by_text("暂无项目",exact=True)).to_be_visible()
            name="native-ui-"+uuid.uuid4().hex[:8]
            page.get_by_label("项目名称").fill(name)
            page.get_by_label("特化领域").fill("synthetic engineering fixture")
            with page.expect_response(lambda r:r.url.endswith("/api/v1/projects") and r.request.method=="POST") as project_response:
                page.get_by_role("button",name="创建项目",exact=True).click()
            assert project_response.value.status==201
            project=project_response.value.json()
            expect(page.get_by_role("cell",name=name,exact=True)).to_be_visible()
            page.get_by_role("button",name="打开",exact=True).click()
            page.get_by_label("模型目录").fill(args.empty_model_root)
            with page.expect_response(lambda r:r.url.endswith("/models/scan")) as empty:
                page.get_by_role("button",name="扫描目录",exact=True).click()
            assert empty.value.status==200 and empty.value.json()["records"]==[]
            expect(page.get_by_text("目录中没有发现模型",exact=True)).to_be_visible()
            page.get_by_label("模型目录").fill(args.denied_root)
            with page.expect_response(lambda r:r.url.endswith("/models/scan")) as denied:
                page.get_by_role("button",name="扫描目录",exact=True).click()
            assert denied.value.status==400
            expect(page.get_by_text("HTTP 400",exact=False).first).to_be_visible()
            page.get_by_role("menuitem",name="数据管理").click()
            page.get_by_label("数据文件").fill(args.data)
            with page.expect_response(lambda r:r.url.endswith("/data/preview")) as data:
                page.get_by_role("button",name="预览数据",exact=True).click()
            assert data.value.status==200 and data.value.json()["preview"]["total"]>0
            expect(page.get_by_text("实际匹配",exact=False)).to_be_visible()
            page.get_by_role("menuitem",name="特化配方").click()
            page.get_by_role("button",name="查看默认教师辅助 LoRA").click()
            expect(page.get_by_text("实际配方校验结果")).to_be_visible()
            with page.expect_response(lambda r:r.url.endswith("/engineering-fixture/plan"),timeout=120000) as plan_response:
                page.get_by_role("button",name="生成运行计划",exact=True).click()
            plan=plan_response.value.json()
            assert plan_response.value.status==200 and plan["namespace"]=="engineering_fixture"
            assert plan["application_runnable"] is False and len(plan["stages"])==11
            start=page.get_by_role("button",name="启动工程验证",exact=True)
            expect(start).to_be_disabled()
            page.get_by_role("checkbox",name="我确认执行微型合成 CPU 工程测试").check()
            with page.expect_response(lambda r:r.url.endswith("/engineering-fixture") and r.request.method=="POST",timeout=180000) as started:
                start.click()
            run=started.value.json()
            assert started.value.status==200 and run["state"]=="COMPLETE",run
            assert len(run["stages"])==11 and run["plan_id"]==plan["plan_id"]
            page.get_by_role("menuitem",name="运行管理").click()
            expect(page.get_by_text("COMPLETE",exact=True).first).to_be_visible()
            expect(page.get_by_text("已持久化阶段：11",exact=False)).to_be_visible()
            for stage in ("compare","export"):
                page.get_by_role("menuitem",name="评价与对比" if stage=="compare" else "产物与经验").click()
                row=page.get_by_role("row").filter(has=page.get_by_role("cell",name=stage,exact=True))
                with page.expect_response(lambda r:r.url.endswith("/stages/"+stage)) as result:
                    row.get_by_role("button",name="查看实际结果",exact=True).click()
                assert result.value.status==200
                body=result.value.json()
                assert body["stage_id"]==stage
                assert body["result"]["receipt"]["comparable"] if stage=="compare" else body["result"]["report"]["finite"]
                (out/(stage+".json")).write_text(json.dumps(body,ensure_ascii=False,indent=2))
                page.screenshot(path=str(out/(stage+".png")),full_page=True)
            assert not events,events
            (out/"receipt.json").write_text(json.dumps({"project":project,"plan":plan,"run":run,
                "browser":browser.version,"page_errors":events,"scope":"engineering_fixture_only",
                "denied_root_http":400,"empty_model_count":0,"data_preview_rows":data.value.json()["preview"]["total"]},ensure_ascii=False,indent=2))
            print("BROWSER_NATIVE_WORKFLOW_PASS",run["id"],len(run["stages"]),flush=True)
        finally:
            browser.close()

if __name__=="__main__":main()
