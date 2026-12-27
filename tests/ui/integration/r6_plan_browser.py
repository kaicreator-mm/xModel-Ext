"""Real Chromium journey for R6 05C plan preview, confirmation and seed invalidation."""
import argparse
import json
import os
import re
from pathlib import Path
from playwright.sync_api import sync_playwright
from xmodel_ext.contracts.template_graph import TemplateRevision


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:4173")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    console, errors, failures, checks = [], [], [], []
    run_responses = []

    def check(name, condition, detail=None):
        checks.append({"name": name, "state": "PASS" if condition else "FAIL", "detail": detail})
        if not condition:
            raise AssertionError(f"{name}: {detail}")

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROME_PATH", r"C:\Program Files\Google\Chrome\Application\chrome.exe"), headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.on("console", lambda message: console.append({"type": message.type, "text": message.text}) if message.type == "error" else None)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("requestfailed", lambda request: failures.append({"url": request.url, "failure": request.failure}) if request.failure != "net::ERR_ABORTED" else None)
        page.on("response", lambda response: run_responses.append(response) if response.request.method == "POST" and "/plans/" in response.url and response.url.endswith("/runs") else None)
        page.goto(args.url, wait_until="networkidle")
        page.get_by_label("项目名称").fill("R6 05C 浏览器计划预检")
        page.get_by_label("特化领域").fill("手机中缅离线翻译")
        page.get_by_role("button", name="创建并进入工作台").click()
        page.wait_for_function("location.hash.includes('/projects/')", timeout=15000)
        match = re.search(r"/projects/([a-f0-9]+)/", page.url)
        check("project-created", match is not None, page.url)
        project_id = match.group(1)
        template = TemplateRevision(
            project_id=project_id, template_id="browser-data-plan", revision=1,
            slots=[], nodes=[{"id": "gen", "kind": "capability", "capability": "data.custom.generate",
                              "input_ports": {}, "output_ports": {"candidate": {"type": "DatasetRevision"}},
                              "inputs": {}}],
            parameters={}, metadata={"task_type": "data"})
        saved = page.evaluate("""async ({projectId, body}) => {
          const response = await fetch(`/api/v1/projects/${projectId}/templates`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
          return {status:response.status, body:await response.json()};
        }""", {"projectId": project_id, "body": {"template": template.to_dict(), "expected_revision": 0}})
        check("template-registered", saved["status"] in (200, 201), saved)
        page.get_by_role("menuitem", name="执行计划").click()
        page.get_by_test_id("plan-05c-section").wait_for(timeout=20000)
        page.get_by_label("05C bindings JSON 草稿").fill(json.dumps({"task_type": "data", "template": template.ref}, ensure_ascii=False))
        page.get_by_test_id("plan-05c-apply-bindings").click()
        page.get_by_test_id("run-preflight-preview-btn").click()
        page.get_by_test_id("plan-digest-text").wait_for(timeout=20000)
        digest_0 = page.get_by_test_id("plan-digest-text").inner_text()
        check("preview-ready", page.get_by_text("READY", exact=True).count() >= 1 and page.get_by_test_id("run-preflight-blocker-alert").count() == 0, page.locator("body").inner_text()[-5000:])
        check("digest-present", len(digest_0) == 64)
        page.get_by_test_id("run-preflight-save-btn").click()
        page.get_by_label("确认当前预检计划").click()
        page.get_by_test_id("server-confirmation-tag").wait_for(timeout=20000)
        submit = page.get_by_test_id("run-preflight-submit-btn")
        check("explicit-confirmation-enables-submit", submit.is_enabled())
        submit.click()
        page.get_by_text("run_id:", exact=False).wait_for(timeout=20000)
        run_body = run_responses[-1].json() if run_responses else {}
        check("run-intent-hold", run_body.get("state") == "HOLD" and run_body.get("training_authorized") is False and run_body.get("runnable") is False and page.get_by_text("run_id:", exact=False).count() >= 1, run_body)
        page.get_by_label("覆盖 seed").fill("1")
        page.get_by_test_id("preflight-invalidation-notice").wait_for(timeout=10000)
        check("seed-edit-invalidates", not submit.is_enabled())
        page.get_by_test_id("run-preflight-preview-btn").click()
        page.wait_for_function("previous => document.querySelector('[data-testid=plan-digest-text]').textContent !== previous", arg=digest_0, timeout=20000)
        digest_1 = page.get_by_test_id("plan-digest-text").inner_text()
        check("seed-edit-new-digest", digest_1 != digest_0 and len(digest_1) == 64)
        page.get_by_test_id("run-preflight-save-btn").click()
        page.get_by_label("确认当前预检计划").click()
        page.get_by_test_id("server-confirmation-tag").wait_for(timeout=20000)
        check("reconfirmation-required-and-possible", submit.is_enabled())
        page.screenshot(path=str(out / "plans-1280.png"), full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(300)
        page.screenshot(path=str(out / "plans-390.png"), full_page=True)
        width = page.evaluate("document.documentElement.scrollWidth")
        offenders = page.evaluate("""() => [...document.querySelectorAll('body *')].map(e => {const r=e.getBoundingClientRect(); return {tag:e.tagName, cls:String(e.className).slice(0,100), text:(e.textContent||'').trim().slice(0,70), left:Math.round(r.left), right:Math.round(r.right), width:Math.round(r.width)}}).filter(x => (x.right > 391 || x.width > 390) && !['TABLE','THEAD','TBODY','TR','TD','TH'].includes(x.tag)).sort((a,b) => b.right-a.right).slice(0,20)""")
        check("mobile-width", width <= 390, {"width": width} if width <= 390 else {"width": width, "offenders": offenders})
        check("no-page-errors", not errors, errors)
        check("no-console-errors", not console, console)
        check("no-request-failures", not failures, failures)
        browser.close()
    report = {"schema": "xmodel.r6.plan-browser.v1", "state": "PASS", "checks": checks,
              "console_errors": console, "page_errors": errors, "request_failures": failures,
              "gpu": "NOT_RUN", "training": "NOT_RUN_HOLD_INTENT_ONLY", "model_quality": "NOT_RUN"}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({"state": "PASS", "checks": len(checks), "output": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    raise SystemExit(main())
