"""Real Chromium journey for R6 03D generation planning and honest HOLD execution."""
import argparse
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:4173")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    console, errors, failures, checks = [], [], [], []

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
        page.goto(args.url, wait_until="networkidle")
        page.get_by_label("项目名称").fill("R6 03D 浏览器生成规划")
        page.get_by_label("特化领域").fill("手机中缅离线翻译")
        page.get_by_role("button", name="创建并进入工作台").click()
        page.get_by_role("menuitem", name="数据集").click()
        page.get_by_text("03D 生成工作流 · Chat / 表单 → GenerationTemplate → FIT 候选版", exact=True).wait_for(timeout=20000)
        check("honest-default-teacher", page.get_by_text("无可用本地 teacher", exact=False).count() >= 1)
        page.get_by_placeholder("生成需求 brief").fill("医院预约与复诊场景中缅双语候选，保留金额、日期与否定")
        page.get_by_role("button", name="离线规划并保存 GenerationTemplate 版本").click()
        page.get_by_text("模板身份与校验", exact=False).wait_for(timeout=20000)
        check("template-and-dag-persisted", page.get_by_text("GenerationTemplate digest：", exact=False).count() == 1 and page.get_by_text("DAG digest：", exact=False).count() == 1)
        page.get_by_role("button", name="独立模板校验（digest 绑定）").click()
        page.get_by_text("最近校验：PASS", exact=False).wait_for(timeout=15000)
        check("template-validation", page.get_by_text("DAG 校验通过", exact=True).count() >= 1)
        page.get_by_text("显式批准本次离线候选生成", exact=False).click()
        page.get_by_role("button", name="批次执行 / 续跑受影响批次").click()
        page.get_by_text("HOLD ·", exact=False).wait_for(timeout=20000)
        check("hold-not-generated", page.get_by_text("candidate=None、version_id=None、executed=false，未伪造成已生成", exact=False).count() == 1)
        check("hold-reason", page.get_by_text("LOCAL_TEACHER_NOT_CONFIGURED", exact=False).count() >= 1)
        page.screenshot(path=str(out / "generation-1280.png"), full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(300)
        page.screenshot(path=str(out / "generation-390.png"), full_page=True)
        width = page.evaluate("document.documentElement.scrollWidth")
        offenders = page.evaluate("""() => [...document.querySelectorAll('body *')].map(e => {const r=e.getBoundingClientRect(); return {tag:e.tagName, cls:String(e.className).slice(0,120), text:(e.textContent||'').trim().slice(0,80), left:Math.round(r.left), right:Math.round(r.right), width:Math.round(r.width)}}).filter(x => x.right > 391 || x.width > 390).sort((a,b) => b.right-a.right).slice(0,20)""")
        check("mobile-width", width <= 390, {"width": width} if width <= 390 else {"width": width, "offenders": offenders})
        check("no-page-errors", not errors, errors)
        check("no-console-errors", not console, console)
        check("no-request-failures", not failures, failures)
        browser.close()
    report = {"schema": "xmodel.r6.generation-browser.v1", "state": "PASS", "checks": checks,
              "console_errors": console, "page_errors": errors, "request_failures": failures,
              "real_teacher_generation": "NOT_RUN_LOCAL_TEACHER_NOT_CONFIGURED", "gpu": "NOT_RUN",
              "drive": "NOT_RUN", "model_quality": "NOT_RUN"}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({"state": "PASS", "checks": len(checks), "output": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    raise SystemExit(main())
