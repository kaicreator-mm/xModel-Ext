"""Real Chromium journey for R6 04A-04C method and evaluation forms."""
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
    console, errors, failures = [], [], []
    checks = []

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
        page.get_by_label("项目名称").fill("R6 方法评测浏览器样例")
        page.get_by_label("特化领域").fill("手机中缅离线翻译")
        page.get_by_role("button", name="创建并进入工作台").click()
        page.get_by_role("menuitem", name="训练模板").click()
        page.get_by_label("方法来源").fill("lora_sft")
        page.get_by_role("button", name="生成有来源草案").click()
        page.get_by_text("后端配置编译", exact=True).wait_for(timeout=15000)
        check("method-eight-dimensions", page.get_by_role("tab", name="目标").count() == 1 and page.get_by_role("tab", name="后端").count() == 1)
        page.get_by_role("button", name="编译 EffectiveConfig").click()
        page.get_by_text("实际参数、trace 与资源范围", exact=False).wait_for(timeout=15000)
        check("effective-config-real", page.get_by_text("transformers_trl", exact=False).count() >= 1)
        page.get_by_role("button", name="保存到 Chat").first.click()
        page.get_by_text("Chat 草案 revision", exact=False).wait_for()
        check("method-chat-persisted", page.get_by_text("确认不代表执行授权", exact=False).count() >= 1)
        page.get_by_role("button", name="定义评测方式").click()
        page.get_by_text("保存独立协议版本", exact=False).wait_for(timeout=15000)
        page.get_by_role("button", name="保存独立协议版本").click()
        page.get_by_text("协议 revision 1", exact=False).wait_for()
        check("protocol-version-persisted", page.get_by_text("未替换任何模型", exact=False).count() == 1)
        page.screenshot(path=str(out / "templates-1280.png"), full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(300)
        page.screenshot(path=str(out / "templates-390.png"), full_page=True)
        check("mobile-width", page.evaluate("document.documentElement.scrollWidth") <= 390)
        check("no-page-errors", not errors, errors)
        check("no-console-errors", not console, console)
        check("no-request-failures", not failures, failures)
        browser.close()
    report = {"schema": "xmodel.r6.method-browser.v1", "state": "PASS", "checks": checks,
              "console_errors": console, "page_errors": errors, "request_failures": failures,
              "gpu": "NOT_RUN", "drive": "NOT_RUN", "model_quality": "NOT_RUN"}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"state": "PASS", "checks": len(checks), "output": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    raise SystemExit(main())
