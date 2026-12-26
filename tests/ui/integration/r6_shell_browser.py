"""Real Chromium smoke for the R6 formal shell; no mocked service or GPU claim."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:4173")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    console = []
    page_errors = []
    request_failures = []
    checks = []

    def check(name, condition, detail=None):
        checks.append({"name": name, "state": "PASS" if condition else "FAIL", "detail": detail})
        if not condition:
            raise AssertionError(f"{name}: {detail}")

    with sync_playwright() as p:
        executable = os.environ.get("CHROME_PATH", r"C:\Program Files\Google\Chrome\Application\chrome.exe")
        browser = p.chromium.launch(executable_path=executable, headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.on("console", lambda message: console.append({"type": message.type, "text": message.text}) if message.type in ("error", "warning") else None)
        page.on("pageerror", lambda error: page_errors.append(str(error)))
        page.on("requestfailed", lambda request: request_failures.append({"url": request.url, "failure": request.failure}))
        page.goto(args.url, wait_until="networkidle")
        check("home-five-entries", all(page.get_by_role("menuitem", name=name).count() == 1 for name in ("模型库", "数据集", "训练模板", "执行计划", "训练环境")))
        check("empty-project-home", page.get_by_text("请先创建或选择项目").count() >= 1)
        page.get_by_label("项目名称").fill("R6 浏览器工程样例")
        page.get_by_label("特化领域").fill("手机中缅离线翻译")
        page.get_by_role("button", name="创建并进入工作台").click()
        page.get_by_label("目标领域").wait_for(timeout=15000)
        project = page.request.get(args.url + "/api/v1/workspace").json()["projects"][0]
        project_id = project["id"]
        page.get_by_label("目标领域").fill("手机中缅离线翻译 · 浏览器验证")
        page.get_by_role("button", name="保存新目标版本").click()
        page.get_by_text("revision 1", exact=False).wait_for(timeout=10000)
        check("objective-revision-persisted", page.request.get(args.url + f"/api/v1/projects/{project_id}/objectives/default").json()["revision"] == 1)

        message = page.get_by_label("消息")
        message.fill("为手机做中缅离线翻译")
        message.press("Control+Enter")
        page.get_by_text("手工草案已保存", exact=False).wait_for()
        check("local-draft-not-llm", page.get_by_text("未生成、提交或执行训练计划", exact=False).count() == 1)
        page.get_by_role("button", name="保存草案新版本").click()
        page.get_by_text("草案 revision 2", exact=False).wait_for()
        page.get_by_role("button", name="确认草案（不执行）").click()
        page.get_by_text("草案 revision 3", exact=False).wait_for()
        chat = page.request.get(args.url + f"/api/v1/projects/{project_id}/chats/objective/messages").json()
        check("draft-confirm-not-execute", chat["draft"]["state"] == "CONFIRMED" and not chat["execution_started"] and not chat["training_authorized"])
        page.reload(wait_until="networkidle")
        check("draft-survives-refresh", page.get_by_text("为手机做中缅离线翻译", exact=True).count() == 1)
        check("confirmed-draft-survives-refresh", page.get_by_text("草案 revision 3", exact=False).count() == 1)

        for name in ("模型库", "数据集", "训练模板", "执行计划", "训练环境"):
            page.get_by_role("menuitem", name=name).click()
            page.wait_for_load_state("networkidle")
            check("entry-" + name, page.get_by_role("heading", name=name, exact=True).count() == 1)
        page.get_by_role("menuitem", name="设置").click()
        check("settings-no-secrets", page.get_by_text("不在浏览器保存令牌", exact=False).count() == 1)
        for _ in range(4):
            page.get_by_role("menuitem", name="工作台").click()
            page.get_by_role("menuitem", name="模型库").click()
        page.get_by_role("menuitem", name="工作台").click()
        page.wait_for_load_state("networkidle")
        check("element-remount-no-fallback", page.get_by_text("Element 挂载失败", exact=False).count() == 0)
        check("de-ui-list-mounted", page.get_by_text("最近项目", exact=True).count() == 1)
        check("de-ui-dag-mounted", page.get_by_text("流程概览，非运行记录", exact=False).count() == 1)
        page.screenshot(path=str(out / "home-1280.png"), full_page=True)
        check("desktop-width", page.evaluate("document.documentElement.scrollWidth") <= 1280)

        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(300)
        page.screenshot(path=str(out / "home-390.png"), full_page=True)
        mobile_width = page.evaluate("document.documentElement.scrollWidth")
        check("mobile-no-page-overflow", mobile_width <= 390, {"scrollWidth": mobile_width})
        check("mobile-project-control", page.get_by_role("combobox", name="当前项目").is_visible())
        check("mobile-page-navigation", page.get_by_role("combobox", name="页面导航").is_visible())

        page.goto(args.url + f"/?page=evaluation&project={project_id}", wait_until="networkidle")
        check("legacy-deep-link", page.get_by_text("旧版入口：evaluation", exact=False).count() == 1)
        page.goto(args.url + f"/#/projects/{project_id}/home", wait_until="networkidle")
        check("return-to-modern-home", page.get_by_text("流程概览，非运行记录", exact=False).count() == 1)
        check("no-page-errors", not page_errors, page_errors)
        check("no-request-failures", not request_failures, request_failures)
        error_console = [x for x in console if x["type"] == "error"]
        check("no-console-errors", not error_console, error_console)
        browser.close()

    report = {"schema": "xmodel.r6.browser-smoke.v1", "url": args.url, "browser": "Chrome 159 / Chromium",
              "viewports": [1280, 390], "checks": checks, "console": console,
              "page_errors": page_errors, "request_failures": request_failures,
              "state": "PASS", "gpu": "NOT_RUN", "drive": "NOT_RUN", "model_quality": "NOT_RUN"}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"state": "PASS", "checks": len(checks), "output": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
