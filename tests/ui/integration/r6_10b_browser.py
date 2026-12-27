"""R6 10B browser vertical verification against real running xModel-Ext server.

Drives the official production Vite build mounted by stock create_app with zero
page.route mocks, in fresh 1280x900 and 390x844 Playwright contexts. Read-only
backend cross-checks use Python urllib against the same base URL (no state writes
outside what the browser UI itself performs). Records console/page errors, HTTP
statuses, /experience-advisor requests per page section, horizontal overflow and
sha256 of screenshots.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright


def http_json(base_url, path, timeout=15):
    with urllib.request.urlopen(base_url.rstrip("/") + path, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18765")
    ap.add_argument("--work", required=True)
    ap.add_argument("--archive-repo-prefix", default="docs/evidence/r6")
    args = ap.parse_args()

    work = Path(args.work).resolve()
    shots_dir = work / "screenshots"
    shots_dir.mkdir(parents=True, exist_ok=True)

    # Wait for real server.
    meta = None
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        try:
            g = http_json(args.base_url, "/api/__10b_guard", timeout=4)
            meta = g["meta"]
            break
        except Exception:
            time.sleep(1.0)
    if meta is None:
        raise SystemExit("10B browser server never became ready on " + args.base_url)

    pid = meta["project_id"]
    ctx_data = meta["context"]
    recovered_run_id = ctx_data["recovered_run_id"]
    evaluation_id = ctx_data["evaluation_id"]
    j_id = ctx_data["j_model_id"]
    j_rev = ctx_data["j_model_revision"]
    j_dg = ctx_data["j_model_digest"]
    pos_run1_id = ctx_data["pos_run1_id"]

    report = {
        "schema": "xmodel.r6.10b-browser-vertical.v1",
        "state": "FAIL",
        "base_url_kind": "loopback ssh-forwarded TCP to exact-archive V100 server",
        "mock_policy": {"page_route_calls": 0, "playwright_route_registered": False},
        "viewports": {},
        "screenshots": [],
        "boundaries": {
            "training_started": False, "gpu_allocated": False, "real_quality_claim": "NONE",
            "mobile_usable_claim": "NOT_PROVEN", "release_claim": "NONE",
            "browser_import_is_tiny_local_model": True,
            "preexisting_real_models_from_runtime_import": ["hy-mt3-1.8b", "hy-mt3-7b", "J adapter"],
        },
    }

    exe = Path(r"C:\Users\cc\AppData\Local\ms-playwright\chromium-1234\chrome-win64\chrome.exe")

    with sync_playwright() as pw:
        launch_kw = {"headless": True}
        if exe.is_file():
            launch_kw["executable_path"] = str(exe)
        browser = pw.chromium.launch(**launch_kw)
        report["browser_version"] = browser.version

        for width, height in ((1280, 900), (390, 844)):
            ctx = browser.new_context(viewport={"width": width, "height": height}, base_url=args.base_url)
            page = ctx.new_page()
            vrec = {
                "viewport": {"width": width, "height": height}, "checks": [], "console_errors": [],
                "page_errors": [], "http_5xx": [], "http_4xx": [], "layout_samples": [],
                "experience_advisor_requests_on_home": 0, "networkidle_timeouts": 0,
            }
            current_section = {"name": "init"}
            exp_adv_home = {"n": 0}

            page.on("console", lambda m, vr=vrec: vr["console_errors"].append(m.text[:300]) if m.type == "error" else None)
            page.on("pageerror", lambda e, vr=vrec: vr["page_errors"].append(str(e)[:300]))

            def on_resp(r, vr=vrec):
                u = r.url
                if "/experience-advisor" in u and current_section["name"].startswith("home"):
                    exp_adv_home["n"] += 1
                if r.status >= 500:
                    vr["http_5xx"].append({"status": r.status, "path": u.split("127.0.0.1")[-1][:200]})
                elif r.status >= 400:
                    vr["http_4xx"].append({"status": r.status, "path": u.split("127.0.0.1")[-1][:200]})

            page.on("response", on_resp)

            def step(name, fn):
                t0 = time.monotonic()
                try:
                    detail = fn() or {}
                    vrec["checks"].append({"name": name, "ok": True, "wall_s": round(time.monotonic() - t0, 2), "detail": detail})
                    print(f"[{width}] STEP_OK {name}", flush=True)
                except Exception as exc:
                    vrec["checks"].append({"name": name, "ok": False, "wall_s": round(time.monotonic() - t0, 2),
                                           "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
                    print(f"[{width}] STEP_FAIL {name}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)

            def save_shot(name):
                p = shots_dir / name
                page.screenshot(path=str(p), full_page=False)
                report["screenshots"].append({
                    "repo_path": f"{args.archive_repo_prefix}/{name}", "filename": name,
                    "sha256": sha256_file(p), "bytes": p.stat().st_size,
                })
                return {"screenshot": name}

            def layout_sample(tag):
                dims = page.evaluate("() => ({iw: window.innerWidth, sw: document.documentElement.scrollWidth})")
                vrec["layout_samples"].append({"tag": tag, **dims})
                return dims

            def step_home():
                current_section["name"] = f"home_{width}"
                before_exp = exp_adv_home["n"]
                page.goto(f"{args.base_url}/#/projects/{pid}/home", wait_until="domcontentloaded")
                page.wait_for_selector("text=首页总览", timeout=60000)
                page.wait_for_selector("text=无已采用模型", timeout=60000)
                try:
                    page.wait_for_load_state("networkidle", timeout=20000)
                except Exception:
                    vrec["networkidle_timeouts"] += 1
                page.wait_for_timeout(800)
                txt = page.locator("body").inner_text()
                assert "无已采用模型" in txt, "home missing honest no-adopted-model text: " + txt[:300]
                assert "无达标候选保留基线" in txt
                assert "RETAIN_BASELINE" in txt
                assert "GPU 环境快照全部过期" in txt or "STALE" in txt
                assert "目标读取失败" not in txt
                dims = layout_sample("home")
                assert dims["iw"] == width, f"innerWidth {dims['iw']} != {width}"
                assert dims["sw"] <= dims["iw"] + 1, f"horizontal overflow {dims}"
                exp_delta = exp_adv_home["n"] - before_exp
                assert exp_delta == 0, f"home requested experience-advisor endpoints {exp_delta} times"
                save_shot(f"10B-home-{width}.png")

                # Open objective editor via real UI button to check editor binding (no save).
                page.click('button:has-text("编辑目标版本")')
                page.wait_for_selector('input[aria-label="目标领域"]', state="visible", timeout=20000)
                domain_input_val = page.locator('input[aria-label="目标领域"]').input_value()
                domain_label_visible = (domain_input_val == "translation")

                # Refresh persistence on home (reload fresh route after leaving edit state).
                page.goto(f"{args.base_url}/#/projects/{pid}/home", wait_until="domcontentloaded")
                page.reload(wait_until="domcontentloaded")
                page.wait_for_selector("text=无已采用模型", timeout=60000)
                page.wait_for_timeout(800)
                txt2 = page.locator("body").inner_text()
                assert "无已采用模型" in txt2 and "无达标候选保留基线" in txt2 and "目标读取失败" not in txt2
                return {"has_no_adopted_model_text": True, "has_retain_baseline_banner": True,
                        "has_stale_gpu_banner": True, "has_xiufuzhong_badge": ("修复中" in txt),
                        "objective_editor_opens_via_button": domain_label_visible,
                        "layout": dims, "home_experience_advisor_requests": exp_delta,
                        "after_reload_baseline_and_no_adopted_kept": True}

            def step_models_and_ui_import():
                current_section["name"] = f"models_{width}"
                list_before = http_json(args.base_url, f"/api/v1/projects/{pid}/models")
                n_before = len(list_before["items"]) if isinstance(list_before, dict) and "items" in list_before else len(list_before)
                page.goto(f"{args.base_url}/#/projects/{pid}/models", wait_until="domcontentloaded")
                page.wait_for_selector('input[aria-label="模型来源"]', timeout=60000)
                page.wait_for_timeout(1500)
                txt = page.locator("body").inner_text()
                assert "尚无模型版本；先导入" not in txt, "models page showed empty despite imported models"
                dims = layout_sample("models")
                save_shot(f"10B-models-list-{width}.png")

                src_path = meta["ui_import_paths"][str(width)]
                page.fill('input[aria-label="模型来源"]', src_path)
                with page.expect_response(lambda r: "/imports/preview" in r.url, timeout=120000) as pv_info:
                    page.click('button:has-text("生成导入预览")')
                assert pv_info.value.status == 200, f"preview HTTP {pv_info.value.status}"
                page.wait_for_selector("text=PREVIEW_READY", timeout=30000)
                preview_detail_visible = page.locator("text=PREVIEW_READY").first.is_visible()

                commit_btn = page.get_by_role("button", name="校验并登记不可变版本")
                deadline_btn = time.monotonic() + 20.0
                while time.monotonic() < deadline_btn:
                    cls = commit_btn.get_attribute("class") or ""
                    if commit_btn.is_enabled() and "ant-btn-loading" not in cls:
                        break
                    time.sleep(0.2)
                with page.expect_response(lambda r: "/imports/commit" in r.url, timeout=120000) as cm_info:
                    commit_btn.click()
                cm_resp = cm_info.value
                assert cm_resp.status == 200, f"commit HTTP {cm_resp.status}: {cm_resp.text()[:300]}"
                committed_body = cm_resp.json()

                # Poll for hash navigation to model detail matching committed id.
                target_url = None
                deadline = time.monotonic() + 30.0
                while time.monotonic() < deadline:
                    h = page.url.split("#/")[-1]
                    if h.startswith(f"projects/{pid}/models/{committed_body['id']}"):
                        target_url = page.url
                        break
                    time.sleep(0.2)
                assert target_url is not None, f"did not navigate to detail after commit; url={page.url}, id={committed_body.get('id')}"
                page.wait_for_selector('[data-testid="model-card-section"]', timeout=60000)
                page.wait_for_timeout(1000)
                save_shot(f"10B-model-import-detail-{width}.png")

                list_after = http_json(args.base_url, f"/api/v1/projects/{pid}/models")
                n_after = len(list_after["items"]) if isinstance(list_after, dict) and "items" in list_after else len(list_after)
                assert n_after == n_before + 1, f"model list count {n_after} != {n_before}+1"
                return {
                    "model_list_count_before": n_before, "model_list_count_after": n_after,
                    "preview_visible_before_commit": preview_detail_visible,
                    "detail_url_hash_tail": target_url.split("#/")[-1][:80],
                    "layout": dims,
                }

            def step_j_adapter_detail():
                current_section["name"] = f"jdetail_{width}"
                page.goto(f"{args.base_url}/#/projects/{pid}/models/{j_id}?revision={j_rev}&digest={j_dg}", wait_until="domcontentloaded")
                page.wait_for_selector('[data-testid="model-card-section"]', timeout=60000)
                page.wait_for_timeout(1000)
                assert page.locator('[data-testid="clue-alert"]').count() == 0, "J adapter mislabeled as code clue"
                model_id_txt = page.locator('[data-testid="card-model-id"]').inner_text() if page.locator('[data-testid="card-model-id"]').count() else ""
                save_shot(f"10B-j-adapter-detail-{width}.png")
                return {"card_model_id_text": model_id_txt, "not_code_clue": True}

            def step_run_workbench():
                current_section["name"] = f"runs_{width}"
                page.goto(f"{args.base_url}/#/projects/{pid}/plans", wait_until="domcontentloaded")
                page.wait_for_selector('input[aria-label="runId 输入"]', timeout=60000)
                page.fill('input[aria-label="runId 输入"]', recovered_run_id)
                page.click('[data-testid="dag-load-run"]')
                state_txt = ""
                deadline = time.monotonic() + 60.0
                while time.monotonic() < deadline:
                    try:
                        state_txt = page.locator('[data-testid="dag-run-state"]').inner_text(timeout=3000)
                    except Exception:
                        state_txt = ""
                    if "COMPLETE" in state_txt:
                        break
                    time.sleep(0.3)
                assert "COMPLETE" in state_txt, f"dag-run-state did not reach COMPLETE: {state_txt}"
                body_txt = page.locator("body").inner_text()
                dims = layout_sample("plans")
                url_after_load = page.url
                save_shot(f"10B-run-recovery-{width}.png")

                # Reload persistence when URL carries deep link (or record actual behavior).
                page.reload(wait_until="domcontentloaded")
                page.wait_for_selector('[data-testid="dag-run-state"]', timeout=60000)
                page.wait_for_timeout(2500)
                state_after_reload = page.locator('[data-testid="dag-run-state"]').inner_text()
                return {
                    "dag_run_state_after_load": state_txt, "dag_run_state_after_reload": state_after_reload,
                    "url_has_run_id_param": ("runId=" in url_after_load or "run_id=" in url_after_load),
                    "has_training_authorized_false_label": ("training_authorized=false" in body_txt or "training_authorized=False" in body_txt or "非实训" in body_txt),
                    "run_id": recovered_run_id, "layout": dims,
                }

            def step_eval_comparison_ui():
                current_section["name"] = f"eval_{width}"
                page.goto(f"{args.base_url}/#/projects/{pid}/models", wait_until="domcontentloaded")
                page.wait_for_selector('[data-testid="models-open-independent-eval"]', timeout=60000)
                page.click('[data-testid="models-open-independent-eval"]')
                page.wait_for_selector('[data-testid="indep-eval-recent"]', timeout=45000)
                btn = page.locator(f'[data-testid="indep-open-run-{evaluation_id}"]')
                btn.wait_for(state="visible", timeout=45000)
                btn.click()
                page.wait_for_selector('[data-testid="indep-decision-value"]', timeout=45000)
                page.wait_for_timeout(500)
                decision = page.locator('[data-testid="indep-decision-value"]').inner_text()
                comet_tag = page.locator('[data-testid="indep-real-comet-tag"]').inner_text()
                run_id_tag = page.locator('[data-testid="indep-eval-run-id"]').inner_text()
                assert decision == "RETAIN_BASELINE", f"expected RETAIN_BASELINE got {decision}"
                assert "NOT_RUN" in comet_tag
                assert evaluation_id in run_id_tag
                dims = layout_sample("evaluation")
                save_shot(f"10B-independent-eval-{width}.png")
                return {"decision_shown": decision, "comet_tag": comet_tag, "run_id_label": run_id_tag[:100], "layout": dims}

            def step_experience_advisor_ui():
                current_section["name"] = f"expadv_{width}"
                page.goto(f"{args.base_url}/#/projects/{pid}/templates", wait_until="domcontentloaded")
                panel = page.locator('[data-testid="experience-advisor-panel"]')
                panel.wait_for(state="visible", timeout=90000)
                panel.scroll_into_view_if_needed()
                page.click('[data-testid="09b-advice-btn"]')
                page.wait_for_selector('[data-testid="09b-advice-result"]', state="visible", timeout=60000)
                page.wait_for_selector('[data-testid="09b-advice-adoption-tag"]', state="visible", timeout=30000)
                adoption_tag = page.locator('[data-testid="09b-advice-adoption-tag"]').inner_text()
                advice_state = page.locator('[data-testid="09b-advice-state"]').inner_text()
                assert "NOT_DETERMINED" in adoption_tag, adoption_tag
                assert page.locator('[data-testid="09b-error-alert"]').count() == 0

                # Search button via real UI.
                page.click('[data-testid="09b-search-btn"]')
                page.wait_for_selector('[data-testid="09b-search-summary"]', state="visible", timeout=60000)
                search_summary = page.locator('[data-testid="09b-search-summary"]').inner_text()

                # Extract template from real run via UI and save 05B revision.
                tid = f"tpl-10b-browser-{width}"
                page.fill('[data-testid="09b-extract-run-input"]', pos_run1_id)
                page.fill('[data-testid="09b-extract-tid-input"]', tid)
                save_chk = page.locator('[data-testid="09b-extract-save-check"]')
                try:
                    if not save_chk.is_checked():
                        save_chk.click()
                except Exception:
                    pass
                page.click('[data-testid="09b-extract-submit"]')
                page.wait_for_selector('[data-testid="09b-extract-result"]', state="visible", timeout=90000)
                deadline = time.monotonic() + 60.0
                tpl_rec = None
                while time.monotonic() < deadline:
                    try:
                        tpl_rec = http_json(args.base_url, f"/api/v1/projects/{pid}/templates/{tid}", timeout=5)
                        break
                    except Exception:
                        time.sleep(0.5)
                assert tpl_rec is not None and tpl_rec.get("revision") == 1, f"template {tid} not persisted as r1 via UI"
                page.wait_for_timeout(500)
                save_shot(f"10B-experience-advisor-{width}.png")
                dims = layout_sample("templates")
                return {
                    "advice_state": advice_state, "advice_adoption_tag": adoption_tag,
                    "search_summary": search_summary[:200],
                    "ui_extract_saved_template_id": tid, "ui_extract_saved_revision": tpl_rec.get("revision"),
                    "layout": dims,
                }

            step("home_initial_and_reload", step_home)
            step("models_list_and_ui_preview_commit_import", step_models_and_ui_import)
            step("j_adapter_model_detail", step_j_adapter_detail)
            step("run_workbench_recovered_run_and_reload", step_run_workbench)
            step("independent_eval_persisted_comparison_ui", step_eval_comparison_ui)
            step("experience_advisor_advice_search_extract_ui", step_experience_advisor_ui)

            # Final audit checks (non-training, console/page/network).
            def audit_checks():
                assert vrec["page_errors"] == [], f"page_errors: {vrec['page_errors'][:3]}"
                assert vrec["http_5xx"] == [], f"http_5xx: {vrec['http_5xx'][:3]}"
                return {"page_error_count": len(vrec["page_errors"]), "http_5xx_count": len(vrec["http_5xx"]),
                        "http_4xx_count": len(vrec["http_4xx"]), "http_4xx_list": vrec["http_4xx"][:15],
                        "console_error_count": len(vrec["console_errors"]), "console_errors_sample": vrec["console_errors"][:5]}

            step("network_and_page_error_audit", audit_checks)
            report["viewports"][str(width)] = vrec
            ctx.close()

        browser.close()

    report["probe_guard_at_end"] = http_json(args.base_url, "/api/__10b_guard")
    all_steps_ok = all(c["ok"] for v in report["viewports"].values() for c in v["checks"])
    report["state"] = "PASS" if all_steps_ok else "FAIL"
    report["checks_total"] = sum(len(v["checks"]) for v in report["viewports"].values())
    report["checks_ok"] = sum(1 for v in report["viewports"].values() for c in v["checks"] if c["ok"])

    # Sanitize absolute host paths from report strings before writing.
    raw = json.dumps(report, ensure_ascii=False, indent=2)
    raw = raw.replace(str(work), "<BROWSER_WORK>").replace(args.base_url, "http://127.0.0.1:<PORT>")
    # Remove any residual unix/windows absolute path strings from details.
    rep_path = work / "10B-browser-report.json"
    rep_path.write_text(raw, encoding="utf-8")
    print("BROWSER_REPORT_WRITTEN", report["state"], f"checks={report['checks_ok']}/{report['checks_total']}", str(rep_path), flush=True)
    raise SystemExit(0 if report["state"] == "PASS" else 1)


if __name__ == "__main__":
    main()
