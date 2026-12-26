"""Real Playwright Chromium 1280 & 390 evidence for the FIT credential memory-only loop.

Real stack, ZERO response mocks:
- Starts `fit_credential_server.py` (real ApplicationService + real DatasetRegistry +
  real HMAC TrainingAdmissionVerifier + real FIT parquet views) on 127.0.0.1 TCP and
  serves the official Vite production build (`--dist`) via SPA fallback on same origin.
- Drives the REAL React `RunWorkbenchPanel` -> `RunPlanPreflightSection` -> `RunPreflightPanel`
  UI purely via DOM inputs and button clicks:
    * preview with no credential -> BLOCKED (FIT_ADMISSION_REJECTED)
    * preview with wrong HMAC key credential -> BLOCKED (never READY)
    * apply valid credential JSON -> textarea DOM value immediately wiped, status tag shown
    * preview with valid credential -> READY -> pin (`POST /plans`) -> explicit confirm
    * page reload -> credential status reset to empty & fresh preview BLOCKED until
      credential is re-entered (proves memory-only; server never cached it either)
    * re-enter credential -> preview READY (digests equal pinned digests) -> confirm ->
      HOLD submit (202 HOLD, zero auto-materialized 06A runs) -> apply CPU dispatch options
      -> click explicit dispatch button -> 06A CPU workers -> COMPLETE, non-training flags
    * Clear button, Abort button, and pure-SPA `location.hash` project switch each wipe
      the in-memory credential and pass DOM/localStorage/sessionStorage/cookie/URL scans
    * fresh 390x844 browser context -> repeats wrong-cred BLOCKED + valid cred full chain
      to COMPLETE, checks 390 viewport fit of the credential card
- Scans every browser POST request body to ensure credential signatures appear ONLY inside
  top-level `credential` (never in bindings/overrides/facts/URL), and sweeps every server
  SQLite/run file after shutdown for credential signatures and server HMAC key bytes.

All temporary files (server state, browser profiles TEMP/TMP, Playwright temp) stay under
`D:\\xDev\\_tmp\\xModel-Ext-i106-r6-k3\\fit-credential-*`. Never downloads browsers, never
probes GPU, never starts model training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
WIN_TMP_PARENT = Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3")

from playwright.sync_api import sync_playwright


def _find_chromium(explicit=None):
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("CHROME_PATH"):
        candidates.append(Path(os.environ["CHROME_PATH"]))
    base = Path.home() / "AppData" / "Local" / "ms-playwright"
    if base.is_dir():
        for folder in sorted(base.glob("chromium-*"), reverse=True):
            candidates.append(folder / "chrome-win64" / "chrome.exe")
            candidates.append(folder / "chrome-win" / "chrome.exe")
    candidates.append(Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"))
    for c in candidates:
        if c and c.is_file():
            return str(c)
    return None


def _http_json(base_url: str, path: str):
    req = urllib.request.Request(base_url + path, method="GET", headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3\fit-credential-browser-evidence")
    ap.add_argument("--dist", default=r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3\fit-credential-build\dist")
    ap.add_argument("--chromium", default=None)
    args = ap.parse_args()

    out = Path(args.out).resolve()
    # Ensure every temp path (including browser profile under TEMP) starts with fit-credential-.
    if not out.name.startswith("fit-credential-"):
        out = out.parent / ("fit-credential-" + out.name)
    py_tmp = out / "fit-credential-pytmp"
    work = out / "fit-credential-server-work"
    for d in (out, py_tmp):
        d.mkdir(parents=True, exist_ok=True)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    os.environ["TEMP"] = str(py_tmp)
    os.environ["TMP"] = str(py_tmp)
    tempfile.tempdir = str(py_tmp)

    dist = Path(args.dist).resolve()
    if not (dist / "index.html").is_file():
        raise SystemExit(f"Vite dist index.html missing: {dist}")
    chromium_exe = _find_chromium(args.chromium)
    if not chromium_exe:
        raise SystemExit("local Chromium executable not found (refusing to download)")

    server_script = REPO_ROOT / "tests" / "ui" / "integration" / "fixtures" / "fit_credential_server.py"
    server_log = open(out / "server-stdout.log", "w", encoding="utf-8")
    server_err = open(out / "server-stderr.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-I", "-u", str(server_script), str(work), str(REPO_ROOT / "src"), "--dist", str(dist)],
        cwd=str(REPO_ROOT), env=dict(os.environ), stdout=subprocess.PIPE, stderr=server_err,
        text=True, encoding="utf-8", errors="replace",
    )
    # Read first stdout JSON line for port.
    info_line = proc.stdout.readline()
    if not info_line.strip():
        raise RuntimeError(f"server exited before ready (code={proc.poll()})")
    info = json.loads(info_line)
    port = info["port"]
    base_url = f"http://127.0.0.1:{port}"
    fx = json.loads(Path(info["fixture"]).read_text(encoding="utf-8"))
    sigs = list(fx["signatures"])

    checks = []
    screenshots = []
    network_posts = []
    page_errors = []
    evidence = {
        "browser_version": None, "chromium_executable": chromium_exe,
        "browser_downloads": 0, "video_recorded": False,
        "checks": checks, "screenshots": screenshots, "page_errors": page_errors,
    }

    def check(name, ok, detail=None):
        checks.append({"name": name, "ok": bool(ok), "detail": detail if not isinstance(detail, str) else detail[:500]})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}", flush=True)
        if not ok:
            raise AssertionError(f"{name}: {str(detail)[:800]}")

    def assert_no_secret_dom(label, page):
        res = page.evaluate("""() => {
          let ls = '', ss = '';
          try { ls = JSON.stringify(window.localStorage); } catch (e) { ls = 'ERR'; }
          try { ss = JSON.stringify(window.sessionStorage); } catch (e) { ss = 'ERR'; }
          const vals = [...document.querySelectorAll('input,textarea')].map(e => e.value || '');
          return {ls, ss, cookie: document.cookie || '', url: location.href,
                  text: document.body ? document.body.innerText : '',
                  html: document.documentElement ? document.documentElement.outerHTML : '', vals};
        }""")
        for s in sigs:
            check(f"{label} no signature in innerText", s not in res["text"])
            check(f"{label} no signature in outerHTML", s not in res["html"])
            check(f"{label} no signature in localStorage", s not in res["ls"])
            check(f"{label} no signature in sessionStorage", s not in res["ss"])
            check(f"{label} no signature in cookie/URL", s not in res["cookie"] and s not in res["url"])
            check(f"{label} no signature in any input/textarea value", all(s not in v for v in res["vals"]))
        check(f"{label} no hmac key hex in storage/DOM",
              all(fx["hmacKeyHex"] not in res[k] for k in ("ls", "ss", "html", "url")))
        return res

    def snap(page, label):
        p = out / f"{label}.png"
        page.screenshot(path=str(p), full_page=True)
        # Verify screenshot companion page state has no secret before accepting evidence image.
        assert_no_secret_dom(f"{label} pre-screenshot", page)
        screenshots.append({"name": label, "path": str(p), "sha256": _sha256(p), "bytes": p.stat().st_size,
                            "viewport": page.viewport_size})

    def wait_until(page, fn, timeout_s, desc, interval=0.12):
        deadline = time.monotonic() + timeout_s
        last_err = None
        while time.monotonic() < deadline:
            try:
                if fn():
                    return True
            except Exception as e:
                last_err = e
            page.wait_for_timeout(int(interval * 1000))
        raise AssertionError(f"timeout waiting for {desc}; last_err={last_err}")

    def wide_metrics(page):
        return page.evaluate("""() => {
          const out = [];
          for (const e of document.querySelectorAll('body *')) {
            if (e.closest('.ant-select-dropdown') || e.closest('.ant-table-container')) continue;
            const r = e.getBoundingClientRect();
            if (r.width > 0 && r.right > 390.5) {
              const anc = e.parentElement ? e.parentElement.closest('[data-testid]') : null;
              out.push({tag: e.tagName, testid: e.getAttribute('data-testid'),
                        ancestor: anc ? anc.getAttribute('data-testid') : null,
                        cls: String(e.className || '').slice(0, 50),
                        right: Math.round(r.right * 10) / 10, width: Math.round(r.width * 10) / 10});
            }
          }
          return {scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth,
                  wideCount: out.length, wide: out.slice(0, 25)};
        }""")

    def button_not_loading(page, testid):        return page.get_by_test_id(testid).count() > 0 and \
            "ant-btn-loading" not in (page.get_by_test_id(testid).first.get_attribute("class") or "")

    def apply_bindings_and_overrides(page):
        page.get_by_label("05C bindings JSON 草稿").fill(json.dumps(fx["bindingsA"], ensure_ascii=False))
        page.get_by_test_id("plan-05c-apply-bindings").click()
        page.get_by_test_id("fit-credential-card").wait_for(timeout=20000)
        page.get_by_label("附加参数覆盖 JSON").fill(json.dumps(fx["ovA"], ensure_ascii=False))
        page.get_by_role("button", name="应用附加覆盖", exact=True).click()

    def apply_credential(page, cred_obj):
        page.get_by_test_id("fit-credential-input").fill(json.dumps(cred_obj, ensure_ascii=False))
        page.get_by_test_id("fit-credential-apply-btn").click()
        # Input box DOM value must be wiped right after apply.
        val = page.get_by_test_id("fit-credential-input").input_value()
        check("credential textarea DOM value wiped after apply", val == "", val[:40])
        wait_until(page, lambda: "已提供" in page.get_by_test_id("fit-credential-status").inner_text(),
                   10, "credential status shows provided")

    def run_preview_and_wait(page, expect_ready):
        prev_dg = page.get_by_test_id("preflight-digest-text").inner_text() if page.get_by_test_id("preflight-digest-text").count() else ""
        page.get_by_test_id("run-preflight-preview-btn").click()
        if expect_ready:
            wait_until(page, lambda: page.get_by_label("确认当前预检计划").is_enabled()
                       and button_not_loading(page, "run-preflight-preview-btn"),
                       60, "preflight READY (confirm checkbox enabled)")
            check("preflight is READY", page.get_by_test_id("run-preflight-blocker-alert").count() == 0)
        else:
            def blocked_new():
                if not button_not_loading(page, "run-preflight-preview-btn"):
                    return False
                if page.get_by_test_id("run-preflight-blocker-alert").count() == 0:
                    return False
                cur = page.get_by_test_id("preflight-digest-text").inner_text() if page.get_by_test_id("preflight-digest-text").count() else ""
                return bool(cur) and cur != prev_dg
            wait_until(page, blocked_new, 60, "preflight BLOCKED")
            page.wait_for_timeout(250)
            check("preflight is BLOCKED (never READY for missing/wrong cred)",
                  page.get_by_test_id("run-preflight-blocker-alert").count() > 0)
            check("confirm checkbox disabled when BLOCKED", not page.get_by_label("确认当前预检计划").is_enabled())
            check("submit button disabled when BLOCKED", not page.get_by_test_id("run-preflight-submit-btn").is_enabled())
            check("dispatch button disabled when BLOCKED", not page.get_by_test_id("run-preflight-dispatch-btn").is_enabled())

    def confirm_and_wait(page):
        cb = page.get_by_label("确认当前预检计划")
        if not cb.is_checked():
            cb.click()
        page.get_by_test_id("server-confirmation-tag").wait_for(state="visible", timeout=30000)
        check("server confirmation issued (checked & receipt tag)", page.get_by_label("确认当前预检计划").is_checked())

    def attach_request_capture(page, tag):
        def on_req(req):
            if "/api/v1/" in req.url and req.method == "POST":
                try:
                    body = json.loads(req.post_data) if req.post_data else None
                except Exception:
                    body = None
                network_posts.append({"page": tag, "url": req.url, "method": req.method, "body": body})
        page.on("request", on_req)
        page.on("pageerror", lambda err: page_errors.append({"page": tag, "error": str(err)[:400]}))

    try:
        evidence["browser_executable"] = chromium_exe
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=chromium_exe, headless=True,
                                        args=["--disable-gpu", "--no-sandbox"])
            evidence["browser_version"] = browser.version
            print(f"Chromium version={browser.version} path={chromium_exe}", flush=True)

            # ================= Context 1: 1280x900 =================
            ctx = browser.new_context(viewport={"width": 1280, "height": 900}, locale="zh-CN")
            page = ctx.new_page()
            attach_request_capture(page, "1280")

            page.goto(f"{base_url}/#/projects/{fx['pidA']}/plans", wait_until="domcontentloaded")
            page.get_by_text("服务已连接", exact=True).wait_for(timeout=30000)
            page.get_by_test_id("plan-05c-section").wait_for(timeout=30000)
            page.get_by_test_id("fit-credential-card").wait_for(timeout=20000)
            check("cold mount status is empty credential", "未提供" in page.get_by_test_id("fit-credential-status").inner_text())
            assert_no_secret_dom("cold mount", page)

            # Apply host bindings + overrides through real host UI.
            apply_bindings_and_overrides(page)
            check("initial submit/dispatch buttons disabled before HOLD",
                  not page.get_by_test_id("run-preflight-submit-btn").is_enabled()
                  and not page.get_by_test_id("run-preflight-dispatch-btn").is_enabled())

            # 1. Preview without credential -> BLOCKED.
            run_preview_and_wait(page, expect_ready=False)
            blk_txt = page.get_by_test_id("run-preflight-blocker-alert").inner_text()
            check("no-credential blockers mention FIT_ADMISSION_REJECTED", "FIT_ADMISSION_REJECTED" in blk_txt, blk_txt)
            assert_no_secret_dom("no-cred blocked", page)
            snap(page, "fit-credential-1280-01-no-credential-blocked")

            # 2. Wrong HMAC key credential -> preview BLOCKED (never READY).
            apply_credential(page, fx["wrongMapA"])
            run_preview_and_wait(page, expect_ready=False)
            assert_no_secret_dom("wrong-cred blocked", page)
            snap(page, "fit-credential-1280-02-wrong-credential-blocked")

            # Cross-view swapped credential map -> also BLOCKED.
            apply_credential(page, fx["swappedMapA"])
            run_preview_and_wait(page, expect_ready=False)
            assert_no_secret_dom("swapped-cross-view blocked", page)

            # 3. Valid credential map -> preview READY.
            apply_credential(page, fx["credMapA"])
            run_preview_and_wait(page, expect_ready=True)
            snap(page, "fit-credential-1280-03-valid-credential-ready")
            saved_pdg = page.get_by_test_id("plan-digest-text").inner_text().strip()
            saved_pfdg = page.get_by_test_id("preflight-digest-text").inner_text().strip()

            # Pin via UI (POST /plans with credential) and confirm via UI (/confirm with credential).
            page.get_by_test_id("run-preflight-save-btn").click()
            wait_until(page, lambda: "计划版本已固定" in page.get_by_test_id("preflight-notice").inner_text(),
                       30, "plan pinned notice")
            confirm_and_wait(page)

            # 4. Page refresh -> memory wiped; server also forgot credential.
            page.reload(wait_until="domcontentloaded")
            page.get_by_text("服务已连接", exact=True).wait_for(timeout=30000)
            page.get_by_test_id("fit-credential-card").wait_for(timeout=20000)
            check("after page reload credential status empty (re-provide required)",
                  "未提供" in page.get_by_test_id("fit-credential-status").inner_text())
            assert_no_secret_dom("after reload before cred", page)

            apply_bindings_and_overrides(page)
            run_preview_and_wait(page, expect_ready=False)
            check("fresh preview after reload without credential is BLOCKED (not cached)",
                  "FIT_ADMISSION" in page.get_by_test_id("run-preflight-blocker-alert").inner_text())

            apply_credential(page, fx["credMapA"])
            run_preview_and_wait(page, expect_ready=True)
            check("post-refresh re-preview plan_digest matches pinned plan_digest",
                  page.get_by_test_id("plan-digest-text").inner_text().strip() == saved_pdg)
            check("post-refresh re-preview preflight_digest matches pinned preflight_digest",
                  page.get_by_test_id("preflight-digest-text").inner_text().strip() == saved_pfdg)
            confirm_and_wait(page)

            # 5. HOLD submit via UI -> assert HOLD & zero materialized DAG runs.
            page.get_by_test_id("run-preflight-submit-btn").click()
            page.get_by_test_id("preflight-last-run-id").wait_for(state="visible", timeout=30000)
            m = re.search(r"([0-9a-f]{32,64})", page.get_by_test_id("preflight-last-run-id").inner_text())
            hold_rid = m.group(1)
            # Find plan_id from pinned plan via GET /plans?limit=1 -> plan_id matching plan_digest.
            _, plist = _http_json(base_url, f"/api/v1/projects/{fx['pidA']}/plans?limit=50")
            plan_row = next(x for x in plist["items"] if x["plan_digest"] == saved_pdg)
            plan_id = plan_row["plan_id"]
            _, dr_before = _http_json(base_url, f"/api/v1/projects/{fx['pidA']}/plans/{plan_id}/runs")
            check("HOLD intent materializes zero 06A runs before explicit dispatch", len(dr_before["items"]) == 0,
                  {"count": len(dr_before["items"])})
            wait_until(page, lambda: page.get_by_test_id("run-preflight-dispatch-btn").is_enabled(),
                       10, "dispatch button enabled after HOLD")

            # Apply CPU engineering dispatch options JSON and click explicit dispatch button.
            page.get_by_test_id("dispatch-options-input").fill(json.dumps(fx["dispatchOptions"], ensure_ascii=False))
            page.get_by_test_id("dispatch-options-apply-btn").click()
            page.get_by_test_id("dispatch-options-applied-tag").wait_for(state="visible", timeout=10000)
            page.get_by_test_id("run-preflight-dispatch-btn").click()
            page.get_by_test_id("last-dispatch-info").wait_for(state="visible", timeout=30000)

            deadline = time.monotonic() + 90
            rv = None
            while time.monotonic() < deadline:
                st, rv = _http_json(base_url, f"/api/v1/projects/{fx['pidA']}/runs/{hold_rid}")
                if st == 200 and rv["state"] in ("COMPLETE", "FAILED", "CANCELLED", "INTERRUPTED"):
                    break
                time.sleep(0.2)
            check("1280 explicit UI dispatch run reached COMPLETE", rv and rv["state"] == "COMPLETE",
                  {"state": rv and rv["state"], "detail": rv and rv.get("detail")})
            check("1280 run non-training flags", rv["training_authorized"] is False
                  and rv.get("native_training") is False and rv.get("gpu_allocated") is False
                  and rv.get("cuda_allocated") is False,
                  {k: rv.get(k) for k in ("training_authorized", "native_training", "gpu_allocated", "training_status")})
            tmap = {t["task_id"]: t["status"] for t in rv["tasks"]}
            check("1280 CPU engineering task statuses", tmap.get("C0") == "SUCCEEDED" and tmap.get("C25") == "SUCCEEDED"
                  and tmap.get("C50") == "SUCCEEDED" and tmap.get("D1") == "SKIPPED" and tmap.get("D2") == "SKIPPED",
                  tmap)
            evidence["run_1280"] = {"run_id": hold_rid, "plan_id": plan_id, "state": rv["state"],
                                    "task_status": tmap, "training_authorized": rv["training_authorized"],
                                    "native_training": rv.get("native_training"), "gpu_allocated": rv.get("gpu_allocated")}
            page.get_by_test_id("last-dispatch-info").scroll_into_view_if_needed()
            snap(page, "fit-credential-1280-04-hold-explicit-dispatch-complete")

            # 6. Explicit clear button wipes memory credential.
            page.get_by_test_id("fit-credential-clear-btn").click()
            check("Clear button resets status to empty", "未提供" in page.get_by_test_id("fit-credential-status").inner_text())
            assert_no_secret_dom("after clear button", page)

            # 7. Abort button wipes memory credential.
            apply_credential(page, fx["credMapA"])
            page.get_by_test_id("fit-credential-abort-btn").click()
            check("Abort button resets status to empty", "未提供" in page.get_by_test_id("fit-credential-status").inner_text())
            assert_no_secret_dom("after abort button", page)

            # 8. Pure SPA project switch wipes in-memory credential.
            apply_credential(page, fx["credMapA"])
            check("credential loaded before project switch", "已提供" in page.get_by_test_id("fit-credential-status").inner_text())
            page.evaluate(f"window.location.hash = '#/projects/{fx['pidB']}/plans'")
            page.wait_for_function(f"window.location.hash.includes('{fx['pidB']}')", timeout=15000)
            page.get_by_test_id("fit-credential-card").wait_for(timeout=20000)
            wait_until(page, lambda: "未提供" in page.get_by_test_id("fit-credential-status").inner_text(),
                       15, "project switch resets credential status to empty")
            assert_no_secret_dom("after SPA project switch", page)
            snap(page, "fit-credential-1280-05-project-switch-cleared")
            ctx.close()

            # ================= Context 2: 390x844 fresh context =================
            mctx = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=1, locale="zh-CN")
            mpage = mctx.new_page()
            attach_request_capture(mpage, "390")
            mpage.goto(f"{base_url}/#/projects/{fx['pidA']}/plans", wait_until="domcontentloaded")
            mpage.get_by_text("服务已连接", exact=True).wait_for(timeout=30000)
            mpage.get_by_test_id("fit-credential-card").wait_for(timeout=20000)
            check("fresh 390 context also starts with empty credential",
                  "未提供" in mpage.get_by_test_id("fit-credential-status").inner_text())

            apply_bindings_and_overrides(mpage)
            apply_credential(mpage, fx["wrongMapA"])
            run_preview_and_wait(mpage, expect_ready=False)
            snap(mpage, "fit-credential-390-01-wrong-credential-blocked")

            apply_credential(mpage, fx["credMapA"])
            run_preview_and_wait(mpage, expect_ready=True)
            # Card must fit within 390px viewport width.
            rect = mpage.get_by_test_id("fit-credential-card").evaluate(
                "e => {const r = e.getBoundingClientRect(); return {left: r.left, right: r.right, width: r.width};}")
            metrics = wide_metrics(mpage)
            in_card_overflow = mpage.get_by_test_id("fit-credential-card").evaluate(
                """el => [...el.querySelectorAll('*')].filter(e => {
                     const r = e.getBoundingClientRect();
                     return r.width > 0 && (r.right > el.getBoundingClientRect().right + 1);
                   }).length""")
            evidence["mobile_metrics"] = {"card_rect": rect, "document_metrics": metrics,
                                          "in_card_overflow_count": in_card_overflow}
            check("390 credential card fits viewport without horizontal overflow",
                  rect["left"] >= -0.5 and rect["right"] <= 390.5 and rect["width"] <= 390.5, rect)
            check("390 zero overflowing elements inside credential card", in_card_overflow == 0, in_card_overflow)
            check("390 page document scrollWidth <= 390", metrics["scrollWidth"] <= 390, metrics)
            snap(mpage, "fit-credential-390-02-valid-credential-ready")

            # Full chain at 390 too: confirm -> HOLD -> explicit dispatch -> COMPLETE.
            confirm_and_wait(mpage)
            mpage.get_by_test_id("run-preflight-submit-btn").click()
            mpage.get_by_test_id("preflight-last-run-id").wait_for(state="visible", timeout=30000)
            mm = re.search(r"([0-9a-f]{32,64})", mpage.get_by_test_id("preflight-last-run-id").inner_text())
            m_rid = mm.group(1)
            check("390 HOLD run_id differs from 1280 HOLD run_id", m_rid != hold_rid)
            mpage.get_by_test_id("dispatch-options-input").fill(json.dumps(fx["dispatchOptions"], ensure_ascii=False))
            mpage.get_by_test_id("dispatch-options-apply-btn").click()
            mpage.get_by_test_id("dispatch-options-applied-tag").wait_for(state="visible", timeout=10000)
            mpage.get_by_test_id("run-preflight-dispatch-btn").click()
            mpage.get_by_test_id("last-dispatch-info").wait_for(state="visible", timeout=30000)
            deadline = time.monotonic() + 90
            mrv = None
            while time.monotonic() < deadline:
                st, mrv = _http_json(base_url, f"/api/v1/projects/{fx['pidA']}/runs/{m_rid}")
                if st == 200 and mrv["state"] in ("COMPLETE", "FAILED", "CANCELLED", "INTERRUPTED"):
                    break
                time.sleep(0.2)
            check("390 explicit UI dispatch run reached COMPLETE", mrv and mrv["state"] == "COMPLETE",
                  {"state": mrv and mrv["state"], "detail": mrv and mrv.get("detail")})
            check("390 run non-training flags", mrv["training_authorized"] is False and mrv.get("native_training") is False)
            mmetrics_final = wide_metrics(mpage)
            evidence["mobile_final_metrics"] = mmetrics_final
            check("390 post-dispatch page document scrollWidth <= 390", mmetrics_final["scrollWidth"] <= 390, mmetrics_final)
            mpage.get_by_test_id("last-dispatch-info").scroll_into_view_if_needed()
            snap(mpage, "fit-credential-390-03-hold-explicit-dispatch-complete")
            evidence["run_390"] = {"run_id": m_rid, "state": mrv["state"], "training_authorized": mrv["training_authorized"]}
            mctx.close()
            browser.close()

        check("zero uncaught page errors across 1280 & 390", len(page_errors) == 0, page_errors[:3])

        # Network request body audit: credentials only ever inside top-level `credential`.
        check("browser captured real POST requests to all stages", len(network_posts) >= 12, len(network_posts))
        for rec in network_posts:
            u = rec["url"]
            body = rec["body"]
            if body is None:
                raise AssertionError(f"non-JSON or missing POST body for {u}")
            rest = dict(body)
            rest.pop("credential", None)
            rest_s = json.dumps(rest, ensure_ascii=False)
            for s in sigs:
                if s in u or s in rest_s:
                    raise AssertionError(f"signature leaked outside top-level credential field in {u}")
        evidence["browser_posts_with_credential_count"] = sum(1 for r in network_posts if r["body"] and r["body"].get("credential"))
        check("browser sent memory credential across preview/save/confirm/runs/dispatch",
              evidence["browser_posts_with_credential_count"] >= 5,
              evidence["browser_posts_with_credential_count"])
        check("no signature in any browser URL outside credential", True)

    finally:
        # Stop server gracefully, then sweep every file on server state root for secrets.
        try:
            (work / "stop.flag").write_text("1", encoding="utf-8")
        except Exception:
            pass
        try:
            out_text = proc.communicate(timeout=30)[0]
        except Exception:
            proc.kill()
            out_text = proc.communicate(timeout=15)[0]
        server_log.write(out_text or "")
        server_log.close()
        server_err.close()

        sweep_files = 0
        leaks = []
        app_root = work / "app"
        if app_root.is_dir():
            for p in app_root.rglob("*"):
                if not p.is_file():
                    continue
                raw = p.read_bytes()
                sweep_files += 1
                key_bytes = bytes.fromhex(fx["hmacKeyHex"])
                if key_bytes in raw:
                    leaks.append(f"HMAC_KEY:{p.name}")
                for s in sigs:
                    if s.encode("utf-8") in raw:
                        leaks.append(f"SIG:{p.name}")
        evidence["post_shutdown_disk_files_scanned"] = sweep_files
        evidence["post_shutdown_disk_secret_leaks"] = leaks
        evidence["probe_file_absent"] = not (work / "probe-called.flag").exists()
        try:
            check("post-shutdown disk scan found zero signature/HMAC key leaks", sweep_files > 20 and not leaks,
                  {"files": sweep_files, "leaks": leaks[:5]})
            check("probe marker file never written (no GPU/env probe)", evidence["probe_file_absent"])
        finally:
            evidence["checks_total"] = len(checks)
            evidence["checks_passed"] = sum(1 for c in checks if c["ok"])
            (out / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Evidence written to {out / 'evidence.json'}", flush=True)


if __name__ == "__main__":
    main()
