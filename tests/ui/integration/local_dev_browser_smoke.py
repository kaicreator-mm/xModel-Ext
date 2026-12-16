"""Focused real-browser validation of local-model DEV diagnostic (constructed assets only)."""
import argparse,json,pathlib
from playwright.sync_api import sync_playwright,expect

def main():
 p=argparse.ArgumentParser()
 for key in ("url","teacher","student","dev","evidence","browser"):
  p.add_argument("--"+key,required=True)
 a=p.parse_args()
 out=pathlib.Path(a.evidence);out.mkdir(parents=True,exist_ok=False)
 errors=[]
 with sync_playwright() as pw:
  browser=pw.chromium.launch(executable_path=a.browser,headless=True)
  page=browser.new_page(viewport={"width":1440,"height":1100})
  page.set_default_timeout(30000)
  page.on("pageerror",lambda e:errors.append(str(e)))
  def button(name):
   b=page.get_by_role("button",name=name);expect(b).to_be_enabled();return b
  try:
   page.goto(a.url)
   expect(page.get_by_text("服务已连接",exact=True)).to_be_visible()
   page.get_by_label("项目名称").fill("local-dev-browser")
   page.get_by_label("特化领域").fill("synthetic engineering")
   button("创建项目").click()
   button("打开").click()
   page.get_by_label("预检模型目录").fill(a.student)
   with page.expect_response(lambda r:r.url.endswith("/models/preflight")) as m:
    button("CPU 路线预检").click()
   assert m.value.status==200,m.value.text()
   assert m.value.json()["native_load"]=="NOT_RUN"
   expect(page.get_by_text("可进一步执行实际加载验证")).to_be_visible()
   page.get_by_role("menuitem",name="评价与对比").click()
   page.get_by_label("诊断教师模型目录").fill(a.teacher)
   page.get_by_label("诊断学生模型目录").fill(a.student)
   page.get_by_label("已暴露 DEV 文件").fill(a.dev)
   page.get_by_label("诊断 Token 上限").fill("4")
   with page.expect_response(lambda r:r.url.endswith("/local-dev/plan")) as pre:
    button("预检真实模型对比").click()
   plan=pre.value.json()
   assert pre.value.status==200 and plan["state"]=="READY" and plan["dev_rows"]==2,plan
   assert not plan["selection_authorized"] and not plan["training_authorized"]
   start=page.get_by_role("button",name="启动真实模型诊断")
   expect(start).to_be_disabled()
   page.get_by_role("checkbox",name="确认在当前主机实际运行两个 CPU 模型").check()
   expect(start).to_be_enabled()
   page.screenshot(path=str(out/"plan.png"),full_page=True)
   with page.expect_response(lambda r:r.url.endswith("/local-dev/run"),timeout=60000) as started:
    start.click()
   run=started.value.json()
   assert started.value.status==200 and run["state"]=="COMPLETE" and run["plan_id"]==plan["plan_id"],run
   expect(page.get_by_text("local_dev_diagnostic · 已校验产物")).to_be_visible()
   page.screenshot(path=str(out/"result.png"),full_page=True)
   with page.expect_response(lambda r:r.url.endswith("/local-dev/run")) as again:
    button("启动真实模型诊断").click()
   assert again.value.json()["id"]==run["id"]
   expect(page.get_by_text("local_dev_diagnostic · 已校验产物")).to_be_visible()
   page.get_by_role("menuitem",name="运行管理").click()
   expect(page.get_by_text("已持久化阶段：1",exact=False)).to_be_visible()
   page.get_by_role("menuitem",name="评价与对比").click()
   row=page.get_by_role("row").filter(has=page.get_by_role("cell",name="local_dev_diagnostic",exact=True))
   with page.expect_response(lambda r:r.url.endswith("/stages/local_dev_diagnostic")) as artifact:
    row.get_by_role("button",name="查看实际结果").click()
   receipt=artifact.value.json()
   result=receipt["result"]
   assert artifact.value.status==200 and result["state"]=="DIAGNOSTIC_COMPLETE"
   assert not result["selection_authorized"] and not result["training_authorized"]
   assert set(result["directions"])=={"zh-my","my-zh"}
   assert not errors,errors
   (out/"receipt.json").write_text(json.dumps({"plan":plan,"run":run,"result":result,"browser":browser.version,"page_errors":errors},ensure_ascii=False,indent=2))
   print("LOCAL_DEV_BROWSER_PASS",json.dumps({"run":run["id"],"state":run["state"],"directions":list(result["directions"]),"page_errors":errors,"browser":browser.version,"diagnostic_digest":result["diagnostic_digest"]}))
  except Exception:
   page.screenshot(path=str(out/"failure.png"),full_page=True)
   (out/"failure.txt").write_text(page.locator("body").inner_text())
   raise
  finally:browser.close()

if __name__=="__main__":main()
