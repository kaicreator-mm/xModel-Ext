"""Build a small SYNTHETIC audit package for offline A77 tests.

Not research evidence: 9 items x 3 methods, generated deterministically, with
SHA256SUMS + manifest.json so audit.py can be exercised end-to-end without the
private R47-HyMT3-A73-A76.zip.

Usage: python make_synthetic_package.py <out_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import sha256_file  # noqa: E402

ITEMS = [
    dict(id="x00", set="cross", src="စာချုပ် ၁၂ ရက် အတွက် ၆၄ ဒေါ်လာ ပေးရမယ်။",
         dur=12, unit="天", amt=64, cur="美元", order="duration_first",
         template_family="contract"),
    dict(id="x01", set="cross", src="စာချုပ် ၁၂ မိနစ် အတွက် ၁၂ ယွမ် ပေးရမယ်။",
         dur=12, unit="分钟", amt=12, cur="人民币", order="duration_first",
         template_family="contract"),
    dict(id="x02", set="cross", src="လစဉ်ကြေး ၉ နှစ် အတွက် ၄၈ ယူရို ပေးရမယ်။",
         dur=9, unit="年", amt=48, cur="欧元", order="duration_first",
         template_family="subscription"),
    dict(id="c00", set="correction", src="ဘတ် ၂၅၀ မဟုတ်ဘူး၊ ကျပ် ၂၅၀ ပါ။",
         n="250", reject="泰铢", expect="缅元"),
    dict(id="c01", set="correction", src="ဒေါ်လာ ၁၇ မဟုတ်ဘူး၊ ယွမ် ၁၇ ပါ။",
         n="17", reject="美元", expect="人民币"),
    dict(id="c02", set="correction", src="ယန်း ၁၂ မဟုတ်ဘူး၊ ရူဘယ် ၁၂ ပါ။",
         n="12", reject="日元", expect="卢布"),
    dict(id="r00", set="retain", src="မနက် ၈ နာရီမှာ တွေ့မယ်။"),
    dict(id="r01", set="retain", src="မိုးရွာနေတယ်။"),
    dict(id="r02", set="retain", src="ကျေးဇူးတင်ပါတယ်။"),
]

OUTPUTS = {
    "x00": {"base": "合同必须支付64美元12天。", "sum": "合同必须支付64美元12天。",
            "r2": "合同必须支付十二天六十四美元。"},
    "x01": {"base": "合同必须支付12分钟12人民币。", "sum": "合同必须支付12人民币12分钟。",
            "r2": "合同必须支付十二分钟十二人民币。"},
    "x02": {"base": "订阅必须支付48欧元9天。", "sum": "订阅必须支付48欧元9年。",
            "r2": "订阅必须支付九年四十八欧元。"},
    "c00": {"base": "不是250缅元，是250泰铢。", "sum": "不是250泰铢，是250缅元。",
            "r2": "不是二百五十泰铢，是二百五十缅元。"},
    "c01": {"base": "不是17美元，是17人民币。", "sum": "不是17美元，是17人民币。",
            "r2": "不是十七美元，是十七人民币。"},
    "c02": {"base": "不是12卢布，是12日元。", "sum": "不是12日元，是12卢布。",
            "r2": "不是十二日元，是十二卢布。"},
    "r00": {"base": "早上8点见面。", "sum": "早上8点见面。", "r2": "早上8点见面。"},
    "r01": {"base": "正在下雨。", "sum": "正在下雨。", "r2": "正在下雨。"},
    "r02": {"base": "谢谢。", "sum": "谢谢。", "r2": "谢谢。"},
}

TRUNCATED = {"x00": [], "x01": [], "x02": [], "c00": [], "c01": [], "c02": [],
             "r00": [], "r01": [], "r02": []}


def build_package(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inputs.json").write_text(
        json.dumps(dict(round="SYNTHETIC", items=ITEMS), ensure_ascii=False,
                   indent=1, sort_keys=True) + "\n", encoding="utf-8")
    lines = []
    for iid, row in OUTPUTS.items():
        lines.append(json.dumps(dict(id=iid, outputs=row,
                                     truncated=TRUNCATED[iid]),
                                ensure_ascii=False, sort_keys=True))
    (out_dir / "batch0.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "README.md").write_text(
        "# SYNTHETIC audit package\n\nOffline A77 test fixture. Not evidence.\n",
        encoding="utf-8")

    files = ["inputs.json", "batch0.jsonl", "README.md"]
    digests = {f: sha256_file(out_dir / f) for f in files}
    (out_dir / "manifest.json").write_text(
        json.dumps(dict(round="SYNTHETIC", sha256=digests), ensure_ascii=False,
                   indent=1, sort_keys=True) + "\n", encoding="utf-8")
    files.append("manifest.json")
    sums = [f"{sha256_file(out_dir / f)}  {f}" for f in
            ["inputs.json", "batch0.jsonl", "README.md", "manifest.json"]]
    (out_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return out_dir


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "synthetic_package"
    build_package(target)
    print(target)
