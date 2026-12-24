"""Generate isolated bilingual smoke inputs and plan. Never start CUDA here."""
import argparse
from pathlib import Path

from xmodel_ext.contracts import canonical
from xmodel_ext.workflow.hymt import ApplicationService, execute, write, PROFILES

PAIRS = {
    "FIT": [
        ("请关门。", "တံခါးပိတ်ပေးပါ။"),
        ("明天见。", "မနက်ဖြန် တွေ့မယ်။"),
        ("这里有水吗？", "ဒီမှာ ရေရှိလား။"),
        ("今天很热。", "ဒီနေ့ အရမ်းပူတယ်။"),
    ],
    "DEV_SELECTION": [
        ("会议下午三点开始。", "အစည်းအဝေးကို မွန်းလွဲ သုံးနာရီမှာ စမယ်။"),
        ("他没有买票。", "သူ လက်မှတ် မဝယ်ခဲ့ဘူး။"),
    ],
    "RETENTION": [
        ("医院在哪里？", "ဆေးရုံ ဘယ်မှာလဲ။"),
        ("请稍等。", "ခဏ စောင့်ပေးပါ။"),
    ],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--profile", required=True, choices=PROFILES)
    args = parser.parse_args()
    root = args.out.resolve()
    model = args.model.resolve(strict=True)
    if root.is_relative_to(model):
        parser.error("output cannot be inside model")
    root.mkdir(parents=True, exist_ok=False)
    pilot = root/"pilot"
    pilot.mkdir()
    for role, pairs in PAIRS.items():
        with (pilot/(role.lower()+".candidate.jsonl")).open("xb") as stream:
            for i, (zh, my) in enumerate(pairs):
                group = f"{role}-{i}"
                for d, a, b in (("zh-my", zh, my), ("my-zh", my, zh)):
                    stream.write(canonical(dict(id=group+d, group=group, role=role, direction=d,
                        origin="fixture", source=a, target=b)) + b"\n")
    (pilot/"independent_eval.candidate.jsonl").touch(exist_ok=False)
    write(pilot/"manifest.json", {"row_counts": {k: 2*len(v) for k,v in PAIRS.items()}})
    service = ApplicationService(root/"state", approved_roots=[model, pilot])
    project = service.create_project("Hy-MT smoke "+args.profile, "mt")["id"]
    cfg = dict(project=project, model=str(model), profile=args.profile, pilot=str(pilot),
               steps=2, accumulation=4, max_new_tokens=64)
    write(root/"recipe.json", cfg)
    print(canonical(execute(service, cfg)).decode())


if __name__ == "__main__":
    main()
