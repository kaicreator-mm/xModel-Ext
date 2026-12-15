"""Small local CLI; commands are metadata/data/metric tools, no training dispatch."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

from .contracts import project_init, loads
from .models import inspect_local, scan_local
from .data import check_file, read_rows, check_data
from .evaluation import evaluate

def doctor():
    packages={}
    for name in ("huggingface-hub","datasets","transformers","trl","peft","accelerate","sacrebleu"):
        try:
            packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name]=None
    return {"packages":packages,"gpu_route":"UNKNOWN","acquisition_policy":"NEVER"}

def main(argv=None):
    parser=argparse.ArgumentParser(prog="xmodel")
    sub=parser.add_subparsers(dest="command",required=True)
    init=sub.add_parser("init")
    init.add_argument("root",type=Path)
    init.add_argument("--domain",required=True)
    sub.add_parser("doctor")
    models=sub.add_parser("models").add_subparsers(dest="action",required=True)
    for name in ("inspect","scan"):
        p=models.add_parser(name);p.add_argument("path",type=Path)
    data=sub.add_parser("data").add_subparsers(dest="action",required=True)
    data.add_parser("check").add_argument("path",type=Path)
    ev=sub.add_parser("evaluate")
    ev.add_argument("references",type=Path)
    ev.add_argument("outputs",type=Path)
    args=parser.parse_args(argv)
    try:
        if args.command=="init":
            value=project_init(args.root,args.domain)
        elif args.command=="doctor":
            value=doctor()
        elif args.command=="models":
            value=inspect_local(args.path) if args.action=="inspect" else scan_local(args.path)
        elif args.command=="data":
            value=check_file(args.path)
        else:
            rows=read_rows(args.references)
            audit=check_data(rows)
            if audit["structural_status"]!="PASS_STRUCTURAL":
                raise ValueError("reference overlap requires review")
            if not args.outputs.is_file() or args.outputs.stat().st_size>128*1024*1024:
                raise ValueError("missing or oversized outputs")
            with args.outputs.open(encoding="utf-8") as f:
                outputs=[loads(line) for line in f if line.strip()]
            value=evaluate(rows,outputs)
        print(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False))
        return 0
    except (ValueError,OSError,ImportError,TypeError) as exc:
        print("xmodel: "+str(exc),file=sys.stderr)
        return 2

if __name__=="__main__":
    raise SystemExit(main())
