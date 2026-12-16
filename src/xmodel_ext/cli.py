"""Auxiliary CLI over the same application service."""
import argparse,json
from .workflow import ApplicationService

def main(argv=None):
    parser=argparse.ArgumentParser(prog="xmodel-ext")
    parser.add_argument("--state-root",required=True)
    parser.add_argument("--approved-root",action="append",default=[])
    subs=parser.add_subparsers(dest="cmd",required=True)
    subs.add_parser("workspace")
    create=subs.add_parser("create-project");create.add_argument("name");create.add_argument("domain")
    fixture=subs.add_parser("engineering-fixture");fixture.add_argument("project_id");fixture.add_argument("request_key")
    serve=subs.add_parser("serve");serve.add_argument("--port",type=int,default=8765)
    args=parser.parse_args(argv)
    service=ApplicationService(args.state_root,approved_roots=args.approved_root)
    if args.cmd=="serve":
        import uvicorn
        from .api import create_app
        uvicorn.run(create_app(service),host="127.0.0.1",port=args.port)
        return
    if args.cmd=="engineering-fixture":result=service.run_fixture(args.project_id,args.request_key)
    else:result=service.workspace() if args.cmd=="workspace" else service.create_project(args.name,args.domain)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
