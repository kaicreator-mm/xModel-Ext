import shutil
import sys
from pathlib import Path

repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "src"))

from xmodel_ext.api import create_app
from xmodel_ext.workflow.service import ApplicationService

state, registry, port = Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
assert not state.exists(), "state root must be new"
state.mkdir(parents=True)
shutil.copy2(registry / "registry.db", state / "dataset-registry.sqlite3")
shutil.copytree(registry / "df13", state / "dataset-candidates" / "df13")
service = ApplicationService(state, approved_roots=[state])
with service.store._db() as db:
    db.execute("INSERT INTO projects(id,name,domain) VALUES(?,?,?)", ("df13", "DF13 actual evidence", "translation"))
experiences = service.data_factory_experiences("df13", method="df13_matched_arms")
assert len([x for x in experiences if "evidence" in x]) == 1
assert len(service.data_factory_assets("df13")) == 4
print("ACTUAL_DF13_EVIDENCE_READY", flush=True)

import uvicorn
uvicorn.run(create_app(service, allowed_hosts=("127.0.0.1", "localhost", "[::1]")),
            host="127.0.0.1", port=port, log_level="warning")
