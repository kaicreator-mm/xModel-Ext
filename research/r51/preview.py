"""Local design witness, deliberately separate from the production API."""
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from xmodel_ext.adapters.training_preview import catalog, preview
from xmodel_ext.contracts import loads

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/")
def page():
    return HTMLResponse(Path(__file__).with_name("index.html").read_text(encoding="utf8"))


app.get("/catalog")(catalog)


@app.post("/preview")
async def resolve(request: Request):
    try:
        return preview(loads(await request.body()))
    except (ValueError, OverflowError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8751)
