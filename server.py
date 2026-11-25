"""
Dev server: serves static files and exposes POST /cluster to rerun DBSCAN.
Run with:  python server.py
Then open: http://localhost:8000
"""
import subprocess
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI()

ROOT = Path(__file__).parent


class ClusterParams(BaseModel):
    eps: float = 1.5
    min_samples: int = 2


@app.post("/cluster")
def run_cluster(params: ClusterParams):
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "cluster_embeddings.py"),
            "--eps", str(params.eps),
            "--min-samples", str(params.min_samples),
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    if result.returncode != 0:
        return JSONResponse(status_code=500, content={"error": result.stderr})
    return {"ok": True, "log": result.stdout}


# Serve everything else as static files
app.mount("/", StaticFiles(directory=str(ROOT), html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
