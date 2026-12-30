from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

from headlight import lab, runs
from headlight.compare import compare_models
from headlight.model import CannotLoad
from headlight.schemas import (
    AttentionRequest,
    AttentionResult,
    BitsResult,
    CacheRequest,
    CacheResult,
    CompareRequest,
    CompareResult,
    DraftRequest,
    DraftResult,
    HeadsRequest,
    HeadsResult,
    Health,
    LoadRequest,
    LoadStarted,
    ModelInfo,
    RunRequest,
    RunResult,
)
from headlight.settings import settings
from headlight.stage import NotOnStage, count, stage

router = APIRouter(prefix="/api")
SITE = Path(__file__).parents[3] / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    # In the background, so the page can already open and say that the model is loading.
    stage.start([settings.model_name])
    yield


@router.get("/health")
def health() -> Health:
    return Health(
        device=settings.device,
        default_model=settings.model_name,
        loading=stage.loading,
        error=stage.error,
        models=[
            ModelInfo(
                name=on.name,
                label="GPT-2" if on.name == "openai-community/gpt2" else Path(on.name).name,
                layers=len(on.arch.layers),
                heads=on.arch.n_heads,
                vocabulary=len(on.loaded.tokenizer),
                parameters=count(on),
            )
            for on in stage.ready
        ],
    )


@router.post("/model")
def model(body: LoadRequest) -> LoadStarted:
    """Start loading one or two models. /health tells how it goes."""
    names = stage.start(body.names)
    return LoadStarted(names=names, health=health())


@router.post("/run")
def run(body: RunRequest) -> RunResult:
    """What the model says next, and what it would have said after every layer."""
    return runs.run(body.model, body.text, tuple(body.off), body.answer, body.rival)


@router.post("/heads")
def heads(body: HeadsRequest) -> HeadsResult:
    """How much each head matters for the answer. Seconds for a small model, longer for others."""
    return runs.heads(body.model, body.text, tuple(body.off), body.answer, tuple(body.show))


@router.post("/attention")
def attention(body: AttentionRequest) -> AttentionResult:
    """Where the heads of one layer look."""
    return runs.attention(body.model, body.text, tuple(body.off), body.layer)


@router.post("/compare")
def compare(body: CompareRequest) -> CompareResult:
    """The same sentence on two models. Every head is on."""
    return compare_models(body.models, body.text)


@router.post("/speed/cache")
def speed_cache(body: CacheRequest) -> CacheResult:
    """Write the same text with and without a cache, and time every piece."""
    return lab.measure_cache(body.model, body.text)


@router.post("/speed/draft")
def speed_draft(body: DraftRequest) -> DraftResult:
    """Let a small model guess ahead while the big one checks."""
    return lab.measure_draft(body.model, body.draft, body.text, body.ahead)


@router.post("/speed/bits")
def speed_bits(body: CacheRequest) -> BitsResult:
    """Ask the same question with the weights rounded to fewer and fewer bits."""
    return lab.measure_bits(body.model, body.text)


app = FastAPI(title="Headlight", version="0.2.0", lifespan=lifespan)
app.include_router(router)


@app.exception_handler(runs.BadPrompt)
@app.exception_handler(CannotLoad)
def refused(_: Request, error: Exception) -> JSONResponse:
    return JSONResponse({"detail": str(error)}, status_code=400)


@app.exception_handler(NotOnStage)
def not_on_stage(_: Request, error: Exception) -> JSONResponse:
    return JSONResponse({"detail": str(error)}, status_code=409)


@app.get("/{path:path}", include_in_schema=False)
def site(path: str) -> FileResponse:
    """The built frontend. Any unknown address is a screen of the app, so it gets index.html."""
    file = (SITE / path).resolve()
    if path.startswith("api/") or not SITE.is_dir() or not file.is_relative_to(SITE):
        return FileResponse(Path(__file__).parent / "not_built.html", status_code=404)
    return FileResponse(file if file.is_file() else SITE / "index.html")
