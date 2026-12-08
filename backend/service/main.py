from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from common.config import settings
from service.routes import router
from service.stt import STTService
from service.tts import TTSService
from service.retriever import RetrieverService
from service.llm import LLMService

stt_service = STTService()
tts_service = TTSService()
retriever_service = None
llm_service = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.validate()
    
    global retriever_service, llm_service

    stt_service.load_model()
    tts_service.load_model()
    retriever_service = RetrieverService()
    llm_service = LLMService()

    app.state.stt_service = stt_service
    app.state.tts_service = tts_service
    app.state.retriever_service = retriever_service
    app.state.llm_service = llm_service

    yield

app = FastAPI(
    title=settings.APP_NAME,
    debug=settings.DEBUG,
    lifespan=lifespan,
)
app.state.environment = settings.ENVIRONMENT

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

@app.get("/health")
def health_check():
    return {"status": "ok"}