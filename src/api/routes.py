import asyncio

import json
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional
from src.agent.chat_agent import handle_message, set_active_company
from src.pipeline.answer_composer import stream_answer
from src.pipeline.sql_generator import generate_sql
from src.pipeline.question_classifier import classify_question
from src.agent.session_manager import get_session_manager
from src.cache.company_cache import get_company_cache
from src.cache.query_cache import get_query_cache
from src.config.settings import get_settings
from src.data.chat_history_store import get_chat_history_store
from src.data.supabase_loader import get_supabase_loader
from src.pipeline.relatable_fallback_engine import get_relatable_engine
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()


# ── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        examples=["user-abc-123"],
    )
    message: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=4000,
        examples=["hi"],
    )
    company: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        examples=["Qube"],
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"session_id": "user-abc-123", "message": "hi"},
                {"session_id": "user-abc-123", "message": "What is the average score by department?"},
            ]
        }
    }


class ChatResponse(BaseModel):
    session_id: str
    response: Optional[str] = None
    question_type: Optional[str] = None
    company: Optional[str]
    loaded: Optional[bool] = None
    from_cache: bool = False
    pipeline_steps: list[str] = Field(default_factory=list)
    error: Optional[str] = None
    suggested_followups: list[str] = Field(default_factory=list)
    chart_hint: Optional[dict] = None


class SessionResetRequest(BaseModel):
    session_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        examples=["user-abc-123"],
    )


class SessionResetResponse(BaseModel):
    session_id: str
    status: str


class HealthResponse(BaseModel):
    status: str
    version: str
    active_sessions: int
    cached_companies: list[str]


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Process a chat message and return a response."""
    try:
        relatable_engine = get_relatable_engine()

        # CASE 1: Company selection mode
        if request.company:
            selection = await set_active_company(
                session_id=request.session_id,
                company_name=request.company,
            )
            if selection.error or not request.message:
                return ChatResponse(
                    session_id=selection.session_id,
                    response=selection.response if selection.error else None,
                    question_type=selection.question_type if selection.error else None,
                    company=selection.company,
                    loaded=selection.error is None,
                    from_cache=False,
                    pipeline_steps=selection.pipeline_steps,
                    error=selection.error,
                )

        # CASE 2: Invalid request (neither company nor message)
        if not request.message:
            raise HTTPException(status_code=400, detail="Either 'company' or 'message' is required.")

        message_text = request.message

        # CASE 3: Analytical chat mode
        confirmation = await relatable_engine.handle_confirmation(
            session_id=request.session_id,
            user_message=message_text,
            normal_handler=handle_message,
        )
        if confirmation.handled:
            return ChatResponse(
                session_id=request.session_id,
                response=confirmation.response,
                question_type=confirmation.question_type,
                company=get_session_manager().get_or_create(request.session_id).company_name,
                from_cache=False,
                pipeline_steps=["relatable_fallback"],
                error=None,
            )

        result = await handle_message(
            session_id=request.session_id,
            message=message_text,
        )

        # Strict trigger: fallback runs only if normal response indicates no data.
        fallback = await relatable_engine.maybe_run(
            session_id=request.session_id,
            user_query=message_text,
            base_result=result,
            normal_response_text=result.response,
            normal_handler=handle_message,
        )
        if fallback.handled:
            return ChatResponse(
                session_id=request.session_id,
                response=fallback.response,
                question_type=fallback.question_type,
                company=result.company,
                from_cache=False,
                pipeline_steps=result.pipeline_steps + ["relatable_fallback"],
                error=None,
            )

        # Persist only real user Q&A turns (skip onboarding/company setup messages).
        non_qa_types = {
            "company_set",
            "already_loaded",
            "no_dataset",
            "switch_controlled",
        }
        if result.question_type not in non_qa_types:
            await asyncio.to_thread(
                get_chat_history_store().save_turn,
                question=message_text,
                answer=result.response,
                category=result.question_type,
            )
        return ChatResponse(
            session_id=result.session_id,
            response=result.response,
            question_type=result.question_type,
            company=result.company,
            loaded=True if result.company else False,
            from_cache=result.from_cache,
            pipeline_steps=result.pipeline_steps,
            error=result.error,
            suggested_followups=result.suggested_followups or [],
            chart_hint=result.chart_hint,
        )
    except ValueError as e:
        logger.warning("chat_request_error", error=str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error("chat_unhandled_error", error=str(e))
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred. Please try again.",
        )



@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    Stream a chat response token by token (SSE format).
    Each chunk is a JSON line: {"token": "...", "done": false}
    Final chunk: {"done": true, "followups": [...], "chart_hint": {...}, "question_type": "..."}
    """
    from src.agent.chat_agent import get_session, _is_company_switch_message
    from src.agent.session_manager import get_session_manager
    from src.agent.chat_agent import _ensure_company_data, NO_DATASET_MESSAGE, SWITCH_CONTROLLED_MESSAGE
    from src.pipeline.answer_composer import generate_followups, suggest_chart_type
    from src.pipeline.query_preprocessor import correct_query, resolve_followup

    if not request.message:
        raise HTTPException(status_code=400, detail="message is required for streaming")

    async def event_stream():
        session = get_session_manager().get_or_create(request.session_id)
        session_store = get_session(request.session_id)

        if not session.company_name and session_store.get("company"):
            session.company_name = str(session_store["company"])

        if _is_company_switch_message(request.message):
            yield json.dumps({"token": SWITCH_CONTROLLED_MESSAGE, "done": False}) + "\n"
            yield json.dumps({"done": True, "followups": [], "chart_hint": None, "question_type": "switch_controlled"}) + "\n"
            return

        if not session.company_name or not session_store.get("loaded"):
            yield json.dumps({"token": NO_DATASET_MESSAGE, "done": False}) + "\n"
            yield json.dumps({"done": True, "followups": [], "chart_hint": None, "question_type": "no_dataset"}) + "\n"
            return

        df, metadata = await _ensure_company_data(session)
        if df is None:
            err = metadata.get("error", "Failed to load data.")
            yield json.dumps({"token": err, "done": False}) + "\n"
            yield json.dumps({"done": True, "followups": [], "chart_hint": None, "question_type": "error"}) + "\n"
            return

        # Preprocess
        message, _ = await correct_query(request.message)
        message, _ = await resolve_followup(message, session.get_successful_history_dicts() if hasattr(session, 'get_successful_history_dicts') else [])

        # Classify + SQL
        try:
            classification = await classify_question(message, metadata)
        except Exception:
            classification = {"question_type": "simple", "intent": message, "requires_web_search": False, "aggregation": None, "dimensions": [], "filters": []}

        import pandas as pd
        result_df = pd.DataFrame()
        try:
            sql_queries = await generate_sql(message, classification, metadata, df, previous_sql=session.last_successful_sql)
            from src.pipeline.sql_executor import execute_multiple, merge_results
            result_dfs = execute_multiple(sql_queries, df)
            result_df = merge_results(result_dfs)
            if not result_df.empty and sql_queries:
                session.set_last_sql(sql_queries[0])
        except Exception:
            pass

        # Stream the answer
        full_response = []
        async for chunk in stream_answer(
            question=message,
            classification=classification,
            result_df=result_df,
            web_context="",
            conversation_history=session.get_history_dicts(),
            company_name=session.company_name or "",
        ):
            full_response.append(chunk)
            yield json.dumps({"token": chunk, "done": False}) + "\n"

        # Generate followups + chart hint
        complete_response = "".join(full_response)
        followups = []
        chart_hint = None
        if not result_df.empty:
            followups = await generate_followups(
                question=request.message,
                answer=complete_response,
                company_name=session.company_name or "",
                question_type=classification.get("question_type", "simple"),
            )
            chart_hint = suggest_chart_type(classification.get("question_type", "simple"), result_df, classification)

        session.add_turn(
            question=request.message,
            answer=complete_response,
            question_type=classification.get("question_type", "simple"),
            is_error=result_df.empty,
        )

        yield json.dumps({
            "done": True,
            "followups": followups,
            "chart_hint": chart_hint,
            "question_type": classification.get("question_type", "simple"),
        }) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


@router.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    settings = get_settings()
    session_mgr = get_session_manager()
    company_cache = get_company_cache()

    return HealthResponse(
        status="ok",
        version=settings.api_version,
        active_sessions=session_mgr.active_count(),
        cached_companies=list(company_cache.info().keys()),
    )


# If RPC is missing, create it in Supabase SQL editor:
# create or replace function get_all_tables()
# returns table(table_name text, table_schema text)
# language sql
# security definer
# as $$
# select table_name, table_schema
# from information_schema.tables
# where table_schema = 'public';
# $$;
@router.get("/companies")
async def get_companies():
    """Return available company tables from Supabase public schema."""
    try:
        companies = get_supabase_loader().list_public_tables()
        return {
            "success": True,
            "companies": companies,
        }
    except Exception as e:
        logger.error("companies_fetch_failed", error=str(e))
        raise HTTPException(
            status_code=500,
            detail=(
                "Failed to fetch companies. Ensure RPC function get_all_tables() exists "
                "and Supabase credentials are valid."
            ),
        )


@router.post("/session/reset", response_model=SessionResetResponse)
async def reset_session(request: SessionResetRequest):
    """Clear session state and Q&A cache for a session."""
    session_mgr = get_session_manager()
    query_cache = get_query_cache()

    session_mgr.reset(request.session_id)
    query_cache.clear_session(request.session_id)

    logger.info("session_reset_via_api", session_id=request.session_id)
    return SessionResetResponse(
        session_id=request.session_id,
        status="reset",
    )


@router.get("/cache/info")
async def cache_info():
    """Debug endpoint: show cache status."""
    settings = get_settings()
    if not settings.debug:
        raise HTTPException(status_code=404, detail="Not found")

    company_cache = get_company_cache()
    query_cache = get_query_cache()
    return {
        "company_cache": company_cache.info(),
        "query_cache_size": query_cache.size(),
    }
