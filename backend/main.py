import base64
import json
import re
import time
from pathlib import Path
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response
from langchain_core.messages import HumanMessage

from backend.stt_engine import BilingualSTTEngine
from backend.tts_engine import BilingualTTSEngine
from backend.guardrails import SemanticGuardrail
from backend.agent_graph import BilingualHITLAgent

app = FastAPI(title="Bilingual Voice AI Agent with HITL")

stt = BilingualSTTEngine()
tts = BilingualTTSEngine()
guardrail = SemanticGuardrail()
agent = BilingualHITLAgent()


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.?!।])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


async def stream_voice_reply(websocket: WebSocket, reply_text: str, telemetry: dict):
    sentences = split_sentences(reply_text)
    first_chunk_sent = False

    for idx, sentence in enumerate(sentences):
        audio_bytes, voice_used, tts_ms = await tts.synthesize_chunk(sentence)
        if not audio_bytes:
            continue

        if not first_chunk_sent:
            telemetry["tts_first_chunk_ms"] = tts_ms
            telemetry["voice_model"] = voice_used
            telemetry["total_e2e_ms"] = round(
                telemetry["stt_ms"]
                + telemetry["guardrail_ms"]
                + telemetry["llm_ms"]
                + tts_ms,
                1,
            )
            first_chunk_sent = True
            await websocket.send_json({"type": "telemetry", "metrics": telemetry})

        await websocket.send_json(
            {
                "type": "audio_chunk",
                "chunk_index": idx,
                "audio_b64": base64.b64encode(audio_bytes).decode("utf-8"),
            }
        )


async def process_user_utterance(
    websocket: WebSocket,
    session_id: str,
    user_text: str,
    detected_lang: str,
    stt_ms: float,
):
    config = {"configurable": {"thread_id": session_id}}

    await websocket.send_json(
        {
            "type": "transcript",
            "role": "user",
            "text": user_text,
            "lang": detected_lang.upper(),
        }
    )

    g_start = time.perf_counter()
    verdict = guardrail.validate_input(user_text)
    guardrail_ms = round((time.perf_counter() - g_start) * 1000, 2)

    if not verdict.allowed:
        await websocket.send_json(
            {
                "type": "guardrail_event",
                "status": "BLOCKED",
                "detail": verdict.reason,
                "latency_ms": guardrail_ms,
            }
        )
        blocked_msg = f"Security alert. {verdict.reason}"
        await websocket.send_json({"type": "transcript", "role": "assistant", "text": blocked_msg})
        await stream_voice_reply(
            websocket,
            blocked_msg,
            {"stt_ms": stt_ms, "guardrail_ms": guardrail_ms, "llm_ms": 0.0},
        )
        return

    if verdict.pii_redacted:
        await websocket.send_json(
            {
                "type": "guardrail_event",
                "status": "REDACTED",
                "detail": "12-digit Aadhaar ID masked before LLM inference.",
                "latency_ms": guardrail_ms,
            }
        )
    else:
        await websocket.send_json(
            {
                "type": "guardrail_event",
                "status": "PASSED",
                "detail": "Policy & prompt-injection checks passed.",
                "latency_ms": guardrail_ms,
            }
        )

    llm_start = time.perf_counter()
    result = await agent.graph.ainvoke(
        {"messages": [HumanMessage(content=verdict.sanitized_text)]},
        config=config,
    )
    llm_ms = round((time.perf_counter() - llm_start) * 1000, 1)

    assistant_reply = result["messages"][-1].content
    await websocket.send_json(
        {"type": "transcript", "role": "assistant", "text": assistant_reply}
    )

    telemetry = {
        "stt_ms": stt_ms,
        "guardrail_ms": guardrail_ms,
        "llm_ms": llm_ms,
    }
    await stream_voice_reply(websocket, assistant_reply, telemetry)

    state_snapshot = agent.graph.get_state(config)
    if state_snapshot.next and "hitl_gate" in state_snapshot.next:
        tx_payload = state_snapshot.values.get("pending_transaction") or {}
        await websocket.send_json(
            {"type": "hitl_interrupt", "payload": tx_payload}
        )


@app.get("/")
async def get_ui():
    html_path = Path(__file__).parent.parent / "frontend" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.websocket("/ws/voice/{session_id}")
async def voice_websocket(websocket: WebSocket, session_id: str):
    await websocket.accept()
    config = {"configurable": {"thread_id": session_id}}

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            try:
                if "bytes" in message and message["bytes"]:
                    stt_res = stt.transcribe(message["bytes"])
                    if not stt_res["text"]:
                        await websocket.send_json(
                            {"type": "status", "text": "Listening... (no speech detected)"}
                        )
                        continue

                    await process_user_utterance(
                        websocket,
                        session_id,
                        stt_res["text"],
                        stt_res["detected_language"],
                        stt_res["latency_ms"],
                    )

                elif "text" in message and message["text"]:
                    data = json.loads(message["text"])

                    if data.get("type") == "text_turn":
                        await process_user_utterance(
                            websocket,
                            session_id,
                            data.get("text", ""),
                            data.get("lang", "TA/EN"),
                            0.0,
                        )

                    elif data.get("type") == "hitl_decision":
                        llm_start = time.perf_counter()
                        approved = bool(data.get("approved", False))
                        await agent.graph.aupdate_state(
                            config,
                            {
                                "hitl_status": "APPROVED" if approved else "REJECTED",
                                "reviewer": "Duty_Officer_Chennai_01",
                            },
                        )
                        resumed = await agent.graph.ainvoke(None, config=config)
                        llm_ms = round((time.perf_counter() - llm_start) * 1000, 1)
                        final_reply = resumed["messages"][-1].content

                        await websocket.send_json(
                            {"type": "transcript", "role": "assistant", "text": final_reply}
                        )
                        await stream_voice_reply(
                            websocket,
                            final_reply,
                            {"stt_ms": 0.0, "guardrail_ms": 0.0, "llm_ms": llm_ms},
                        )
            except Exception as turn_exc:
                print(f"Turn error: {turn_exc}")
                await websocket.send_json(
                    {"type": "transcript", "role": "assistant", "text": f"Turn Error: {turn_exc}"}
                )

    except WebSocketDisconnect:
        print(f"Session {session_id} disconnected.")
