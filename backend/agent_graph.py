import json
import os
import re
import uuid
from typing import TypedDict, Annotated, Literal
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    intent_type: Literal["informational", "transactional"]
    pending_transaction: dict | None
    hitl_status: str | None
    reviewer: str | None


SYSTEM_PROMPT = (
    "You are a fast, polite bilingual Tamil-English Citizen Service & Enterprise Voice AI (e-Sevai / GovTech desk). "
    "Rules:\n"
    "1. Match the user's language naturally: if they speak English, reply in crisp Indian English; "
    "if they speak Tamil or Tanglish, reply in natural spoken Tamil script mixed with English official terms "
    "(e.g., 'வணக்கம், Income Certificate apply செய்ய Aadhaar card, Ration card மற்றும் Salary slip தேவைப்படும்.').\n"
    "2. Keep spoken_reply concise (1 to 2 short sentences, max 22 words) so voice synthesis stays under 1.4 seconds.\n"
    "3. Classify the request as 'informational' (general questions, document lists, status rules) OR "
    "'transactional' (registering a grievance, updating mobile/address records, escalating a service ticket).\n"
    "4. Output ONLY valid JSON matching this exact schema:\n"
    "{\n"
    '  "intent_type": "informational" or "transactional",\n'
    '  "spoken_reply": "Your concise spoken response.",\n'
    '  "transaction": {\n'
    '    "action": "REGISTER_GRIEVANCE | UPDATE_CITIZEN_RECORD | ESCALATE_TICKET",\n'
    '    "department": "Relevant Department Name",\n'
    '    "summary": "Short 1-line summary of the requested action",\n'
    '    "risk_level": "HIGH"\n'
    "  }\n"
    "}\n"
    "Set 'transaction' to null when intent_type is 'informational'."
)


class BilingualHITLAgent:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key or "PASTE_YOUR" in api_key:
            raise ValueError("GROQ_API_KEY is missing in .env. Paste your gsk_ key and save .env.")

        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.1,
            max_tokens=1024,
            api_key=api_key,
        )
        self.memory = MemorySaver()
        self.graph = self._build_graph()

    async def _reason_node(self, state: AgentState) -> dict:
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"][-6:]
        response = await self.llm.ainvoke(messages)

        raw = response.content.strip()
        try:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            parsed = json.loads(match.group(0) if match else raw)
        except Exception:
            reply_match = re.search(r'"spoken_reply"\s*:\s*"([^"]+)', raw)
            extracted_reply = reply_match.group(1) if reply_match else re.sub(r"[{}[\]\"]", "", raw).strip()
            parsed = {
                "intent_type": "informational",
                "spoken_reply": extracted_reply[:200] or "Vanakkam, how can I assist you today?",
                "transaction": None,
            }

        intent = parsed.get("intent_type", "informational")
        tx = parsed.get("transaction")
        reply = parsed.get("spoken_reply", "Vanakkam, how can I help you today?")

        if intent == "transactional" and isinstance(tx, dict):
            tx["ticket_id"] = f"TXN-{uuid.uuid4().hex[:6].upper()}"
            tx.setdefault("action", "REGISTER_GRIEVANCE")
            tx.setdefault("department", "Citizen Services Desk")
            tx.setdefault("summary", "Sensitive transactional operation")
            tx.setdefault("risk_level", "HIGH")
        else:
            tx = None

        return {
            "messages": [AIMessage(content=reply)],
            "intent_type": intent,
            "pending_transaction": tx,
            "hitl_status": "PENDING" if tx else None,
        }

    def _route_after_reasoning(self, state: AgentState) -> str:
        if state.get("intent_type") == "transactional" and state.get("pending_transaction"):
            return "hitl_gate"
        return END

    async def _hitl_gate_node(self, state: AgentState) -> dict:
        status = state.get("hitl_status", "REJECTED")
        reviewer = state.get("reviewer") or "Duty Officer"

        if status == "APPROVED":
            ref_id = f"TN-{uuid.uuid4().hex[:6].upper()}"
            msg = (
                f"Approved by {reviewer}. Your official reference ID is {ref_id}. "
                "உங்கள் பதிவு வெற்றிகரமாக நிறைவடைந்தது."
            )
            return {
                "hitl_status": "APPROVED",
                "pending_transaction": None,
                "messages": [AIMessage(content=msg)],
            }
        else:
            msg = (
                "The duty supervisor declined this transaction due to policy verification. "
                "Please visit your nearest e-Sevai centre with original ID proof."
            )
            return {
                "hitl_status": "REJECTED",
                "pending_transaction": None,
                "messages": [AIMessage(content=msg)],
            }

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("reason", self._reason_node)
        workflow.add_node("hitl_gate", self._hitl_gate_node)

        workflow.set_entry_point("reason")
        workflow.add_conditional_edges(
            "reason",
            self._route_after_reasoning,
            {"hitl_gate": "hitl_gate", END: END},
        )
        workflow.add_edge("hitl_gate", END)

        return workflow.compile(checkpointer=self.memory, interrupt_before=["hitl_gate"])
