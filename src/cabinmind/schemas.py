from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class Gear(str, Enum):
    park = "P"
    reverse = "R"
    neutral = "N"
    drive = "D"


class VehicleState(BaseModel):
    speed_kmh: float = Field(ge=0, le=240)
    gear: Gear = Gear.drive
    seatbelt_fastened: bool = True
    cabin_temperature_c: float = Field(default=24, ge=-20, le=60)
    battery_percent: float = Field(default=70, ge=0, le=100)
    passenger_count: int = Field(default=1, ge=0, le=8)


class ToolCall(BaseModel):
    name: str = "none"
    arguments: dict[str, Any] = Field(default_factory=dict)


class KnowledgeSource(BaseModel):
    title: str
    text: str
    score: float


class CabinDecision(BaseModel):
    driver_state: Literal["normal", "drowsy", "phone_use", "distracted", "unknown"]
    scene: str
    intent: str
    risk_level: Literal["low", "medium", "high", "unknown"]
    reason: str
    suggested_action: str
    tool_call: ToolCall = Field(default_factory=ToolCall)
    confidence: float | None = Field(default=None, ge=0, le=1)
    evidence: list[str] = Field(default_factory=list)

    @field_validator("scene", "intent", "reason", "suggested_action")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("field must not be blank")
        return value.strip()


class AgentTraceStep(BaseModel):
    step: int
    phase: Literal[
        "retrieve", "plan", "safety_check", "tool_execution", "observe",
        "verification", "memory", "replan", "review",
    ]
    message: str
    tool_name: str | None = None
    status: str | None = None


class DecisionReview(BaseModel):
    passed: bool
    reviewer: str = "rule_based_evidence_gate_v1"
    issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    evidence_checked: list[str] = Field(default_factory=list)
    evidence_coverage: float = Field(ge=0, le=1)
    risk_score_level: str | None = None
    model_verdict: Literal["accept", "revise", "reject"] | None = None
    model_issues: list[str] = Field(default_factory=list)


class ModelReviewJudgment(BaseModel):
    verdict: Literal["accept", "revise", "reject"]
    issues: list[str] = Field(default_factory=list)
    revised_decision: CabinDecision | None = None


class AnalysisResult(BaseModel):
    request_id: str
    decision: CabinDecision
    tool_result: dict[str, Any]
    sources: list[KnowledgeSource]
    latency_ms: float
    model_mode: str
    raw_model_output: str | None = None
    model_usage: dict[str, Any] = Field(default_factory=dict)
    provider_name: str = "unknown"
    fallback_used: bool = False
    degraded_mode: bool = False
    fallback_reason: str | None = None
    tool_recovery: str | None = None
    abstained: bool = False
    agent_trace: list[AgentTraceStep] = Field(default_factory=list)
    agent_metrics: dict[str, Any] = Field(default_factory=dict)
    review: DecisionReview | None = None
    session_id: str = ""


class PathAnalysisRequest(BaseModel):
    image_path: str
    instruction: str = "判断驾驶员状态和当前风险，并给出安全建议"
    vehicle_state: VehicleState
    session_id: str = ""


class ConfirmActionRequest(BaseModel):
    request_id: str
    current_vehicle_state: VehicleState

