from dataclasses import dataclass


@dataclass(slots=True)
class EngineStepOutput:
    seq_id: int
    new_token_ids: list[int]
    finished: bool
    full_token_ids: list[int] | None = None
    proposed: int = 0
    accepted: int = 0
