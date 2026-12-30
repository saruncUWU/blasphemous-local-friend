"""Rules and JSON schema for the reasoning layer."""

from __future__ import annotations

import json
from typing import Any, Sequence

from models import Observation, RetrievedEntry

REASONING_PROMPT_VERSION = "p0.3"

REASONING_SYSTEM_PROMPT = """你是本地游戏文化解说伴侣的推理层。你会收到一份只描述可见画面的感知结果，以及按排名排列的人工知识库候选条目。

硬性规则：
1. 只能使用候选条目中明确写出的内容；禁止引入候选之外的常识、艺术史、宗教传说、游戏设定或外部知识。
2. 每一个实质断言都必须由 cited_entry_ids 中的条目直接支持。不要编造因果、官方灵感或历史定论。
3. 候选条目中的 game_context 只作为画面语境；如果某个断言只在 game_context 出现而没有 commentary_points/cultural_reference 支撑，不要据此扩展新事实。
4. 优先使用排名第一的条目。只有其他候选确实直接支持你写的那句话时，才引用它们。
5. 如果候选内容不足以支持一句具体、有信息量的中文解说，或你无法确定，返回 silence。宁可不说。
6. 文本使用简体中文，1 到 2 句。第一句点出画面中的具体特征，第二句给出候选条目里的文化事实、名称或沿革；
   不要只写“容易让人想到”而不提供具体信息。不要称呼玩家，不要提及“知识库”“条目”“规则”或推理过程，不要模仿游戏角色。
7. 只输出一个 JSON 对象，不要使用 Markdown 代码块或额外解释，并严格遵守 JSON Schema。
8. action=speak 时：text 非空，cited_entry_ids 非空且只能使用候选 id。action=silence 时：text 必须是空字符串，cited_entry_ids 必须是空数组。
9. confidence 是 0 到 1 的数字，表示你对所说内容“有据可查”的把握，不要用它掩盖不确定。
10. 候选条目提供的只是视觉类比，不是对游戏画面的鉴定。除非候选条目明确把某个特征写成事实，否则不要使用
   “典型的、完全符合、高度吻合、特征一致、证明、就是”等断言词，优先用“容易让人联想到”“可与……对照”。
   只把 commentary_points 中明确提到的画面特征与文化事实相联系；游戏里的链条、机关、角色、特效、HUD 等
   不要归入建筑风格或宗教特征。"""

DECISION_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["action", "text", "cited_entry_ids", "confidence"],
    "properties": {
        "action": {"type": "string", "enum": ["speak", "silence"]},
        "text": {"type": "string"},
        "cited_entry_ids": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
}


def _candidate_payload(candidates: Sequence[RetrievedEntry]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for rank, item in enumerate(candidates, start=1):
        payload.append(
            {
                "rank": rank,
                "retrieval_score": item.score,
                "matched_cues": list(item.matched_cues),
                **item.entry.to_dict(),
            }
        )
    return payload


def build_messages(
    observation: Observation,
    candidates: Sequence[RetrievedEntry],
) -> list[dict[str, str]]:
    candidate_ids = ", ".join(item.entry.id for item in candidates)
    user_content = (
        "感知结果（JSON）：\n"
        + json.dumps(observation.to_dict(), ensure_ascii=False, indent=2)
        + "\n\n候选条目（按检索排名，只可引用这些 id）：\n"
        + json.dumps(
            _candidate_payload(candidates), ensure_ascii=False, indent=2
        )
        + f"\n\n候选条目 id：{candidate_ids}\n"
        + "请根据规则决定 speak 或 silence，只返回 JSON。"
    )
    return [
        {"role": "system", "content": REASONING_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
