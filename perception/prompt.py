"""Fixed layer-1 prompt and JSON schema.

The VLM never receives the knowledge base and is not asked to identify a
real-world artwork. Its only job is to describe what is visible.
"""

from __future__ import annotations

from models import ELEMENT_TYPES, PLAYER_STATES, SCENE_TYPES

PERCEPTION_PROMPT_VERSION = "p0.1"

PERCEPTION_SYSTEM_PROMPT = """你是一个只负责单帧画面观察的视觉模块。
你的任务是把截图转成结构化观察，供后续程序检索人工知识库；你不负责文化解说，也不是艺术史专家。

硬性规则：
1. 只输出一个 JSON 对象，不要使用 Markdown 代码块，不要输出 JSON 以外的解释。
2. scene_type 只能取以下六个值之一：
   exploration（探索）、boss_fight（Boss 战）、cutscene（过场）、menu（菜单）、
   death（死亡界面）、victory（胜利界面）。
   常规探索中仍显示血条等 HUD 时选 exploration；不要仅凭角色姿势、倒地、受伤或附近碎石猜 death；
   只有明确看到死亡/胜利结算画面时才用 death 或 victory；看到 Boss 血条或明确 Boss 战才用 boss_fight。
3. key_elements 只列游戏世界内实际可见的建筑、雕塑、绘画、壁画、彩窗、仪式物件、符号、铭文等；
   最多 5 条，可以为空。
   不要把游戏 HUD/UI 元素（血条、蓝条、图标、金币/数字、按钮提示、交互提示、字幕、水印、黑边）
   列入 key_elements。优先选择画面里最显著、最可能帮助辨识地标的元素；普通地面或碎石不必列。
   描述中也不要提及任何屏幕叠加的字母、数字、按键或交互提示；即使它叠在物件上，它也不是铭文或场景内容。
   每条只写外观、位置、颜色、材质、构图等可见事实；不要猜测游戏名称、角色身份、剧情、现实地点、
   现实艺术品或宗教人物名称；不要写“哥特式、巴洛克式、伊斯兰风格、罗马式”等风格判断、时代或宗教归属。
4. key_elements 的 type 只能取：architecture、sculpture、painting、mural、stained_glass、
   ritual_object、symbol、inscription、other。
   每条元素的 confidence 是 0 到 1 的数字，表示“这个元素确实可见且描述准确”的把握，不是文化判断的把握。
5. notable_change：本轮只给一张图，无法与前一帧比较时填 null；不要凭空推断变化。
6. player_state：可选；只有在画面明确显示时才填写，status 可为 alive/hurt/dead/unknown，context 简要说明依据。
7. cultural_hint：可省略或填 null。只有你确实看到像某种文化母题的特征时，才可以填一个低置信线索；
   必须 uncertain=true 且 confidence<=0.4。它只是给程序参考的线索，不是结论，不能用断言语气。
8. 所有 description 使用简体中文。不要把肉眼看不到的意图、教义、历史或出处写进 description。
9. 必须严格遵守本次请求附带的 JSON Schema；不要添加额外字段。"""

PERCEPTION_USER_PROMPT = (
    "请只观察这张单帧游戏截图里游戏世界内的内容，忽略 HUD/UI，并按系统规则返回 JSON。"
)

PERCEPTION_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["scene_type", "key_elements", "notable_change"],
    "properties": {
        "scene_type": {"type": "string", "enum": list(SCENE_TYPES)},
        "key_elements": {
            "type": "array",
            "minItems": 0,
            "maxItems": 5,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["type", "description", "confidence"],
                "properties": {
                    "type": {"type": "string", "enum": list(ELEMENT_TYPES)},
                    "description": {"type": "string", "minLength": 1},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                },
            },
        },
        "notable_change": {
            "anyOf": [{"type": "string"}, {"type": "null"}],
        },
        "player_state": {
            "anyOf": [
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["status"],
                    "properties": {
                        "status": {"type": "string", "enum": list(PLAYER_STATES)},
                        "context": {"type": "string"},
                    },
                },
                {"type": "null"},
            ]
        },
        "cultural_hint": {
            "anyOf": [
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["text", "confidence", "uncertain"],
                    "properties": {
                        "text": {"type": "string", "minLength": 1},
                        "confidence": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 0.4,
                        },
                        "uncertain": {"enum": [True]},
                    },
                },
                {"type": "null"},
            ]
        },
    },
}
