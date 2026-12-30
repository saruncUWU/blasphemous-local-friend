# 知识库说明

这个目录只放人工核对过的文化条目。P0 的 5 条种子条目已于 2026-12-26 经人工确认来源后写入。

## 当前条目

| id | 游戏区域 | 主题 |
|---|---|---|
| `seville-skyline-giralda` | 圣维吉利亚 | 塞维利亚式教堂天际线与希拉尔达塔 |
| `gothic-pointed-arches` | 崇高圣殿 | 哥特式尖顶、尖拱与石构 |
| `cordoba-red-white-arches` | 万母之母 | 科尔多瓦清真寺-大教堂的红白拱券 |
| `caryatid-atlas-altar` | 圣壤之下 | 祭坛下的人形柱（caryatid / atlas） |
| `capirote-choir-of-thorns` | 荆棘声林 | 圣周忏悔者的尖顶帽 capirote |

这些条目都把游戏画面与现实的联系写成“视觉母题相近”，不声称官方设定或官方灵感。每条的具体来源和核对备注在对应文件中。

## 文件规则

- 每条一个 `*.md` 文件，文件名（去掉 `.md`）必须等于 front matter 里的 `id`，例如 `seville-cathedral.md` 的 `id` 是 `seville-cathedral`。
- 加载器会跳过 `README.md` 和以下划线开头的文件（如 `_template.md`）。
- front matter 必须包含以下字段，且不能有未知字段：
  `id`、`title`、`area`、`landmark`、`visual_cues`、`game_context`、`cultural_reference`、`commentary_points`、`sources`、`confidence`。
- `id` 使用小写字母、数字和连字符；`visual_cues` 和 `commentary_points` 至少各 1 条；`confidence` 在 0 到 1 之间。
- 每条 `visual_cues` 至少 2 个字符，会用于 P0 的中文关键词子串匹配。
- `sources` 至少 1 条，每条必须有 `title`，并且至少提供 `url` 或 `locator`（版本、页码、馆藏号等）之一。建议同时记录 `author`、`year` 和 `accessed`。
- 没有可核验来源的断言不要写。游戏“官方灵感/设定”没有明确来源时，只写“视觉母题与……相近”。

## 来源与置信度

- 来源优先使用博物馆、教堂/教区、大学、学术出版物、西班牙官方文化遗产机构或可靠的出版社页面。
- URL 要实际打开核对，并在 `accessed` 记录日期（建议 `YYYY-MM-DD`）。
- `confidence` 表示“这个条目对其文化参照的表述有多可靠”，不是图像识别分数。低于 `knowledge.min_entry_confidence` 的条目不会用于开口。

可以用 `_template.md` 作为起点；该文件本身不会被加载。
