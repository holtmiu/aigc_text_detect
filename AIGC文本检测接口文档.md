# AIGC 文本检测接口文档

## 1. 文本检测

文本检测接口用于提交一条或多条文本内容，并判断每条文本更可能由人类撰写还是由 AI 生成。接口采用异步任务模式，提交后返回 `task_id`，客户端通过查询接口获取检测结果。

### 端点

提交：`POST /detect/text/create`

查询：`GET /detect/text?id={task_id}`

列表：`GET /detect/text/list`

### 输入字段

| 字段 | 类型 | 必填 | 含义 |
| --- | --- | --- | --- |
| `texts` | `array[string]` | 是 | 待检测文本列表，支持批量检测 |

服务端对 `texts` 中每条文本自动识别语言，并选择对应模型：

| 检测语言 | 使用模型 |
| --- | --- |
| 中文 | `chatgpt-detector-roberta-chinese` |
| 非中文/英文 | `chatgpt-detector-roberta` |

### 任务状态

| status | 含义 | results | error |
| --- | --- | --- | --- |
| `pending` | 排队或处理中 | `null` | 缺省 |
| `completed` | 整批成功 | 数组 | 缺省 |
| `partial` | 部分成功，部分失败 | 数组，每个元素包含独立的 `status` | 缺省 |
| `failed` | 整批失败 | `null` 或数组 | 字符串 |

任务结果不设过期。

## 2. 样例

### 提交检测任务

单条：

```bash
curl -X POST http://<backend>/detect/text/create \
  -H "Content-Type: application/json" \
  -d '{
    "texts": ["这是一段需要检测的中文文本。"]
  }'
```

批量：

```bash
curl -X POST http://<backend>/detect/text/create \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "这是一段需要检测的中文文本。",
      "This is a paragraph that needs to be checked."
    ]
  }'
```

### 提交响应

```json
{ "task_id": "abc123" }
```

提交失败，HTTP 400：

```json
{ "error": "texts is required" }
```

### 查询任务

```bash
curl http://<backend>/detect/text?id=abc123
```

查询响应，`pending`：

```json
{
  "task_id": "abc123",
  "status": "pending",
  "results": null,
  "created_at": "2026-06-04T10:00:00Z"
}
```

查询响应，`completed`：

```json
{
  "task_id": "abc123",
  "status": "completed",
  "results": [
    {
      "index": 0,
      "status": "success",
      "is_real": true,
      "confidence": 0.93,
      "detected_language": "zh",
      "model_used": "chatgpt-detector-roberta-chinese"
    },
    {
      "index": 1,
      "status": "success",
      "is_real": false,
      "confidence": 0.88,
      "detected_language": "en",
      "model_used": "chatgpt-detector-roberta"
    }
  ],
  "created_at": "2026-06-04T10:00:00Z",
  "finish_at": "2026-06-04T10:00:03Z"
}
```

查询响应，`partial`：

```json
{
  "task_id": "abc123",
  "status": "partial",
  "results": [
    {
      "index": 0,
      "status": "success",
      "is_real": true,
      "confidence": 0.93,
      "detected_language": "zh",
      "model_used": "chatgpt-detector-roberta-chinese"
    },
    {
      "index": 1,
      "status": "failed",
      "error": "text is empty"
    }
  ],
  "created_at": "2026-06-04T10:00:00Z",
  "finish_at": "2026-06-04T10:00:02Z"
}
```

查询响应，`failed`，参数级错误：

```json
{
  "task_id": "abc123",
  "status": "failed",
  "results": null,
  "error": "texts cannot be empty",
  "created_at": "2026-06-04T10:00:00Z",
  "finish_at": "2026-06-04T10:00:01Z"
}
```

查询响应，`failed`，所有文本均失败：

```json
{
  "task_id": "abc123",
  "status": "failed",
  "results": [
    {
      "index": 0,
      "status": "failed",
      "error": "text is empty"
    },
    {
      "index": 1,
      "status": "failed",
      "error": "text too short"
    }
  ],
  "created_at": "2026-06-04T10:00:00Z",
  "finish_at": "2026-06-04T10:00:01Z"
}
```

查询响应，`id` 不存在：

```json
{ "error": "task not found" }
```

## 3. 列出所有任务

```bash
curl http://<backend>/detect/text/list
```

列表响应：

```json
[
  {
    "task_id": "abc123",
    "status": "completed",
    "created_at": "2026-06-04T10:00:00Z",
    "finish_at": "2026-06-04T10:00:03Z"
  },
  {
    "task_id": "def456",
    "status": "partial",
    "created_at": "2026-06-04T10:01:00Z",
    "finish_at": "2026-06-04T10:01:02Z"
  },
  {
    "task_id": "ghi789",
    "status": "pending",
    "created_at": "2026-06-04T10:02:00Z"
  }
]
```

## 4. 字段说明

| 字段 | 含义 |
| --- | --- |
| `index` | 对应提交时 `texts` 数组中的下标 |
| `status` | 单条文本检测状态，`success` 或 `failed` |
| `is_real` | `true` 表示更可能由人类撰写，`false` 表示更可能由 AI 生成 |
| `confidence` | 当前 `is_real` 判断的置信度 |
| `detected_language` | 服务端自动识别出的语言，如 `zh`、`en` |
| `model_used` | 本条文本实际使用的检测模型 |

## 5. 错误响应

`failed` 有两种情形：

1. 参数级错误，例如 `texts` 缺失、`texts` 为空数组，此时 `results` 为 `null`，任务级 `error` 说明原因。
2. 所有文本均失败，此时 `results` 为数组，每个元素各自带 `status: failed` 和 `error`。

单条文本失败不会阻塞同批次中其他文本的检测。当批次中至少有一条成功且至少有一条失败时，任务级 `status` 为 `partial`。

## 6. 注意事项

- `texts` 必须为非空数组。
- 每条文本去除首尾空白后不能为空。
- 建议单条文本最少 20 个字符；过短文本可能返回 `text too short`。
- 建议单条文本最大长度限制为 5000 字符，超过限制可返回 `text too long`。
- 服务端自动识别语言：中文文本使用 `chatgpt-detector-roberta-chinese`，其他文本默认使用 `chatgpt-detector-roberta`。
- 结果中不返回原始文本，仅返回 `index`，避免敏感文本在接口响应和日志中泄露。
- 预计耗时：约 1 秒/条，具体耗时取决于文本长度和批量数量。
