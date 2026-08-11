# AIGC 文本检测服务 · 部署说明

仓库已包含中英文检测模型（Git LFS）。

## 获取代码

```bash
# 需安装 git-lfs
git lfs install
git clone <仓库地址> aigc_text_detect
cd aigc_text_detect
git lfs pull
```

## 环境要求

- Linux x86_64，Python 3.10+
- NVIDIA GPU（或改用 CPU：`.env` 中 `TEXT_DETECT_DEVICE=cpu`）
- 建议空闲显存 ≥ 2GB

## 安装

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
# 按目标机 CUDA 安装 torch，例如：
# pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
cp .env.example .env
# 按需修改 TEXT_DETECT_DEVICE / 端口
```

## 启动

```bash
# 前台（默认 39080）
bash scripts/start.sh

# 或 tmux
bash scripts/start-tmux.sh
```

```bash
AIGC_PORT=39080 bash scripts/start.sh
```

## 验证

```bash
curl -sS -X POST http://127.0.0.1:39080/detect/text/create \
  -H 'Content-Type: application/json' \
  -d '{"texts":["这是一段足够长的中文检测文本，用于验证接口是否正常工作。","This is a long enough English paragraph for testing."]}'
```

## 说明

- `TEXT_DETECT_LOCAL_FILES_ONLY=true`，离线不访问 HuggingFace
- `TEXT_DETECT_REAL_LABEL=Human`，勿随意修改
- 模型路径默认 `./models/...`，请在仓库根目录启动
