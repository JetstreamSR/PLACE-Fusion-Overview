"""通过已登录 ChatGPT 的 Codex CLI 做一次独立的文本或图文请求。"""

import base64
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from workbench.common.token_usage import token_counts
from workbench.location.vlm import MODEL_TIMEOUT_SECONDS, ConfigurationError


APP_CLI = Path("/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex")


def _executable():
    custom = os.getenv("CODEX_CLI_PATH", "").strip()
    target = os.path.expanduser(custom) if custom else str(APP_CLI) if APP_CLI.is_file() else "codex"
    path = shutil.which(target)
    if not path:
        raise ConfigurationError("找不到 Codex CLI。请安装 Codex 或检查 CODEX_CLI_PATH。")
    return str(Path(path).absolute())


def _environment():
    # 只继承登录、运行环境和联网所需的变量。不要将项目密钥传给子进程。
    allowed = {"HOME", "USER", "USERPROFILE", "PATH", "SYSTEMROOT", "APPDATA", "LOCALAPPDATA",
               "LANG", "LC_ALL", "TMPDIR", "TMP", "TEMP", "CODEX_HOME", "HTTPS_PROXY", "HTTP_PROXY",
               "NO_PROXY", "ALL_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR", "CODEX_CA_CERTIFICATE"}
    return {k: v for k, v in os.environ.items() if k.upper() in allowed}


def check_login():
    """只查登录方式，不发推理请求。API Key 登录不可当作订阅使用。"""
    cli = _executable()
    try:
        status = subprocess.run([cli, "login", "status"], stdin=subprocess.DEVNULL,
                                env=_environment(), capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        raise ConfigurationError("无法检查本机 Codex 登录，请核对 CLI 路径和执行权限。") from None
    if status.returncode or b"logged in using chatgpt" not in (status.stdout + status.stderr).lower():
        raise ConfigurationError("本机 Codex 尚未使用 ChatGPT 登录。请运行 codex login 并选择 ChatGPT 登录。")
    return cli


def _attachments(folder, content, instructions):
    # exec 会先附上所有图片。按原始顺序保留文字中的图号和匿名证据编号。
    prompt = ["只根据本次提供的材料判断。不要调用工具或读取其他文件。"]
    if instructions:
        prompt.append(instructions)
    files = []
    for item in content:
        if item["type"] == "input_text":
            prompt.append(item["text"])
        elif item["type"] == "input_image":
            header, _, data = item["image_url"].partition(",")
            if header != "data:image/jpeg;base64" or not data:
                raise ConfigurationError("Codex 只接受本机预处理后的 JPEG 图片。")
            number = len(files) + 1
            path = folder / f"image-{number}.jpg"
            path.write_bytes(base64.b64decode(data, validate=True))
            files.append(path.name)
            prompt.append(f"【第 {number} 张图】")
        else:
            raise ConfigurationError("Codex 收到不支持的输入类型。")
    if files:
        prompt[0] += "图片按下文标记的顺序附上。"
    return files, "\n\n".join(prompt)


def _failed(output):
    # 终端日志可能包含原图路径、提示词和回复，页面仅展示可操作的错误类别。
    text = output.lower()
    if any(word in text for word in (b"usage limit", b"rate limit", b"quota", b"429", b"usage_limit")):
        detail = "已达到用量或速率限制，请稍后继续"
    elif any(word in text for word in (b"401", b"unauthorized", b"sign in", b"login required")):
        detail = "登录失效，请用 ChatGPT 重新登录"
    elif any(word in text for word in (b"not supported", b"not available", b"unknown model", b"unexpected argument")):
        detail = "当前模型或参数不可用，请检查模型权限、推理强度及 CLI 版本"
    else:
        detail = "调用未完成，请检查网络、模型权限和 CLI 版本"
    raise ConfigurationError(f"Codex CLI {detail}。未切换至 API。")


def structured(cli, model, effort, schema, content, instructions=None):
    """每次使用空目录与临时会话。模型只接收已去除元数据的图和本阶段文字。"""
    try:
        with TemporaryDirectory(prefix="geo-review-") as work:
            folder = Path(work)
            files, prompt = _attachments(folder, content, instructions)
            (folder / "schema.json").write_text(json.dumps(schema, ensure_ascii=False), "utf-8")
            args = [cli, "exec", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
                    "--sandbox", "read-only", "--model", model, "--json",
                    "--output-schema", "schema.json", "--output-last-message", "result.json",
                    "-c", 'forced_login_method="chatgpt"', "-c", 'web_search="disabled"',
                    "-c", "memories.use_memories=false"]
            for feature in ("shell_tool", "unified_exec", "view_image", "plugins", "apps",
                            "image_generation", "memories"):
                args.extend(["-c", f"features.{feature}=false"])
            if effort:
                args.extend(["-c", "model_reasoning_effort=" + json.dumps(effort)])
            for name in files:
                args.extend(["--image", name])
            result = subprocess.run(args, input=prompt.encode(), cwd=folder, env=_environment(),
                                    capture_output=True, timeout=MODEL_TIMEOUT_SECONDS)
            reply = folder / "result.json"
            if result.returncode or not reply.is_file():
                _failed(result.stderr + result.stdout)
            completed = None
            for line in result.stdout.splitlines():
                event = json.loads(line)
                if event["type"] == "turn.failed":
                    _failed(line)
                if event["type"] == "turn.completed":
                    completed = event
            if not completed:
                _failed(result.stderr + result.stdout)
            stats = token_counts(completed.get("usage") or {})
            stats["model"] = completed.get("model")
            return reply.read_text("utf-8").strip(), stats
    except subprocess.TimeoutExpired:
        raise ConfigurationError("Codex CLI 响应超时，请稍后继续。未切换至 API。") from None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise ConfigurationError("Codex CLI 文件或输出异常，请检查本机权限和 CLI 版本。未切换至 API。") from None
