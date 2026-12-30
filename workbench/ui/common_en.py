"""Shared messages from scoring, saved runs, configuration and image handling."""

MESSAGES = {
    "自动匹配 data 目录下的答案表，核对文件名和图片摘要。也可以上传本批的 CSV / XLSX。":
        "Match files in data/ by filename and image hash, or upload a CSV or XLSX for this run.",
    "操作未完成，请检查文件与配置。{}": "Check the files and settings. {}",
    "GPT_BACKEND 仅支持 api 或 codex。": "Set GPT_BACKEND to api or codex.",
    "请配置 LANGSMITH_API_KEY 或关闭 GEO_TRACE。": "Set LANGSMITH_API_KEY or disable GEO_TRACE.",
    "模型响应流中断，未收到完整结果": "The response stream ended early.",
    "OpenAI {}接口返回 {}，请检查模型权限、额度与请求配置。":
        "OpenAI {} returned {}. Check model access, quota and request settings.",
    "OpenAI {}请求未成功，请检查网络与服务状态。": "OpenAI {} request failed. Check your connection and service status.",
    "{}需要配置 OPENAI_API_KEY。": "Set OPENAI_API_KEY for {}.",
    "未知": "Unknown", "国家未知": "Country unknown", "城市未知": "City unknown",
    "国家别名 · {}　城市别名 · {}": "Country aliases · {}   City aliases · {}",
    "未标记": "No flags", "证据或框缺失": "Missing evidence or box",
    "依赖可移动线索": "Movable object", "依赖叠加信息": "Overlay text",
    "国家依据不足": "Weak country evidence", "城市依据不足": "Weak city evidence",
    "证据冲突未消解": "Conflicting evidence",
    "两路候选给出同一国家和城市，融合只保留国家。请核查城市依据。":
        "Both candidates named the same city. Fusion kept only the country. Check the city evidence.",
    "两路候选给出同一国家和城市，融合后未能定位。请核查共同线索。":
        "Both candidates named the same city, but fusion abstained. Check the shared clues.",
    "两路候选给出同一国家，融合后未能定位。请核查共同线索。":
        "Both candidates named the same country, but fusion abstained. Check the shared clues.",
    "有候选提供了经核验的国家线索，融合后未能定位。请核查该线索是否指向现场。":
        "Fusion abstained despite a verified country clue. Check whether the clue refers to this scene.",
    "找不到 Codex CLI。请安装 Codex 或检查 CODEX_CLI_PATH。":
        "Install Codex CLI or check CODEX_CLI_PATH.",
    "无法检查本机 Codex 登录，请核对 CLI 路径和执行权限。":
        "Could not check your Codex login. Check the CLI path and execution permissions.",
    "本机 Codex 尚未使用 ChatGPT 登录。请运行 codex login 并选择 ChatGPT 登录。":
        "Run codex login and sign in with ChatGPT.",
    "请在 .env 或环境变量中设置 DASHSCOPE_API_KEY，保存后重新启动程序。":
        "Set DASHSCOPE_API_KEY in .env or the environment and restart the app.",
    "请在 .env 中填写评审模型 JUDGE_MODEL。": "Set JUDGE_MODEL in .env.",
    "请在 .env 中填写地名翻译与评审共用的 JUDGE_MODEL。": "Set JUDGE_MODEL for translation and review in .env.",
    "文件名重复": "Duplicate filename", "无法连接服务": "Service unreachable", "请求超时": "Request timed out",
    "该批次正在运行，请刷新历史记录查看进度。": "This run is active. Refresh History to see its progress.",
    "技术失败 · {}": "Technical error · {}",
    "图片内容与首轮不一致。": "Image content has changed since prediction.",
    "请选择原始图片文件夹": "Select the source image folder",
    "选择原始图片文件夹": "Select the source image folder",
    "分数": "Score", "样本数": "Images", "平均置信度": "Mean confidence", "命中率": "Accuracy",

    "体验离线示例": "Explore offline demo",
    "无需密钥，查看三张示例图的定位、证据框与评分。": "Inspect three saved predictions, their evidence boxes and scores. No API key needed.",
    "未匹配": "No match", "无标注": "Unlabeled", "缺失预测": "Missing prediction",
    "直接匹配": "Direct match", "智能匹配": "AI match", "别名匹配": "Alias match",
    "国家和城市名称一致。": "Both country and city names match.",
    "繁简统一": "Chinese script conversion", "去掉市级后缀": "removing the city suffix",
    "本地名称归一化": "local normalization",
    "{}后，国家和城市匹配。": "Country and city match after {}.",
    "缺少有效预测。": "No valid prediction.", "技术失败，未取得有效预测。": "Prediction failed.",
    "缺少国家标注。": "No country label.", "未报出国家和城市。": "No country or city reported.",
    "国家不同，城市不计命中。": "Countries differ, so the city cannot count as a match.",
    "城市无标注。": "No city label.", "未报出城市。": "No city reported.",
    "地名层级不同，城市不计命中。": "Different administrative levels. No city match.",
    "国家匹配。": "Country matches.", "国家主名称未匹配。": "Primary country names differ.",
    "国家匹配，城市主名称未匹配。": "Country matches. Primary city names differ.",
    "原名或别名命中仅供参考。": "Original-name and alias matches are shown separately.",
    "智能核对未完成，沿用本地结果。": "AI matching did not finish. Local scores are shown.",
    "智能判断与本地国家匹配冲突，沿用本地结果。": "AI and local country matches disagree. The local result takes precedence.",
    "预测字段不完整，只按本地规则核对。": "Incomplete prediction. Only local rules were used.",
    "名称过长或包含控制字符，只按本地规则核对。": "Invalid or overly long name. Only local rules were used.",
    "智能地名匹配 · 随包记录 {} · 原判定 {} · 离线复用 {} 组。本次输入 0 Token，输出 0 Token。":
        "Saved AI matches · {} · {} · {} pairs reused offline. No tokens used.",
    "本地地名匹配 · 统一简繁、常用名称和市级后缀":
        "Local matching · Chinese character variants, common names and city suffixes",
    "智能地名匹配 · {} · 已核对 {} 组，其中 {} 组来自缓存。{}本次输入 {} Token，输出 {} Token。":
        "AI matching · {} · {} pairs checked, {} cached. {} Tokens in / out · {} / {}",
    "另有 {} 组核对失败，沿用本地结果。": "Used local scores for {} failed checks.",
    "评审配置 C": "Reviewer C", "记录日期 {}": "Recorded {}",
    "补跑 {} 张，沿用 {} 张。": "{} retried, {} retained.",
    "完整复用 {} 张。": "{} results reused in full.",
    "含不同评审配置，整批成绩不能归于单一配置。": "Multiple reviewer configurations contributed to these scores.",
    "含校准记录": "Calibration included", "未记录校准": "No calibration recorded",
    "复用独立预测 {}": "Reused candidates · {}",
    "未给出城市 {} 张，城市命中 {} 张。": "No city reported for {} images. Correct city for {} images.",
    "{} 命中 {} 张，融合命中 {} 张。{}。": "{} · Correct city predictions, {} before fusion and {} after. {}.",
    "命中的图片相同": "The same images were correct",
    "{} 张由错答改对": "{} incorrect to correct", "{} 张由拒答改为答对": "{} abstentions to correct",
    "{} 张由答对改错": "{} correct to incorrect", "{} 张由答对改为拒答": "{} correct to abstention",
    "两路合看": "Both models", "两路命中": "Both correct", "一对一错": "One correct, one wrong",
    "一对一拒": "One correct, one abstained", "两路报错": "Both incorrect",
    "一错一拒": "One incorrect, one abstained", "两路拒答": "Both abstained",
    "两路同一地点均未命中": "Both proposed the same incorrect location",
    "对照": "Comparison", "原作答": "Initial outcome", "图片数": "Images",
    "融合命中": "Fusion correct", "融合报错": "Fusion incorrect", "融合拒答": "Fusion abstained",
    "报错": "Incorrect", "命中": "Correct", "场景": "Scene", "未分组": "Ungrouped",
    "国家准确率（含别名）": "Country accuracy incl. aliases", "城市准确率（含别名）": "City accuracy incl. aliases",
    "已核验 {}/{} 条　支持 {}　矛盾 {}　无法确认 {}　支持率 {}":
        "Checked {}/{} · Supported {} · Contradicted {} · Inconclusive {} · Support rate {}",
    "拒答 {} 张，有效 {} 张，待复核 {} 张。逐框核验 {} 条，支持 {}，矛盾 {}，无法确认 {}。只核对画面与描述。":
        "{} abstentions · {} assessed · {} pending. {} boxes checked against their descriptions. {} supported, {} contradicted, {} inconclusive.",
    "采纳 A": "Adopt A", "采纳 B": "Adopt B", "已纠正": "Corrected",
    "未返回": "Unavailable", "未测": "Not assessed",
    "{}缺少列 {}": "{} is missing columns · {}", "{}存在空文件名": "{} contains a blank filename.",
    "{}文件名重复 {}": "{} contains a duplicate filename · {}",
    "标准答案与本批图片不匹配，请检查文件名、图片摘要和样本数量。":
        "The reference file does not match. Check image names, hashes and counts.",
    "样本数不足": "Too few samples", "图片格式不支持或文件已损坏。": "Unsupported or damaged image.",
    "首次评估请保留原分。请使用你自己拟合的参数，确保模型和提示词配置一致。":
        "Keep the raw scores for your first run. Fit a profile with the same models and prompts before enabling calibration.",
}
