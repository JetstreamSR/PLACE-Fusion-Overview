"""浏览地名匹配结果只读本机缓存，包括没有凭据或缓存不完整的情况。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from workbench.evaluation import smart_match as match


class MatchCacheReadTest(unittest.TestCase):
    def setUp(self):
        self.cache = Path(self.enterContext(tempfile.TemporaryDirectory())) / "cache"
        self.pair = ("德国", "München", "德国", "慕尼黑")
        self.decision = dict(country="相同", city="相同", reason="同一城市。")
        self.config = dict(backend="api", model="test", effort="medium", version=match.VERSION)
        for target in ("workbench.evaluation.smart_match.ResponsesClient",
                       "workbench.common.codex_gpt.check_login", "subprocess.run", "socket.socket.connect"):
            self.enterContext(patch(target, side_effect=AssertionError(f"不可调用 {target}")))

    def test_no_cache_does_not_create_directories_or_connect(self):
        for backend in ("api", "codex"):
            config = dict(self.config, backend=backend)
            self.assertEqual(match.cached_matches([self.pair], config, cache_dir=self.cache), {})
            self.assertFalse(self.cache.exists())

    def test_only_valid_hits_and_no_repair_on_read(self):
        missing = ("法国", "Paris", "法国", "巴黎")
        corrupt = ("德国", "Berlin", "德国", "柏林")
        no_city = ("Deutschland", "", "德国", "")
        for pair in (self.pair, no_city):
            match._write(self.cache / (match._key(self.config, pair) + ".json"), self.decision)
        (self.cache / (match._key(self.config, corrupt) + ".json")).write_bytes(b"{")
        before = {p: p.read_bytes() for p in self.cache.iterdir()}
        pairs = [self.pair, self.pair, missing, corrupt, no_city]
        with patch.object(match, "_write", side_effect=AssertionError("浏览时不能写入缓存")):
            self.assertEqual(match.cached_matches(iter(pairs), self.config, self.cache),
                             {self.pair: self.decision})
            self.assertEqual(match.cached_matches(pairs, dict(self.config, backend="codex"), self.cache), {})
        self.assertEqual({p: p.read_bytes() for p in self.cache.iterdir()}, before)
