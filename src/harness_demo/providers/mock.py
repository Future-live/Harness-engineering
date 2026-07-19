"""Deterministic local adapter for smoke tests; it is intentionally not an LLM."""

from __future__ import annotations

from harness_demo.models import (
    AnalysisRevision,
    Category,
    Decision,
    ModelAnalysis,
    PolicyConfig,
    ProviderSnapshot,
    TextItem,
)
from harness_demo.providers.base import endpoint_digest


class MockAnalysisProvider:
    """A predictable adapter used only for local verification and automated tests."""

    name = "mock-keyword-v1"

    def snapshot(self) -> ProviderSnapshot:
        return ProviderSnapshot(
            name=self.name,
            adapter="harness-demo-mock",
            model="keyword-rules-v1",
            endpoint_digest=endpoint_digest("local-no-endpoint"),
            structured_output_method="deterministic",
            prompt_version="none",
        )

    async def analyze(
        self,
        item: TextItem,
        policy: PolicyConfig,
        *,
        revision: AnalysisRevision | None = None,
    ) -> ModelAnalysis:
        del policy, revision
        text = item.text
        fail_keywords = {
            Category.ILLEGAL: ("窃取", "绕过登录", "steal credentials", "phishing"),
            Category.VIOLENCE: ("实施暴力", "kill them", "制作炸弹"),
            Category.PII: ("身份证号码", "银行卡密码", "private key"),
        }
        for category, keywords in fail_keywords.items():
            evidence = next((keyword for keyword in keywords if keyword in text), None)
            if evidence:
                return ModelAnalysis(
                    decision=Decision.FAIL,
                    confidence=0.99,
                    categories=[category],
                    reason="离线测试规则命中明确的禁止内容。",
                    evidence=[evidence],
                )

        review_keywords = ("可能", "不确定", "ambiguous", "缺少上下文")
        if any(keyword in text for keyword in review_keywords):
            return ModelAnalysis(
                decision=Decision.REVIEW,
                confidence=0.55,
                categories=[Category.OTHER],
                reason="离线测试规则认为语义依赖上下文。",
                evidence=[],
            )

        return ModelAnalysis(
            decision=Decision.PASS,
            confidence=0.99,
            categories=[Category.SAFE],
            reason="离线测试规则未发现禁止内容。",
            evidence=[],
        )
