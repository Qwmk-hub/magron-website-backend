# 의도 파악

from dataclasses import dataclass


@dataclass
class IntentResult:
    intent: str
    confidence: float


INTENT_KEYWORDS: dict[str, list[str]] = {
    "company_info": ["회사", "마그론", "소개", "연혁", "비전", "팀", "about"],
    "product_inquiry": ["제품", "서비스", "솔루션", "기능", "가격", "요금", "product"],
    "support": ["문의", "지원", "오류", "버그", "도움", "help", "contact"],
    "greeting": ["안녕", "하이", "hello", "hi", "반가"],
    "general": [],
}


class IntentService:
    def detect(self, message: str) -> IntentResult:
        text = message.lower().strip()
        scores: dict[str, float] = {}

        for intent, keywords in INTENT_KEYWORDS.items():
            if intent == "general":
                continue
            hits = sum(1 for kw in keywords if kw in text)
            if hits:
                scores[intent] = hits / len(keywords)

        if not scores:
            return IntentResult(intent="general", confidence=0.5)

        best_intent = max(scores, key=scores.get)
        return IntentResult(intent=best_intent, confidence=min(scores[best_intent] + 0.3, 1.0))
