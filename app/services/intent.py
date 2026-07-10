# 의도 파악

from dataclasses import dataclass


@dataclass
class IntentResult:
    intent: str
    confidence: float
    is_company_info: bool
    use_documents: bool  # 인사가 아닌 지식형 질문이면 문서 요약을 수행


INTENT_KEYWORDS: dict[str, list[str]] = {
    "company_info": [
        "회사",
        "마그론",
        "소개",
        "연혁",
        "비전",
        "팀",
        "about",
        "company",
        "introduction",
        "about us",
        "magron",
    ],
    "product_inquiry": [
        "제품",
        "서비스",
        "솔루션",
        "기능",
        "가격",
        "요금",
        "product",
        # 실제 제품 문서 키워드
        "페로플루이드",
        "자성유체",
        "ferrofluid",
        "자석",
        "magnet",
        "피드스루",
        "feedthrough",
        "디스플레이",
        "display",
        "오일",
        "oil",
        "magoil",
        "스펙",
        "사양",
        "spec",
    ],
    "support": ["문의", "지원", "오류", "버그", "도움", "help", "contact"],
    "greeting": ["안녕", "하이", "hello", "hi", "반가"],
    "general": [],
}

# 인사(greeting)를 제외한 나머지는 문서 요약이 필요한 지식형 질문으로 본다.
NON_DOCUMENT_INTENTS = {"greeting"}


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
            # 키워드 매칭이 없어도 일반 질문일 수 있으므로 문서 요약은 수행한다.
            return IntentResult(
                intent="general",
                confidence=0.5,
                is_company_info=False,
                use_documents=True,
            )

        best_intent = max(scores, key=scores.get)
        return IntentResult(
            intent=best_intent,
            confidence=min(scores[best_intent] + 0.3, 1.0),
            is_company_info=best_intent == "company_info",
            use_documents=best_intent not in NON_DOCUMENT_INTENTS,
        )
