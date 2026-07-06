# 도구 탐색 및 선택

from dataclasses import dataclass

from app.models.schemas import ToolInfo


@dataclass
class Tool:
    name: str
    description: str
    intents: list[str]


TOOL_REGISTRY: list[Tool] = [
    Tool(
        name="company_rag",
        description="회사 소개·연혁·비전 등 내부 문서 검색",
        intents=["company_info", "general", "greeting"],
    ),
    Tool(
        name="product_rag",
        description="제품·서비스·요금 관련 문서 검색",
        intents=["product_inquiry", "general"],
    ),
    Tool(
        name="faq_rag",
        description="자주 묻는 질문(FAQ) 문서 검색",
        intents=["support", "product_inquiry", "general"],
    ),
    Tool(
        name="contact_handler",
        description="문의·지원 채널 안내",
        intents=["support"],
    ),
]


class ToolService:
    def select(self, intent: str) -> list[ToolInfo]:
        selected: list[ToolInfo] = []
        for tool in TOOL_REGISTRY:
            if intent in tool.intents:
                selected.append(
                    ToolInfo(name=tool.name, description=tool.description, used=True)
                )
        if not selected:
            selected.append(
                ToolInfo(
                    name="company_rag",
                    description="기본 회사 문서 검색",
                    used=True,
                )
            )
        return selected

    def get_rag_sources(self, tools: list[ToolInfo]) -> list[str]:
        sources: set[str] = set()
        for tool in tools:
            if tool.name == "company_rag":
                sources.update(["about", "team"])
            elif tool.name == "product_rag":
                sources.add("products")
            elif tool.name == "faq_rag":
                sources.add("faq")
            elif tool.name == "contact_handler":
                sources.add("contact")
        return list(sources) if sources else ["about", "products", "faq"]
