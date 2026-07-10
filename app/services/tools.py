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
        name="company_docs",
        description="회사 소개·연혁·비전 등 내부 문서 요약",
        intents=["company_info", "general", "greeting"],
    ),
    Tool(
        name="product_docs",
        description="제품·서비스·요금 관련 문서 요약",
        intents=["product_inquiry", "general"],
    ),
    Tool(
        name="faq_docs",
        description="자주 묻는 질문(FAQ) 문서 요약",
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
                    name="company_docs",
                    description="기본 회사 문서 요약",
                    used=True,
                )
            )
        return selected
