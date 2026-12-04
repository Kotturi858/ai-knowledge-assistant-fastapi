
import json
from openai import OpenAI

from app.core.config import settings


class ToolSelector:

    def __init__(self):
        self.client = OpenAI(
            api_key=settings.OPENAI_API_KEY
        )

    def select_tools(self, question: str):

        available_tools = {
            "knowledge_base": (
                "Search company policies, procedures "
                "and internal documentation."
            ),
            "asset_lookup": (
                "Check devices assigned to an employee."
            )
        }

        prompt = f"""
        You are an enterprise tool-selection assistant.

        User question:
        {question}

        Available tools:
        {json.dumps(available_tools)}

        Rules:
        1. Select only tools from the available tools list.
        2. Use knowledge_base for company policies and procedures.
        3. Use asset_lookup for employee-specific device information.
        4. Select multiple tools when the question requires them.
        5. Do not select unnecessary tools.

        Return valid JSON in this format:
        {{
            "required_tools": ["knowledge_base"]
        }}
        """

        response = self.client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "Select the minimum required enterprise tools."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            response_format={"type": "json_object"},
            temperature=0
        )

        result = json.loads(
            response.choices[0].message.content
        )

        selected_tools = result.get("required_tools", [])

        # Validate LLM output against the permitted tools
        allowed_tools = set(available_tools.keys())

        selected_tools = [
            tool for tool in selected_tools
            if tool in allowed_tools
        ]

        return selected_tools or ["knowledge_base"]
