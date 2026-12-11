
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
        4. Select multiple tools when required.
        5. Do not select unnecessary tools.
        6. Extract only the part of the user's question that
        requires knowledge_base.
        7. Do not include asset lookup tasks in knowledge_question.
        8. If knowledge_base is not selected, return an empty
        knowledge_question.

        Return valid JSON:
        {{
            "required_tools": ["knowledge_base"],
            "knowledge_question": "What should I do if my laptop is stolen?"
        }}
        """

        response = self.client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "Select enterprise tools and extract focused tasks."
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

        allowed_tools = set(available_tools.keys())

        selected_tools = [
            tool for tool in result.get("required_tools", [])
            if tool in allowed_tools
        ]

        selected_tools = selected_tools or ["knowledge_base"]

        knowledge_question = result.get("knowledge_question", "").strip()

        if "knowledge_base" not in selected_tools:
            knowledge_question = ""

        elif not knowledge_question:
            knowledge_question = question

        return {
            "required_tools": selected_tools,
            "knowledge_question": knowledge_question
        }
