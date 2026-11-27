import json
from typing import Dict, Any, List, Optional
from app.config import settings
from app.tools.registry import ToolRegistry
from app.llm.factory import get_llm_provider
from app.database.connection import get_db_session
from app.database.models import Conversation, ConversationMessage, MemoryOperation
from app.core.logging import logger

AGENT_SYSTEM_PROMPT = """
You are an autonomous AI Agent equipped with a persistent long-term GraphRAG memory system.
Your mission is to understand user requests, search or update your memory using the provided tools,
and formulate fully grounded, precise answers.

GUIDELINES:
1. When asked factual or relationship questions, check memory with 'search_memory' or traverse related entities with 'get_related_entities' or 'traverse_graph'.
2. When asked to remember something, call 'add_memory'.
3. For multi-hop questions (e.g. "Where does Rahul's collaborator work?"), inspect intermediate entities and traverse connected relationships.
4. Ground your final answers strictly on retrieved evidence. If the memory doesn't contain the answer, explicitly state that rather than hallucinating.
"""

class MemoryAgent:
    

    def __init__(self, user_id: str, conversation_id: Optional[str] = None):
        self.user_id = user_id
        self.conversation_id = conversation_id
        self.tool_registry = ToolRegistry(user_id=user_id)
        self.llm = get_llm_provider()
        self.max_iterations = settings.MAX_TOOL_ITERATIONS

    def chat(self, user_message: str) -> Dict[str, Any]:
        
        logger.info(f"Agent received message: '{user_message}' for user {self.user_id}")
        tool_schemas = self.tool_registry.get_schemas()

        messages: List[Dict[str, Any]] = [
            {"role": "user", "content": user_message}
        ]
        tool_call_log: List[Dict[str, Any]] = []
        executed_call_signatures = set()

        final_answer = ""
        iterations = 0

        while iterations < self.max_iterations:
            iterations += 1
            logger.debug(f"Agent iteration {iterations}/{self.max_iterations}")

            step_response = self.llm.chat_step(
                messages=messages,
                tools_schema=tool_schemas,
                system_instruction=AGENT_SYSTEM_PROMPT
            )

            # Case A: Final Answer
            if step_response.get("type") == "final_answer":
                final_answer = step_response.get("content", "")
                break

            # Case B: Tool Call
            elif step_response.get("type") == "tool_call":
                tool_name = step_response.get("name")
                tool_args = step_response.get("args", {})

                # Safeguard: prevent infinite identical loops
                call_sig = (tool_name, json.dumps(tool_args, sort_keys=True))
                if call_sig in executed_call_signatures:
                    logger.warning(f"Detected repeated identical tool call {tool_name}. Breaking loop.")
                    messages.append({
                        "role": "tool",
                        "name": tool_name,
                        "content": "Tool was already executed with identical arguments. Please synthesize your final answer."
                    })
                    continue

                executed_call_signatures.add(call_sig)

                # Execute tool
                tool_result = self.tool_registry.execute(tool_name, tool_args)
                tool_call_log.append({
                    "iteration": iterations,
                    "tool": tool_name,
                    "args": tool_args,
                    "result": tool_result
                })

                # Feed result back to the LLM
                messages.append({
                    "role": "assistant",
                    "content": f"Invoking tool {tool_name} with args {tool_args}"
                })
                messages.append({
                    "role": "tool",
                    "name": tool_name,
                    "content": json.dumps(tool_result, ensure_ascii=False)
                })

            else:
                final_answer = str(step_response)
                break

        if not final_answer and tool_call_log:
            # Fallback synthesis if max iterations reached
            last_result = tool_call_log[-1]["result"]
            final_answer = f"Based on retrieved memory: {json.dumps(last_result)}"

        # Save conversation history to SQLite if conversation_id provided
        if self.conversation_id:
            with get_db_session() as session:
                msg_user = ConversationMessage(
                    conversation_id=self.conversation_id,
                    role="user",
                    content=user_message,
                    user_id=self.user_id
                )
                msg_assistant = ConversationMessage(
                    conversation_id=self.conversation_id,
                    role="assistant",
                    content=final_answer,
                    user_id=self.user_id
                )
                session.add_all([msg_user, msg_assistant])

        return {
            "answer": final_answer,
            "tool_calls": tool_call_log,
            "iterations": iterations
        }
