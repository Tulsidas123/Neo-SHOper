import json
from botbuilder.core import MessageFactory, TurnContext
from botframework.connector import Channels
from teams.ai.citations import AIEntity, ClientCitation, Appearance
from teams.utils import snippet
from teams.utils.citations import format_citations_response, get_used_citations
from typing import Dict, Any

async def say_command(context: TurnContext, state: Any, data: Dict[str, Any], feedback_loop_enabled: bool = False) -> str:
    """
    Executes the say command, sending a message to the user with the AI's response.
    This version is updated to be robust against different input data structures.
    """
    response_content = ""
    # Safely access the response content, whether data is an object or a dict.
    if hasattr(data, "response") and data.response and hasattr(data.response, "content"):
        # This handles the standard object from the AI planner (e.g., data.response.content)
        response_content = data.response.content
    elif isinstance(data, dict) and data.get("response"):
        # This handles a potential dictionary payload from custom logic
        response_obj = data.get("response")
        if isinstance(response_obj, dict) and response_obj.get("content"):
            response_content = response_obj.get("content")
        elif isinstance(response_obj, str):
            response_content = response_obj
            
    # If, after all checks, we have no valid content, exit gracefully.
    if not response_content:
        return ""
    is_teams_channel = context.activity.channel_id == Channels.ms_teams
    content = ""
    result = None

    try:
        # The rest of the function now uses `response_content` instead of `data.response.content`
        result = json.loads(response_content)
    except json.JSONDecodeError as error:
        print(f"Response is not valid JSON, sending the raw text. error: {error}")
        message = MessageFactory.text(response_content) # Use the safe variable
        message.entities = [AIEntity(citation=None, additional_type=["AIGeneratedContent"])]
        if is_teams_channel:
            message.channel_data = {"feedbackLoopEnabled": feedback_loop_enabled}
        await context.send_activity(message)
        return ""

    citations = []
    position = 1

    if result and result.get("results") and len(result["results"]) > 0:
        for content_item in result["results"]:
            if content_item.get("citationTitle") and len(content_item["citationTitle"]) > 0:
                client_citation = ClientCitation(
                    position=position,
                    appearance=Appearance(
                        name=content_item.get("citationTitle") or f"Document #{position}",
                        url=content_item.get("citationUrl"),
                        abstract=snippet(content_item.get("citationContent"), 400),
                    ),
                )
                content += f"{content_item.get('answer')}[{position}]<br>"
                position += 1
                citations.append(client_citation)
            else:
                content += f"{content_item.get('answer')}<br>"
    else:
        # Fallback to the response_content if it wasn't valid JSON with results
        content = response_content

    if is_teams_channel:
        content = content.replace("\n", "<br>")

    content_text = format_citations_response(content) if len(citations) < 1 else content
    referenced_citations = get_used_citations(content_text, citations) if len(citations) > 0 else None

    message = MessageFactory.text(content_text)
    message.entities = [
        AIEntity(
            citation=(referenced_citations if referenced_citations else []),
            additional_type=["AIGeneratedContent"],
        ),
    ]

    if is_teams_channel:
        message.channel_data = {"feedbackLoopEnabled": feedback_loop_enabled}
    await context.send_activity(message)
    return ""