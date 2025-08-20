import os
import sys
import traceback
import json
from dataclasses import asdict
from botbuilder.core import MemoryStorage, TurnContext, MessageFactory
from botbuilder.schema import (
    ActivityTypes,
    CardAction,
    ActionTypes as BotBuilderActionTypes,  
    SuggestedActions,
    ChannelAccount,
)
from teams import Application, ApplicationOptions, TeamsAdapter
from teams.ai import AIOptions
from teams.ai.models import AzureOpenAIModelOptions, OpenAIModel
from teams.ai.planners import ActionPlanner, ActionPlannerOptions
from teams.ai.prompts import PromptManager, PromptManagerOptions
from teams.state import TurnState
from teams.feedback_loop_data import FeedbackLoopData
from teams.ai.actions import ActionTypes, ActionTurnContext
from my_data_source import MyDataSource
from custom_say_command import say_command
from config import Config

config = Config()
script_dir = os.path.dirname(os.path.abspath(__file__))
config_path = os.path.join(script_dir, "suggestions_config.json")
    
with open(config_path, "r", encoding="utf-8") as f:
    SUGGESTED_QUESTIONS = json.load(f)
SUGGESTION_MAP = {
    item["displayText"]: item["intelligentQuery"] for item in SUGGESTED_QUESTIONS
}
print("Successfully loaded suggestions from suggestions_config.json")

model: OpenAIModel
model = OpenAIModel(
    AzureOpenAIModelOptions(
        api_key=config.AZURE_OPENAI_API_KEY,
        default_model=config.AZURE_OPENAI_MODEL_DEPLOYMENT_NAME,
        endpoint=config.AZURE_OPENAI_ENDPOINT,
    )
)

prompts = PromptManager(PromptManagerOptions(prompts_folder=f"{os.getcwd()}/prompts"))
my_data_source = MyDataSource("hybrid-retriever-KnowledgeBase-google-fallback")
prompts.add_data_source(my_data_source)

planner = ActionPlanner(
    ActionPlannerOptions(model=model, prompts=prompts, default_prompt="chat")
)

# Define storage and application
storage = MemoryStorage()
bot_app = Application[TurnState](
    ApplicationOptions(
        bot_app_id=config.APP_ID,
        storage=storage,
        adapter=TeamsAdapter(config),
        ai=AIOptions(planner=planner, enable_feedback_loop=True),
    )
)

### Add a handler for when the user starts a conversation ###
@bot_app.activity(ActivityTypes.conversation_update)
async def on_conversation_update(context: TurnContext, _state: TurnState):
    """
    Sends a welcome message with suggested questions when a new user joins the conversation.
    """
    if context.activity.members_added:
        for member in context.activity.members_added:
            # Greet anyone that is not the bot itself
            if member.id != context.activity.recipient.id:
                welcome_text = "Welcome! I'm here to help. You can ask me a question or start with one of the suggestions below."
                actions = [
                    CardAction(
                        type=BotBuilderActionTypes.im_back, # Sends the title as a message from the user
                        title=suggestion["displayText"],
                        value=suggestion["displayText"],
                    )
                    for suggestion in SUGGESTED_QUESTIONS
                ]
                welcome_message = MessageFactory.text(welcome_text)
                welcome_message.suggested_actions = SuggestedActions(actions=actions)
                
                await context.send_activity(welcome_message)


@bot_app.ai.action(ActionTypes.SAY_COMMAND)
async def on_say(context: ActionTurnContext, state: TurnState):
    # This function now correctly passes the AI's response directly to the command handler.
    return await say_command(context, state, context.data, feedback_loop_enabled=True)


### Add a message handler to intercept and modify user queries ###
@bot_app.activity(ActivityTypes.message)
async def on_message(context: TurnContext, state: TurnState):
    """
    This handler is called for every message from the user.
    It checks if the user's input is a pre-defined suggestion and, if so,
    replaces it with the more detailed "intelligent query" before the AI runs.
    """
    # Get the incoming text from the user, removing any leading/trailing whitespace
    user_input = context.activity.text.strip()
    intelligent_query = SUGGESTION_MAP.get(user_input)

    if intelligent_query:
        print(f"Mapped user input '{user_input}' to intelligent query: '{intelligent_query}'")
        # Overwrite text on the activity object (This is the text that AI planner will now use as its input.).
        context.activity.text = intelligent_query
    
    # After potentially modifying the query, we explicitly call the AI to continue the processing chain.
    await bot_app.ai.run(context, state)
    return True # Signify that the activity has been handled

@bot_app.error
async def on_error(context: TurnContext, error: Exception):
    # This check writes out errors to console log .vs. app insights.
    print(f"\n [on_turn_error] unhandled error: {error}", file=sys.stderr)
    traceback.print_exc()
    await context.send_activity("The agent encountered an error or bug.")


@bot_app.feedback_loop()
async def feedback_loop(
    _context: TurnContext, _state: TurnState, feedback_loop_data: FeedbackLoopData
):
    # Add custom feedback process logic here.
    print(f"Your feedback is:\n{json.dumps(asdict(feedback_loop_data), indent=4)}")



