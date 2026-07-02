import os
import json
from typing import Annotated, TypedDict, Dict, Any
from dotenv import load_dotenv

from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# Pydantic enforcement structure
class InvestmentDecision(BaseModel):
    decision: str = Field(description="The investment action: BUY, HOLD, or SELL")
    rationale: str = Field(description="A brief explanation for the decision")

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    analysis: str 

# Streaming parameter MUST be True for token streaming to function
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1, streaming=True)

def fetch_and_analyze_node(state: AgentState):
    """Compiles basic analysis context using the most recent input sentence."""
    last_user_msg = ""
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            last_user_msg = msg.content
            break
            
    compiled_analysis = f"--- Financial Deep Dive Context for: '{last_user_msg}' ---\n" \
                        f"Market liquidity is sustained. Multiples remain elevated but high-alpha " \
                        f"secular tails are offsetting underlying near-term macroeconomic headwinds."
    return {"analysis": compiled_analysis}

def evaluate_decision_node(state: AgentState):
    """Enforces rigid JSON output schema parameters matching our Pydantic properties."""
    schema_json = json.dumps(
        convert_to_openai_tool(InvestmentDecision)["function"]["parameters"]["properties"], 
        indent=2
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", 
         "### SYSTEM INSTRUCTION ###\n"
         "You are a binary financial gatekeeper. Read the analysis text data and output an investment verdict.\n\n"
         "CRITICAL RULES:\n"
         "- Do NOT duplicate the deep dictionary layers found inside the text data.\n"
         "- Do NOT respond with keys like 'financialHealth' or 'metrics'. Only use the schema layout below.\n\n"
         "REQUIRED JSON SCHEMA:\n"
         "You MUST respond with a valid JSON object matching this structure layout exact syntax:\n"
         "{schema_format}\n\n"
         "### ANALYSIS TARGET CONTENT ###\n"
         "<data>\n"
         "{analysis}\n"
         "</data>"),
        MessagesPlaceholder(variable_name="messages")
    ])
    
    structured_llm = llm.with_structured_output(InvestmentDecision, method="json_mode")
    chain = prompt | structured_llm
    
    verdict = chain.invoke({
        "analysis": state["analysis"],
        "schema_format": schema_json,
        "messages": state["messages"]
    })
    
    ai_string_response = AIMessage(content=json.dumps(verdict.model_dump()))
    return {"messages": [ai_string_response]}

# Compile Graph State Logic
workflow = StateGraph(AgentState)
workflow.add_node("fetch_and_analyze", fetch_and_analyze_node)
workflow.add_node("evaluate_decision", evaluate_decision_node)

workflow.add_edge(START, "fetch_and_analyze")
workflow.add_edge("fetch_and_analyze", "evaluate_decision")
workflow.add_edge("evaluate_decision", END)

memory = MemorySaver()
agent_app = workflow.compile(checkpointer=memory)