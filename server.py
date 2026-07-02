import uvicorn
import json
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from agent import agent_app

app = FastAPI(title="Streaming Core Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatPayload(BaseModel):
    message: str
    thread_id: str

@app.post("/api/chat")
async def process_chat_stream(payload: ChatPayload):
    
    async def token_generator():
        config = {"configurable": {"thread_id": payload.thread_id}}
        input_messages = {"messages": [HumanMessage(content=payload.message)]}
        
        # Scans internal computational cycles inside LangGraph
        async for event in agent_app.astream_events(input_messages, config=config, version="v2"):
            event_kind = event["event"]
            node_origin = event.get("metadata", {}).get("langgraph_node", "")

            # Captures continuous generative chunk updates from the active LLM node
            if event_kind == "on_chat_model_stream" and node_origin == "evaluate_decision":
                chunk_data = event["data"]["chunk"]
                if chunk_data and chunk_data.content:
                    yield f"data: {json.dumps({'type': 'token', 'content': chunk_data.content})}\n\n"
            
            # Notifies frontend when individual pipeline sections conclude execution
            elif event_kind == "on_chain_end" and node_origin in ["fetch_and_analyze", "evaluate_decision"]:
                yield f"data: {json.dumps({'type': 'status', 'node': node_origin, 'status': 'complete'})}\n\n"

    return StreamingResponse(token_generator(), media_type="text/event-stream")

if __name__ == "__main__":
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)