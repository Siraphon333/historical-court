cat << 'EOF' > agents/historical_court/agent.py
import os
import re
from datetime import datetime
from dotenv import load_dotenv

from google.genai import types
from google.adk import Agent
from google.adk.agents import SequentialAgent, ParallelAgent, LoopAgent
from google.adk.models import Gemini
from google.adk.tools.tool_context import ToolContext
from google.adk.tools import exit_loop

from langchain_community.utilities import WikipediaAPIWrapper

load_dotenv()

model_name = os.getenv("MODEL", "gemini-2.5-flash")
RETRY_OPTIONS = types.HttpRetryOptions(initial_delay=1, attempts=6)

api_wrapper = WikipediaAPIWrapper(top_k_results=3, doc_content_chars_max=5000)

# -----------------------
# TOOLS
# -----------------------
def set_topic(tool_context: ToolContext, topic: str) -> dict:
    tool_context.state["topic"] = topic.strip()
    return {"status": "ok", "topic": tool_context.state["topic"]}

def safe_wiki_search(tool_context: ToolContext, query: str) -> dict:
    try:
        text = api_wrapper.run(query)
        return {"ok": True, "text": text}
    except Exception as e:
        return {"ok": False, "text": f"ERROR: {type(e).__name__}: {str(e)}"}

def set_rebalance(tool_context: ToolContext, side: str, keywords: list[str]) -> dict:
    side = (side or "").strip().lower()
    if side not in ("positive", "negative"):
        side = "none"
    tool_context.state["rebalance_needed"] = side
    tool_context.state["rebalance_keywords"] = keywords or []
    return {"status": "ok", "rebalance_needed": side}

def write_verdict_file(tool_context: ToolContext, filename: str, content: str) -> dict:
    safe = re.sub(r"[^a-zA-Z0-9ก-๙ _.-]+", "", (filename or "")).strip()
    safe = re.sub(r"\s+", "_", safe) or "verdict"
    os.makedirs("final_verdicts_output", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"final_verdicts_output/{safe}_{ts}.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    tool_context.state["verdict_file_path"] = path
    return {"status": "ok", "path": path}

# -----------------------
# Step 1: Inquiry
# -----------------------
inquiry_clerk = Agent(
    name="inquiry_clerk",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="รับหัวข้อประวัติศาสตร์จากผู้ใช้และบันทึกลง session state",
    instruction="""
คุณคือเสมียนศาลจำลอง

- ถ้ายังไม่มี TOPIC ใน state ให้ถามผู้ใช้ว่าอยากให้ศาลพิจารณาเรื่องอะไร
- เมื่อผู้ใช้ตอบหัวข้อมา ให้เรียก tool set_topic เพื่อบันทึกลง state["topic"]
- จากนั้นบอกว่าจะเริ่มสืบสวน 2 ฝั่ง

TOPIC ปัจจุบัน: { topic? }
""",
    tools=[set_topic],
)

# -----------------------
# Step 2: Parallel Investigation
# -----------------------
admirer = Agent(
    name="admirer",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="ฝ่ายชื่นชม: รวบรวมเฉพาะความสำเร็จ/ด้านบวกจาก Wikipedia",
    instruction="""
TOPIC: { topic? }

ใช้ tool safe_wiki_search ค้น Wikipedia อย่างน้อย 3 query จากชุดนี้:
- "{topic} achievements"
- "{topic} accomplishments"
- "{topic} legacy"
- "{topic} reforms"

สกัดเป็น bullet ข้อเท็จจริงด้านบวก 6–10 ข้อ (ห้ามใส่ข้อโต้แย้ง)
ตอบเป็น bullet list เท่านั้น
""",
    tools=[safe_wiki_search],
    output_key="pos_data",
)

critic = Agent(
    name="critic",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="ฝ่ายวิจารณ์: รวบรวมเฉพาะด้านลบ/ข้อโต้แย้งจาก Wikipedia",
    instruction="""
TOPIC: { topic? }

ใช้ tool safe_wiki_search ค้น Wikipedia อย่างน้อย 3 query จากชุดนี้:
- "{topic} controversy"
- "{topic} criticism"
- "{topic} failures"
- "{topic} negative impact"

สกัดเป็น bullet ข้อเท็จจริงด้านลบ/ข้อโต้แย้ง 6–10 ข้อ (ห้ามเชียร์ข้อดี)
ตอบเป็น bullet list เท่านั้น
""",
    tools=[safe_wiki_search],
    output_key="neg_data",
)

investigation_team = ParallelAgent(
    name="investigation_team",
    description="สืบสวนแบบขนาน 2 ฝั่ง",
    sub_agents=[admirer, critic],
)

# -----------------------
# Step 3: Trial & Review (Loop)
# -----------------------
def apply_rebalance(tool_context: ToolContext, delta_text: str) -> dict:
    side = tool_context.state.get("rebalance_needed", "none")
    if side not in ("positive", "negative"):
        return {"status": "skip"}

    key = "pos_data" if side == "positive" else "neg_data"
    existing = tool_context.state.get(key, "")
    tool_context.state[key] = (existing + "\n\n" + delta_text).strip() if existing else delta_text.strip()
    return {"status": "ok", "updated": key}

judge = Agent(
    name="judge",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="ผู้พิพากษา: ตรวจความสมดุล ถ้าพอแล้วต้อง exit_loop เท่านั้น",
    instruction="""
TOPIC: { topic? }

POSITIVE (pos_data):
{ pos_data? }

NEGATIVE (neg_data):
{ neg_data? }

งาน:
1) ประเมินความสมดุล/ความพอเพียง (จำนวนประเด็น + ความหลากหลาย)
2) ถ้าฝั่งใดอ่อนกว่า ให้กำหนด:
   - side = "positive" หรือ "negative"
   - keywords = คำค้นเจาะจง 3-5 อัน
   แล้วเรียก tool set_rebalance(side, keywords)

3) ถ้าทั้งสองฝั่งพอและสมดุล:
   ต้องเรียก tool exit_loop เท่านั้น

ตอบอธิบายสั้น ๆ ว่าทำไมสั่งเติมหรือทำไมจบ loop
""",
    tools=[set_rebalance, exit_loop],
)

rebalance_researcher = Agent(
    name="rebalance_researcher",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="ผู้ช่วยสืบเพิ่มตามคำสั่งศาล",
    instruction="""
TOPIC: { topic? }
rebalance_needed: { rebalance_needed? }
rebalance_keywords: { rebalance_keywords? }

วิธีทำ:
- ถ้า rebalance_needed = "positive": ค้นเพิ่มเฉพาะด้านบวก
- ถ้า rebalance_needed = "negative": ค้นเพิ่มเฉพาะด้านลบ/ข้อโต้แย้ง
ใช้ tool safe_wiki_search อย่างน้อย 2 keyword จากรายการ
สกัดเป็น bullet เพิ่มเติม 3–6 ข้อ (อย่าซ้ำเดิมมาก)

ตอบเป็น bullet list เท่านั้น
""",
    tools=[safe_wiki_search],
)

rebalance_applier = Agent(
    name="rebalance_applier",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="นำผลการสืบเพิ่มไป append ลง state",
    instruction="""
ให้เรียก tool apply_rebalance โดยส่ง delta_text = bullet list ที่เพิ่งสืบเพิ่มมา
""",
    tools=[apply_rebalance],
)

trial_loop = LoopAgent(
    name="trial_loop",
    description="วนจนผู้พิพากษา exit_loop",
    sub_agents=[judge, rebalance_researcher, rebalance_applier],
    max_iterations=5,
)

# -----------------------
# Step 4: Verdict
# -----------------------
verdict_writer = Agent(
    name="verdict_writer",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="สรุปคำตัดสินและเขียนไฟล์ .txt",
    instruction="""
คุณคือ “เลขานุการศาลจำลอง” ของคดีประวัติศาสตร์

- ถ้า state ยังไม่มี { topic? } ให้ถามผู้ใช้แบบสั้นและชัด:
  1) ต้องการให้พิจารณา “บุคคล” หรือ “เหตุการณ์”
  2) ระบุชื่อหัวข้อ (เช่น Cold War, Ada Lovelace)
- เมื่อผู้ใช้ตอบ ให้เรียก tool set_topic เพื่อบันทึกหัวข้อ
- จากนั้นแจ้งขั้นตอนศาล: สืบสวน 2 ฝั่ง (คุณูปการ vs ข้อโต้แย้ง) และจะตรวจความสมดุลก่อนตัดสิน
"""
, 
    tools=[write_verdict_file],
)

historical_court = SequentialAgent(
    name="historical_court",
    description="ศาลจำลอง: Inquiry -> Parallel Investigation -> Loop Review -> Verdict File",
    sub_agents=[inquiry_clerk, investigation_team, trial_loop, verdict_writer],
)

root_agent = historical_court
EOF
