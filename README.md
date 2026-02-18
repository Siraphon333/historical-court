cat << 'EOF' > README.md
# The Historical Court – Multi-Agent System (Google ADK)

## Overview
ระบบ Multi-Agent วิเคราะห์บุคคล/เหตุการณ์ประวัติศาสตร์แบบ “ศาลจำลอง” โดยสืบค้น Wikipedia ทั้งด้านบวกและด้านลบ แล้วสรุปคำตัดสินแบบเป็นกลาง พร้อมบันทึกผลเป็นไฟล์ .txt

## Architecture
1) Inquiry (Sequential): inquiry_clerk รับ topic → state["topic"]  
2) Investigation (Parallel): admirer → state["pos_data"], critic → state["neg_data"]  
3) Trial & Review (Loop): judge ตรวจความสมดุล หากพอแล้วจบด้วย exit_loop เท่านั้น  
4) Verdict: verdict_writer สรุปและเขียนไฟล์ลง final_verdicts_output/

## How to Run
- ตั้งค่า .env ที่ agents/historical_court/.env
- รัน: adk web agents

## Output
ผลลัพธ์อยู่ใน final_verdicts_output/<topic>_YYYYMMDD_HHMMSS.txt
EOF
