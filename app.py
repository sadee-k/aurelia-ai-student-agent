import os
import sqlite3
import time
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import TypedDict, Optional
import json, re, math, textwrap

import streamlit as st
from google import genai
from langgraph.graph import StateGraph, START, END

st.set_page_config(
    page_title="AURELIA | AI Student Survival Agent",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>

<style>
    .stApp {
        background: #F3F7FC;
        color: #183153;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stSidebar"] {
        background: #E8F0FA;
    }

    .block-container {
        padding-top: 2rem;
        max-width: 1250px;
    }

    .hero {
        padding: 2.5rem;
        border-radius: 24px;
        background: linear-gradient(120deg, #123B68, #2479C9);
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 25px rgba(30, 90, 150, 0.13);
    }

    .hero h1 {
        font-size: 3rem;
        font-weight: 800;
        color: white;
        margin: 0;
    }

    .hero p {
        color: #DCEBFA;
        font-size: 1.05rem;
    }

    div[data-testid="stMetric"] {
        background: white;
        padding: 1.2rem;
        border: 1px solid #DCE7F3;
        border-radius: 16px;
        box-shadow: 0 3px 12px rgba(30, 70, 120, 0.05);
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #1769AA, #328DE0);
        color: white;
        border: none;
        border-radius: 12px;
        font-weight: 700;
        min-height: 3rem;
    }

    .stButton > button[kind="primary"]:hover {
        background: #10558F;
        color: white;
    }

    h1, h2, h3 {
        color: #153D66;
    }

    p, label, .stMarkdown {
        color: #294765;
    }

    .small-muted {
        color: #647D98;
    }
</style>

    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>✦ AURELIA</h1>
    <p>YOUR INTELLIGENT STUDY COMPANION</p>
    <p>Study smarter. Achieve more. Your personal AI-powered academic planning assistant.</p>
</div>
""", unsafe_allow_html=True)

""", unsafe_allow_html=True)

# Secure deployment configuration
try:
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
except Exception:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

MODEL = "gemini-3.5-flash-lite"
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

DB_PATH = "aurelia_memory.db"


def init_memory():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS study_plans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                goal TEXT NOT NULL,
                constraints TEXT NOT NULL,
                plan TEXT NOT NULL,
                evaluation TEXT NOT NULL
            )
        """)


init_memory()


def save_memory(goal, constraints, plan, evaluation):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """INSERT INTO study_plans
            (created_at, goal, constraints, plan, evaluation)
            VALUES (?, ?, ?, ?, ?)""",
            (
                datetime.now().isoformat(timespec="seconds"),
                goal,
                constraints,
                plan,
                evaluation
            )
        )

def recall_memory(limit=3):
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT created_at, goal, constraints, plan FROM study_plans ORDER BY id DESC LIMIT ?",
            (limit,)
        ).fetchall()
    return rows

def calculate_study_hours(days, hours_per_day):
    return {
        "total_days": int(days),
        "hours_per_day": float(hours_per_day),
        "total_study_hours": int(days) * float(hours_per_day)
    }

def build_study_calendar(subjects, days, hours_per_day):
    subjects = [str(s).strip() for s in subjects if str(s).strip()] or ["Main subject"]
    days = int(days)
    hours_per_day = float(hours_per_day)
    if days <= 0 or hours_per_day <= 0:
        raise ValueError("Please provide positive days and study hours.")
    per_subject = round(hours_per_day / len(subjects), 2)
    return {
        "days": days,
        "hours_per_day": hours_per_day,
        "subjects": subjects,
        "daily_allocation": {subject: per_subject for subject in subjects},
        "note": "Adjust the allocation based on difficulty, deadlines and progress."
    }

def validate_study_plan(hours_per_day, days):
    issues = []
    hours_per_day = float(hours_per_day)
    days = int(days)
    if days <= 0:
        issues.append("The study duration must be positive.")
    if hours_per_day <= 0 or hours_per_day > 24:
        issues.append("Daily study hours must be greater than 0 and no more than 24.")
    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "available_minutes": int(hours_per_day * 60),
        "total_available_hours": days * hours_per_day
    }

def call_gemini(prompt, temperature=0.35):
    if client is None:
        raise RuntimeError("Gemini API key is missing. Add GEMINI_API_KEY in Streamlit Cloud → App → Settings → Secrets.")
    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config={"temperature": temperature}
            )
            return response.text or "The model returned an empty response."
        except Exception as e:
            error = str(e)
            if any(code in error for code in ["503", "UNAVAILABLE", "429"]):
                if attempt == 3:
                    raise
                time.sleep(5 * (2 ** attempt))
            else:
                raise

def analysis_agent(goal, subjects, exam_date, hours_per_day, challenges, previous_memory):
    prompt = f'''You are AURELIA's Academic Analysis Agent.
Analyse the student's situation. Identify the goal, constraints, priorities, risks,
missing information and a sensible strategy. Do not invent facts.

Student goal: {goal}
Subjects: {subjects}
Target date: {exam_date}
Available study time per day: {hours_per_day}
Challenges: {challenges}
Relevant previous memory: {previous_memory}

Return concise structured sections:
1. Goal
2. Constraints
3. Priority ranking
4. Risks
5. Recommended strategy
6. Assumptions that need user confirmation
'''
    return call_gemini(prompt)


def research_agent(analysis, subjects):
    prompt = f'''You are AURELIA's Learning Resource Agent.
Recommend credible learning resources and learning methods for these subjects: {subjects}.
Use well-known educational platforms and official documentation where appropriate.
Do not claim to have browsed or verified live availability.

Student analysis:
{analysis}

Return:
- Recommended resource/platform
- What to use it for
- How to use it effectively
- Search terms the student can use
Include video, practice and reading resources.
'''
    return call_gemini(prompt)



def planning_agent(goal, analysis, research, days, hours_per_day, subjects,
                   revision_feedback="", previous_plan=""):

    calendar = build_study_calendar(subjects, days, hours_per_day)

    if revision_feedback:
        task_instruction = f"""
Revise the previous plan using the evaluator's feedback.

Previous plan:
{previous_plan}

Evaluator feedback:
{revision_feedback}

Make these improvements:
1. Include catch-up and weak-topic remediation days every 5 to 7 days.
2. Use timed sectional papers that fit the available study time.
3. Never schedule a full 3-hour paper inside a 2-hour block.
4. Prioritise high-yield weak topics.
5. Skip lower-priority topics if the student falls behind.
6. Include regular revision and weekly error-log reviews.
7. Never exceed the available daily study hours.
8. Explain changes under REVISION CHANGES MADE.
9. Include a one-hour diagnostic test at the beginning
   covering Mathematics, Physics and ICT.
10. Use Day 6 only for catch-up and remediation.
    Move the formal topic-pruning audit to Day 13,
    after diagnostic and sectional-test results.
11. Ensure every subject is practised at least once
    every 48 hours, using short revision sessions if needed.
12. Make Day 1 entirely a diagnostic and preparation day:
    allocate the four available hours to testing Mathematics,
    Physics and ICT, marking the answers, and creating an
    error log. Start normal topic lessons on Day 2.

13. Every ICT study block must include at least 30 minutes
    of active practice: pseudocode tracing, SQL query writing,
    programming exercises, or past-paper scenarios.
    Do not use passive reading as the main activity.

14. Add a mandatory 2-minute eyes-away and stretching break
    at the 50-minute mark inside every 105-minute study block.
    This micro-break must be included within the 105 minutes,
    not added as extra study time.

15. Correct the daily time allocation to exactly 240 minutes:
    15 minutes error-log review, 100 minutes Subject Block 1,
    15 minutes rest, 100 minutes Subject Block 2, and
    10 minutes daily wrap-up. Do not add extra time.

16. Use 100-minute subject blocks throughout the plan.
    Include the mandatory 2-minute micro-break within each block.

17. Remove the double sectional-test workload on Day 28.
    Keep the Mathematics sectional test on Day 28.
    Move the Physics sectional test to Day 26, replacing
    the Physics final-review block. Keep Day 27 for catch-up.

18. Reduce topic overload. Give each difficult topic a realistic
    learning objective and a manageable set of problems.
    Prioritise understanding over completing a long topic list.

19. Align Mathematics, Physics and ICT topics with the
    Sri Lankan GCE A/L syllabus. Do not invent or assume
    syllabus coverage. If the exact topic alignment is uncertain,
    clearly mark it for verification against the official syllabus
    and prioritise topics supported by diagnostic results.

"""
    else:
        task_instruction = """
Create a realistic, achievable study plan.

IMPORTANT RULES:
1. Prioritise the student's weakest and highest-yield topics.
2. Do not attempt to cover the entire syllabus in 30 days.
3. Break difficult topics into smaller learning objectives.
4. Include catch-up and remediation days every 5 to 7 days.
5. Use timed sectional past papers.
6. Never schedule a full 3-hour paper inside a 2-hour block.
7. Include regular revision of previously studied topics.
8. Skip lower-priority marginal topics if the student falls behind.
9. Include measurable weekly progress targets.
10. Never exceed the available daily study hours.
"""

    prompt = f'''
You are AURELIA's Study Planning Agent.

{task_instruction}

Goal: {goal}
Analysis: {analysis}
Resources: {research}
Subjects: {subjects}
Available time: {days} days, {hours_per_day} hours/day.

Tool-generated allocation:
{calendar}

Include:
1. Overall strategy
2. Day-by-day or weekly schedule
3. Daily routine with breaks
4. Buffer and remediation days
5. Timed sectional examination schedule
6. Measurable milestones
7. Recovery strategy
8. Progress metrics

MANDATORY FINAL SCHEDULE CHECKS:

1. On Day 1, use the first 60 minutes for a diagnostic
   covering Mathematics, Physics and ICT. This hour
   must be included within the 4-hour daily limit.

2. Day 6 is ONLY for catch-up, remediation and reviewing
   mistakes. Do not conduct the formal topic-pruning audit.

3. Conduct the formal weak-topic and topic-pruning audit
   on Day 13, using diagnostic and sectional-test evidence.

4. Every subject must appear at least once in every
   consecutive 48-hour period.

5. Check that all day headings and activities match.

6. Ensure the daily schedule never exceeds 4 hours.
   Breaks must be clearly distinguished from study time.

7. Make the overall strategy, daily schedule and
   remediation schedule agree with each other.

Never exceed the available daily study hours.
'''

    return call_gemini(prompt)


def evaluation_agent(goal, plan, hours_per_day, days):
    prompt = f'''
You are AURELIA's independent and critical Plan Evaluation Agent.

Evaluate the study plan carefully against the student's goals,
available time, workload, learning needs and examination preparation.

Available time: {days} days
Daily study limit: {hours_per_day} hours
Goal: {goal}

STUDY PLAN:
{plan}

MANDATORY EVALUATION RULES:

1. DAY 1 DIAGNOSTICS
- Day 1 must use three targeted diagnostic questions
  per subject.
- Include marking, identifying weaknesses and creating
  an initial error log.
- Do not require full past papers on Day 1.

2. DAY 13 TOPIC-PRUNING AUDIT
- Include a formal topic-pruning audit on Day 13.
- Topics scoring below 50% in diagnostic or sectional
  assessments by Day 13 must be flagged as candidates
  for dropping or deprioritising.
- Do not assume actual scores that are not provided.
- Protect essential syllabus coverage where necessary.

3. RECURRING ERROR MANAGEMENT
- Buffer days must begin by filtering the error log.
- Prioritise mistakes that have appeared at least twice.
- Include a clear process for reattempting and resolving
  recurring errors.

4. TIME MANAGEMENT
- Never exceed the daily study-hour limit.
- Account for breaks, reviews and daily wrap-up time.
- Check that every daily schedule adds up correctly.

5. GENERAL QUALITY
- Evaluate subject balance and prioritisation.
- Check measurable weekly progress targets.
- Check workload, burnout risks and recovery days.
- Ensure activities are specific and achievable.

OUTPUT FORMAT:

Start with exactly one label:
APPROVED — if all critical requirements are satisfied.
REVISE — if important requirements are missing.

Then provide:
1. Overall feasibility
2. Strengths
3. Weaknesses
4. Risks
5. Mandatory corrections
6. Final recommendation

Be independent, honest and critical.
Never approve a plan simply to encourage the student.
Do not invent diagnostic scores or claim that unverified
actions have been completed.
'''

    return call_gemini(prompt)

print("AURELIA Evaluation Agent upgraded successfully!")

from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class AureliaState(TypedDict, total=False):
    goal: str
    subjects: list
    exam_date: str
    days: int
    hours_per_day: float
    challenges: str
    memory: str
    analysis: str
    research: str
    plan: str
    evaluation: str
    revision_feedback: str
    revision_count: int
    final_status: str


def node_analysis(state: AureliaState):
    result = analysis_agent(
        state["goal"],
        state["subjects"],
        state["exam_date"],
        state["hours_per_day"],
        state["challenges"],
        state.get("memory", "No previous plans.")
    )
    return {"analysis": result}


def node_research(state: AureliaState):
    return {
        "research": research_agent(
            state["analysis"],
            state["subjects"]
        )
    }


def node_planning(state: AureliaState):
    result = planning_agent(
        state["goal"],
        state["analysis"],
        state["research"],
        state["days"],
        state["hours_per_day"],
        state["subjects"],
        state.get("revision_feedback", ""),
        state.get("plan", "")
    )
    return {"plan": result}


def node_evaluation(state: AureliaState):
    result = evaluation_agent(
        state["goal"],
        state["plan"],
        state["hours_per_day"],
        state["days"]
    )

    count = state.get("revision_count", 0)
    needs_revision = result.strip().upper().startswith("REVISE")

    if needs_revision and count < 1:
        return {
            "evaluation": result,
            "revision_feedback": result,
            "revision_count": count + 1,
            "final_status": "Revision requested"
        }

    if result.strip().upper().startswith("APPROVED"):
        status = "Approved"
    elif count >= 1:
        status = "Revised and evaluated — further improvements recommended"
    else:
        status = "Returned with evaluation notes"

    return {
        "evaluation": result,
        "final_status": status
    }


def route_after_evaluation(state: AureliaState):
    if state.get("final_status") == "Revision requested":
        return "revise"
    return "finish"


builder = StateGraph(AureliaState)

builder.add_node("analysis", node_analysis)
builder.add_node("research", node_research)
builder.add_node("planning", node_planning)
builder.add_node("evaluation", node_evaluation)

builder.add_edge(START, "analysis")
builder.add_edge("analysis", "research")
builder.add_edge("research", "planning")
builder.add_edge("planning", "evaluation")

builder.add_conditional_edges(
    "evaluation",
    route_after_evaluation,
    {
        "revise": "planning",
        "finish": END
    }
)

aurelia_graph = builder.compile()

print("AURELIA hybrid agent workflow compiled successfully!")

def run_aurelia(goal, subjects, exam_date, days, hours_per_day, challenges):
    """Run the AURELIA agent workflow and save the result to SQLite memory."""
    history = recall_memory(limit=3)

    memory_text = "\\n".join(
        [
            f"Date: {row[0]} | Goal: {row[1]} | Constraints: {row[2]} | "
            f"Previous plan: {row[3][:700]}"
            for row in history
        ]
    ) or "No previous plans stored."

    constraints = (
        f"Target: {exam_date}; Days: {int(days)}; "
        f"Hours/day: {float(hours_per_day)}; "
        f"Subjects: {', '.join(subjects)}; Challenges: {challenges}"
    )

    state = {
        "goal": goal,
        "subjects": subjects,
        "exam_date": exam_date,
        "days": int(days),
        "hours_per_day": float(hours_per_day),
        "challenges": challenges,
        "memory": memory_text,
        "revision_count": 0
    }

    result = aurelia_graph.invoke(state)

    save_memory(
        goal,
        constraints,
        result.get("plan", ""),
        result.get("evaluation", "")
    )

    return result


print("AURELIA runner function is ready!")

st.sidebar.title("AURELIA")
st.sidebar.caption("Your AI-powered academic companion")
page = st.sidebar.radio("Navigate", ["✨ Create a study plan", "🧠 Previous plans", "ℹ️ About AURELIA"])

if page == "✨ Create a study plan":
    st.subheader("Build your personalised study plan")
    st.write("Tell AURELIA about your academic goal. Its specialist agents will analyse, research, plan and independently evaluate your schedule.")

    with st.form("student_goal_form"):
        goal = st.text_area(
            "Academic goal",
            value="Prepare effectively for my examinations and improve my weakest topics.",
            height=90
        )
        subject_text = st.text_input(
            "Subjects (separate with commas)",
            value="Combined Mathematics, Physics, ICT"
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            exam_date = st.text_input("Target / exam date", value="In 30 days")
        with c2:
            days = st.number_input("Days available", min_value=1, max_value=365, value=30)
        with c3:
            hours_per_day = st.number_input("Study hours per day", min_value=0.5, max_value=16.0, value=4.0, step=0.5)
        challenges = st.text_area(
            "Challenges and weak areas",
            value="Difficulty with complex problem-solving and maintaining a consistent study routine.",
            height=90
        )
        submitted = st.form_submit_button("🚀 Run AURELIA", type="primary", use_container_width=True)

    if submitted:
        subjects = [s.strip() for s in subject_text.split(",") if s.strip()]
        check = validate_study_plan(hours_per_day, days)
        if not goal.strip() or not subjects:
            st.error("Please enter an academic goal and at least one subject.")
        elif not check["valid"]:
            st.error(" ".join(check["issues"]))
        elif not GEMINI_API_KEY:
            st.error("Gemini API key is not configured yet. Add GEMINI_API_KEY in Streamlit Cloud → App → Settings → Secrets.")
        else:
            try:
                with st.status("AURELIA's agent team is working...", expanded=True) as status:
                    st.write("🔎 Academic Analysis Agent")
                    st.write("📚 Learning Resource Agent")
                    st.write("🗓️ Study Planning Agent")
                    st.write("🧪 Independent Evaluation Agent")
                    result = run_aurelia(goal, subjects, exam_date, int(days), float(hours_per_day), challenges)
                    status.update(label="AURELIA workflow completed", state="complete", expanded=False)
                st.session_state["aurelia_result"] = result
                st.session_state["aurelia_inputs"] = {
                    "goal": goal, "subjects": subjects, "exam_date": exam_date,
                    "days": int(days), "hours_per_day": float(hours_per_day),
                    "challenges": challenges
                }
            except Exception as e:
                st.error(f"AURELIA could not complete the workflow: {e}")
                st.info("Check that the Gemini API key is valid and the configured model is available.")

    result = st.session_state.get("aurelia_result")
    if result:
        st.divider()
        st.subheader("AURELIA Results")
        status_value = result.get("final_status", "Completed")
        if "Approved" in status_value:
            st.success(f"Workflow status: {status_value}")
        else:
            st.warning(f"Workflow status: {status_value}")
        inputs = st.session_state.get("aurelia_inputs", {})
        total_hours = inputs.get("days", 0) * inputs.get("hours_per_day", 0)
        m1, m2, m3 = st.columns(3)
        m1.metric("Days available", inputs.get("days", "—"))
        m2.metric("Hours per day", inputs.get("hours_per_day", "—"))
        m3.metric("Total study hours", f"{total_hours:g} h")
        tabs = st.tabs(["Situation Analysis", "Learning Resources", "Study Plan", "Independent Evaluation"])
        with tabs[0]:
            st.markdown(result.get("analysis", "No analysis returned."))
        with tabs[1]:
            st.markdown(result.get("research", "No learning resources returned."))
        with tabs[2]:
            st.markdown(result.get("plan", "No study plan returned."))
        with tabs[3]:
            st.markdown(result.get("evaluation", "No evaluation returned."))

elif page == "🧠 Previous plans":
    st.subheader("Previous study plans")
    history = recall_memory(limit=20)
    if not history:
        st.info("No saved plans yet. Generate your first plan from the dashboard.")
    else:
        for i, row in enumerate(history, 1):
            created, goal_text, constraints, plan_text = row
            with st.expander(f"{i}. {created} — {goal_text[:90]}"):
                st.caption(constraints)
                st.markdown(plan_text)

else:
    st.subheader("About AURELIA")
    st.markdown("""
    **AURELIA — AI Student Survival Agent** is a hybrid AI student-support system.

    - **LangGraph** orchestrates the specialist-agent workflow.
    - **Gemini** powers academic analysis, learning-resource recommendations, study planning and independent evaluation.
    - **Python tools** validate study constraints and calculate available study time.
    - **SQLite** stores previous plans so future runs can use relevant history.

    AURELIA is a planning assistant. Students should verify recommended resources and syllabus coverage, and review generated schedules before relying on them.
    """)
    st.info("For this first deployment, SQLite memory is stored in the app's local environment. Hosted-app restarts may reset that local database; persistent cloud storage can be added as a later enhancement.")

st.sidebar.divider()
st.sidebar.caption("AURELIA · AI Student Survival Agent")
