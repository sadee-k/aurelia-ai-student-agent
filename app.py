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
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>✦ AURELIA</h1>
    <p>YOUR INTELLIGENT STUDY COMPANION</p>
    <p>Study smarter. Achieve more. Your personal AI-powered academic planning assistant.</p>
</div>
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
        conn.execute(
            "CREATE TABLE IF NOT EXISTS study_plans ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "created_at TEXT NOT NULL, "
            "goal TEXT NOT NULL, "
            "constraints TEXT NOT NULL, "
            "plan TEXT NOT NULL, "
            "evaluation TEXT NOT NULL)"
        )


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
    if hours_per_day <= 0 or hours_per_day > 10:
        issues.append("Daily study hours must be greater than 0 and no more than 10.")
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
        task_instruction = f'''
Revise the previous plan using the evaluator's feedback.

Previous plan:
{previous_plan}

Evaluator feedback:
{revision_feedback}

Make these improvements:
1. Prioritise weak and high-yield topics.
2. Include catch-up and remediation every 5 to 7 days.
3. Use realistic timed sectional papers.
4. Never schedule a full 3-hour paper inside a 2-hour block.
5. Include regular revision and weekly error-log reviews.
6. Never exceed the available daily study hours.
7. Explain all changes under REVISION CHANGES MADE.
8. Keep Day 1 entirely for diagnostic testing and preparation.
9. Use Day 6 only for catch-up and remediation.
10. Conduct the formal topic-pruning audit on Day 13.
11. Practise every subject at least once in every 48-hour period.
12. Include at least 30 minutes of active ICT practice in every ICT block.
13. Include a 2-minute eyes-away and stretching break
    at the 50-minute mark inside every 100-minute block.
14. Use flexible subject blocks suited to the available hours.
15. Keep every day's study time within the student's
    available daily study hours.
16. Move the Physics sectional test to Day 26.
17. Keep Day 27 for catch-up.
18. Keep the Mathematics sectional test on Day 28.
19. Align topics with the Sri Lankan GCE A/L syllabus.
    Mark uncertain topic alignment for official verification.
20. Reduce topic overload and use manageable problem sets.
'''
    else:
        task_instruction = """
Create a realistic, achievable and evidence-based study plan.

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
11. Explain changes under REVISION CHANGES MADE if revising.
12. Prioritise diagnostic evidence over assumed weaknesses.
13. Use manageable problem sets instead of excessive topic lists.
"""

    prompt = f"""
You are AURELIA's Study Planning Agent.

{task_instruction}

STUDENT INFORMATION:

Goal: {goal}
Analysis: {analysis}
Research resources: {research}
Subjects: {subjects}
Available days: {days}
Available hours per day: {hours_per_day}

Tool-generated allocation:
{calendar}

CREATE THE STUDY PLAN WITH THESE SECTIONS:

1. Overall Strategy
2. Initial Diagnostic Assessment
3. Day-by-Day Study Schedule
4. Daily Routine and Breaks
5. Weak-Topic Prioritisation
6. Catch-up and Remediation Schedule
7. Timed Sectional Examination Schedule
8. Weekly Progress Milestones
9. Recovery Strategy
10. Progress Metrics
11. REVISION CHANGES MADE (when applicable)


FLEXIBLE DAILY TIME ALLOCATION:

The student's available study time is:
{hours_per_day} hours per day.

Total available study minutes:
{int(hours_per_day * 60)} minutes per day.

MANDATORY RULES:

1. Adapt the daily schedule to the student's actual
   available study hours.
2. Never exceed {int(hours_per_day * 60)} study minutes
   on any day.
3. Distribute time between subjects according to
   weakness, priority and syllabus importance.
4. Include regular error-log reviews.
5. Include appropriate rest and refreshment breaks.
6. Use focused study blocks with short breaks between them.
7. Include active problem-solving and practice.
8. Give ICT practical activities sufficient hands-on time.
9. Do not force a four-hour schedule on students who
   have more or less available time.
10. Do not compensate for missed study time by
    overloading another day.
11. Keep diagnostic, catch-up and examination days
    within the same daily time limit.
12. Clearly show the total study time for each day.

SUBJECT BLOCK RULES:

- Use flexible study blocks based on the student's
  available daily study hours.
- Break longer sessions into manageable focused blocks.
- Include short eyes-away and stretching breaks.
- Include active learning, problem-solving and practice.
- Every ICT block must include at least 30 minutes
  of active practical work where appropriate.
- Avoid excessive passive reading.
- Include measurable learning objectives.
- Never exceed the student's available study time.

DAY-SPECIFIC REQUIREMENTS:

DAY 1 — DIAGNOSTIC AND PREPARATION ONLY

Use the student's available daily study time for:
- Mathematics diagnostic testing.
- Physics diagnostic testing.
- ICT diagnostic testing.
- Marking and analysing answers.
- Creating a subject-wise error log.
- Identifying initial weaknesses.

The first 60 minutes must contain diagnostic testing
covering all three subjects.

Do not begin normal topic lessons on Day 1.

DAY 6 — CATCH-UP ONLY

Use Day 6 exclusively for:
- Catch-up.
- Weak-topic remediation.
- Reviewing previous mistakes.
- Consolidating previously studied material.

Do not conduct the formal topic-pruning audit.

DAY 13 — FORMAL TOPIC-PRUNING AUDIT

Use diagnostic and sectional-test evidence to:
- Identify persistent weaknesses.
- Review topic performance.
- Prioritise high-yield topics.
- Remove or defer lower-priority topics.
- Update the remaining study strategy.

DAY 26 — PHYSICS SECTIONAL TEST

Schedule the Physics sectional test on Day 26.
It must replace the Physics final-review block,
not be added as an additional workload.

DAY 27 — CATCH-UP

Keep Day 27 for catch-up and remediation.

DAY 28 — MATHEMATICS SECTIONAL TEST

Keep the Mathematics sectional test on Day 28.
Do not add a second sectional examination that day.

SUBJECT COVERAGE:

1. Mathematics, Physics and ICT must each appear at least
   once in every consecutive 48-hour period.
2. Use short revision sessions when necessary.
3. Maintain subject coverage without exceeding daily limits.
4. Align topics with the Sri Lankan GCE A/L syllabus.
5. Do not invent syllabus topics or claim unverified alignment.
6. Mark uncertain topic alignment for official verification.

FINAL VALIDATION:

Before presenting the plan, verify:

1. Day 1 is entirely diagnostic and preparation.
2. Day 6 is exclusively catch-up and remediation.
3. Day 13 contains the formal topic-pruning audit.
4. Day 26 contains the Physics sectional test.
5. Day 27 is reserved for catch-up.
6. Day 28 contains only the Mathematics sectional test.
7. Every subject receives practice within each 48-hour period.
8. Every normal day stays within the student's available
   daily study minutes.
9. Each day follows the flexible daily time allocation.
10. Study blocks are realistic and include appropriate breaks.
11. Every subject block includes its 2-minute micro-break.
12. Every ICT block contains at least 30 minutes of active practice.
13. No full 3-hour paper is placed inside a 2-hour block.
14. No activity exceeds the available study time.
15. All day headings match their actual activities.
16. The overall strategy, daily schedule and remediation
    schedule agree with each other.
17. Topic coverage is realistic and evidence-based.

IMPORTANT:
Day 1 is a special diagnostic day and is exempt from
the normal daily routine allocation. It must still remain
within the student's available daily study time.

If any validation check fails, correct the schedule before
presenting the final answer.

Return the complete study plan in clear Markdown.

"""

    return call_gemini(prompt)
                       
def evaluation_agent(goal, plan, timetable, hours_per_day, days):
    prompt = f'''
You are AURELIA's independent and critical Plan Evaluation Agent.

Evaluate the study plan carefully against the student's goals,
available time, workload, learning needs and examination preparation.

Available time: {days} days
Daily study limit: {hours_per_day} hours
Goal: {goal}

STUDY PLAN:
{plan}

DAILY TIMETABLE:
{timetable}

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
    timetable: str
    calendar: str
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


def node_timetable(state: AureliaState):
    prompt = f"""
You are AURELIA's Daily Timetable Generator.

Create a detailed, realistic daily timetable based on
the student's approved study plan.

STUDENT INFORMATION:
Goal: {state["goal"]}
Subjects: {state["subjects"]}
Available days: {state["days"]}
Available study hours per day: {state["hours_per_day"]}

APPROVED STUDY PLAN:
{state["plan"]}

REQUIREMENTS:

1. Create a separate timetable for every study day.
2. Include exact starting and ending times for each activity.
3. Adapt the timetable to the available daily study hours.
4. Never exceed the student's available study hours.
5. Include realistic rest, meal and refreshment breaks.
6. Include active problem-solving and practice.
7. Include ICT practical activities where appropriate.
8. Follow the subject priorities in the study plan.
9. Preserve all diagnostic, catch-up and examination days.
10. Do not add activities that contradict the study plan.
11. Ensure the daily timetable is realistic and achievable.
12. Clearly show the total study time for each day.

Use a sensible daytime schedule and clearly state
the assumed starting time.

Return the timetable in clear Markdown with time slots,
activities, subjects and breaks.
"""

    result = call_gemini(prompt)

    return {"timetable": result}

def node_evaluation(state: AureliaState):
    result = evaluation_agent(
        state["goal"],
        state["plan"],
        state.get("timetable", ""),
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
builder.add_node("timetable", node_timetable)
builder.add_node("evaluation", node_evaluation)

builder.add_edge(START, "analysis")
builder.add_edge("analysis", "research")
builder.add_edge("research", "planning")
builder.add_edge("planning", "timetable")
builder.add_edge("timetable", "evaluation")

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
            exam_date = st.text_input(
                "Target / exam date",
                value="In 30 days"
            )

        with c2:
            days = st.number_input(
                "Days available",
                min_value=1,
                max_value=365,
                value=30
            )

        with c3:
            hours_per_day = st.number_input(
                "Study hours per day",
                min_value=0.5,
                max_value=10.0,
                value=4.0,
                step=0.5
            )

        challenges = st.text_area(
            "Challenges and weak areas",
            value="Difficulty with complex problem-solving and maintaining a consistent study routine.",
            height=90
        )

        submitted = st.form_submit_button(
            "🚀 Run AURELIA",
            type="primary",
            use_container_width=True
        )

    if submitted:
        subjects = [
            s.strip()
            for s in subject_text.split(",")
            if s.strip()
        ]

        check = validate_study_plan(hours_per_day, days)

        if not goal.strip() or not subjects:
            st.error("Please enter an academic goal and at least one subject.")

        elif not check["valid"]:
            st.error(" ".join(check["issues"]))

        elif not GEMINI_API_KEY:
            st.error("Gemini API key is not configured yet. Add GEMINI_API_KEY in Streamlit Cloud → App → Settings → Secrets.")

        else:
            try:
                with st.status(
                    "AURELIA's agent team is working...",
                    expanded=True
                ) as status:

                    st.write("🔎 Academic Analysis Agent")
                    st.write("📚 Learning Resource Agent")
                    st.write("🗓️ Study Planning Agent")
                    st.write("⏰ Daily Timetable Generator")
                    st.write("🧪 Independent Evaluation Agent")

                    result = run_aurelia(
                        goal,
                        subjects,
                        exam_date,
                        int(days),
                        float(hours_per_day),
                        challenges
                    )

                    status.update(
                        label="AURELIA workflow completed",
                        state="complete",
                        expanded=False
                    )

                st.session_state["aurelia_result"] = result

                st.session_state["aurelia_inputs"] = {
                    "goal": goal,
                    "subjects": subjects,
                    "exam_date": exam_date,
                    "days": int(days),
                    "hours_per_day": float(hours_per_day),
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

        total_hours = (
            inputs.get("days", 0)
            * inputs.get("hours_per_day", 0)
        )

        m1, m2, m3 = st.columns(3)

        m1.metric("Days available", inputs.get("days", "—"))
        m2.metric("Hours per day", inputs.get("hours_per_day", "—"))
        m3.metric("Total study hours", f"{total_hours:g} h")

        tabs = st.tabs([
            "Situation Analysis",
            "Learning Resources",
            "Study Plan",
            "Daily Timetable",
            "Independent Evaluation"
        ])

        with tabs[0]:
            st.markdown(result.get("analysis", "No analysis returned."))

        with tabs[1]:
            st.markdown(result.get("research", "No learning resources returned."))

        with tabs[2]:
            st.markdown(result.get("plan", "No study plan returned."))

        with tabs[3]:
            st.markdown(result.get("timetable", "No timetable returned."))

        with tabs[4]:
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
elif page == "ℹ️ About AURELIA":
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
