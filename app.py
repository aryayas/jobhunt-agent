# app.py: web UI for JobHunt Agent. Run with:  streamlit run app.py
from datetime import datetime

import streamlit as st
from langgraph.types import Command

import tracker
from a5_memory import graph, GOAL      # reuse the full A5 system (agents + memory + review)

st.set_page_config(page_title="JobHunt Agent", page_icon="🤖", layout="wide")


def run_config() -> dict:
    """Which saved run we're working on. Kept in session_state so it survives clicks."""
    return {"configurable": {"thread_id": st.session_state.thread_id}, "recursion_limit": 25}


# ---------------- SIDEBAR: the application tracker ----------------
with st.sidebar:
    st.header("📋 Application tracker")
    counts = tracker.stats()
    c1, c2, c3 = st.columns(3)
    c1.metric("Applied", counts.get("applied", 0))
    c2.metric("Approved", counts.get("approved", 0))
    c3.metric("Rejected", counts.get("rejected", 0))

    rows = tracker.list_applications()
    if rows:
        st.dataframe(
            [{k: r[k] for k in ("id", "status", "role", "company", "location", "url")}
             for r in rows],
            hide_index=True,
            column_config={"url": st.column_config.LinkColumn("link", display_text="open")},
        )
    else:
        st.caption("No jobs tracked yet.")


# ---------------- MAIN: run the agents ----------------
st.title("🤖 JobHunt Agent")
st.caption("Multi-agent job search with human approval · LangGraph · Gemini · Tavily")

goal = st.text_area("What kind of job are you looking for?", GOAL, height=80)

if st.button("🔍 Find a job & draft an email", type="primary"):
    st.session_state.thread_id = f"web-{datetime.now():%Y%m%d_%H%M%S}"   # a new run
    with st.status("Agents at work... this takes about a minute", expanded=True) as status:
        st.write("🧭 Supervisor → 🔍 Job Finder → 📝 Resume Tailor → ✉️ Email Drafter")
        try:
            graph.invoke({"goal": goal}, run_config())        # stops at the human-review pause
            status.update(label="Draft ready for your review ✋", state="complete")
        except RuntimeError as e:
            status.update(label=f"⚠️ {e}", state="error")


# ---------------- REVIEW: human-in-the-loop as buttons ----------------
if "thread_id" in st.session_state:
    snapshot = graph.get_state(run_config())
    values = snapshot.values

    if "human_review" in snapshot.next:                       # the graph is paused, waiting for you
        st.divider()
        st.subheader("✋ Your review")
        left, right = st.columns(2)

        with left:
            st.markdown("#### 🔍 Job")
            st.markdown(values.get("job", ""))
            with st.expander("📝 Why you fit (resume tips)"):
                st.markdown(values.get("resume_tips", ""))

        with right:
            original = values.get("email", "")
            edited = st.text_area("✉️ Draft email (edit freely)", original, height=380,
                                  key=f"email_{st.session_state.thread_id}")
            approve_col, reject_col = st.columns(2)

            if approve_col.button("✅ Approve"):
                if not edited.strip():
                    st.error("The email is empty. Write something or reject it.")
                else:
                    changed = edited.strip() != original.strip()
                    decision = ({"action": "edit", "text": edited} if changed
                                else {"action": "approve"})
                    graph.invoke(Command(resume=decision), run_config())   # RESUME the graph
                    st.rerun()

            if reject_col.button("❌ Reject"):
                graph.invoke(Command(resume={"action": "reject"}), run_config())
                st.rerun()

    elif values.get("approval") == "approved":
        st.success("✅ Approved and saved to the outbox folder. The tracker is updated.")
        st.code(values.get("email", ""), language=None)

    elif values.get("approval") == "rejected":
        st.info("❌ Rejected. Nothing was saved. Click the button above to try another job.")