# evals.py: automated quality checks for the emails in outbox/.  Run:  python evals.py
import glob
import os
import re
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
# temperature=0: the judge must give the SAME verdict for the same email (no flaky tests)
judge_llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0,
)
with open("my_profile.txt", encoding="utf-8") as f:
    PROFILE = f.read()

BANNED_PHRASES = ["recent graduate", "fresher", "fresh graduate"]

SKILL_TERMS = ["python", "sql", "selenium", "pytest", "postman", "langgraph", "langchain",
               "gemini", "prompt engineering", "tableau", "jira", "agile", "pandas",
               "numpy", "fitnesse", "tavily", "github actions", "excel"]


# ---------- LLM-as-judge: ONLY for factual support (code can't check this) ----------
class Judgement(BaseModel):
    unsupported_claims: list[str] = Field(
        description="Each claim about the candidate in the email that the profile does NOT "
                    "support, including exaggerations or claims of meeting requirements the "
                    "profile doesn't prove. Empty list if every claim is supported.")


judge = judge_llm.with_structured_output(Judgement)


def judge_check(email: str) -> tuple[bool, list]:
    verdict = judge.invoke(f"""You are a strict fact-checker for job application emails.

CANDIDATE PROFILE (the ONLY true facts about the candidate):
{PROFILE}

EMAIL TO CHECK:
{email}

List every claim the email makes about the candidate that the profile does not support.
Ignore polite phrases and opinions (e.g. "I am excited"). Only list factual claims.""")
    return not verdict.unsupported_claims, verdict.unsupported_claims


# ---------- Code checks: fast, free, reliable ----------
def find_skill_dump(email: str) -> str:
    """Returns the offending sentence if it's a skill dump, else "".
    Dump = 4+ known skills AND skills make up 30%+ of the sentence's words (low context)."""
    for sentence in re.split(r"[.!?\n]", email):
        low = sentence.lower()
        skills = sum(term in low for term in SKILL_TERMS)
        words = max(len(sentence.split()), 1)
        if skills >= 4 and skills / words >= 0.30:
            return sentence.strip()
    return ""


def code_checks(job: str, email: str) -> tuple[dict, str]:
    low = email.lower()
    words = len(email.split())
    dump_sentence = find_skill_dump(email)
    checks = {
        "length >= 60 words": words >= 60,
        "length <= 180 words": words <= 180,
        "names Bank of America": "bank of america" in low,
        "no 'recent graduate/fresher'": not any(p in low for p in BANNED_PHRASES),
        "has a subject line": low.startswith("subject:"),
        "signed 'Yash Arya'": "yash arya" in low[-200:],
        "job has a source URL": bool(re.search(r"https?://", job)),
        "no skill dump (code)": not dump_sentence,
    }
    return checks, dump_sentence


def load_outbox():
    """Each outbox file looks like:  JOB: ... ==== EMAIL: ..."""
    for path in sorted(glob.glob("outbox/*.txt")):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        job, _, email = text.partition("EMAIL:")
        yield os.path.basename(path), job.replace("JOB:", "").strip(), email.strip()


if __name__ == "__main__":
    totals: dict[str, list[bool]] = {}
    files = list(load_outbox())
    if not files:
        print("No emails in outbox/ yet. Approve some drafts first.")
        raise SystemExit

    emails_passed = 0
    for name, job, email in files:
        results, dump_sentence = code_checks(job, email)
        supported, claims = judge_check(email)
        results["no unsupported claims (judge)"] = supported

        email_ok = all(results.values())
        emails_passed += email_ok
        print(f"\n{'🟢' if email_ok else '🔴'} {name}  ({len(email.split())} words)")
        for check, passed in results.items():
            if not passed:
                print(f"   ❌ {check}")
            totals.setdefault(check, []).append(passed)
        if dump_sentence:
            print(f"      🔎 evidence: \"{dump_sentence}\"")       # show WHY it failed
        for c in claims:
            print(f"      ⚠️ unsupported: {c}")

    print("\n================ 📊 EVAL SUMMARY ================")
    print("Per check:")
    for check, passes in totals.items():
        rate = sum(passes) / len(passes)
        print(f"  {'✅' if rate == 1 else '⚠️'} {check:<32} {sum(passes)}/{len(passes)}  ({rate:.0%})")

    print(f"\n🎯 EMAILS READY TO SEND: {emails_passed}/{len(files)} "
          f"({emails_passed / len(files):.0%})   ← the number that matters")