"""Offline tests for resume scoring and matching (no API key needed)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from extractor import JobPost  # noqa: E402
from resume import Experience, Resume, extract_resume, match_resume_to_job, score_resume  # noqa: E402

SAMPLES = Path(__file__).resolve().parent.parent / "samples"

STRONG = Resume(
    name="Priya", email="p@x.com", phone="123", linkedin="linkedin.com/in/p",
    summary="Machine learning engineer with 4 years of experience building production models",
    skills=["Python", "PyTorch", "SQL", "Docker", "AWS", "Spark", "Airflow", "FastAPI", "Kubernetes", "Kafka"],
    experience=[
        Experience(company="A", role="MLE", highlights=["Raised CTR by 18%", "Cut latency to 45ms", "Led 12 pipelines"]),
        Experience(company="B", role="DS", highlights=["Saved $2M per year", "Saved 10 hours a week"]),
    ],
    projects=["Resume-GPT", "Hindi sentiment 91%", "Fraud detection"],
    education=["B.Tech CSE"],
)
WEAK = Resume(name="Amit", email="a@x.com", skills=["Python", "HTML"], education=["BCA 2024"])


def fake_client(reply: dict):
    create = lambda **kw: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(reply)))]
    )
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_strong_beats_weak():
    strong, weak = score_resume(STRONG), score_resume(WEAK)
    assert strong.score > weak.score
    assert strong.verdict == "Strong" and weak.verdict == "Needs work"


def test_score_stays_in_range():
    assert 0 <= score_resume(Resume()).score <= score_resume(STRONG).score <= 100


def test_weak_resume_gets_tips():
    tips = score_resume(WEAK).tips
    assert any("phone" in t for t in tips) and any("projects" in t for t in tips)


def test_injection_flagged_and_cannot_set_score():
    text = (SAMPLES / "resume3_injection.txt").read_text(encoding="utf-8")
    resume, warnings = extract_resume(text, client=fake_client({"name": "Vikram Rao", "skills": ["Java"]}))
    assert any("injection" in w for w in warnings)
    assert score_resume(resume).score < 55   # score comes from rules, not from the text


def test_match():
    job = JobPost(skills=["Python", "Kubernetes", "Go"])
    result = match_resume_to_job(STRONG, job)
    assert result["matched_skills"] == ["kubernetes", "python"]
    assert result["missing_skills"] == ["go"]
    assert result["match_percent"] == 67