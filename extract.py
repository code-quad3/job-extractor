"""Command-line entry point.

    python extract.py samples/job1_linkedin_messy.txt     # from a file
    python extract.py                                      # paste text, then Ctrl+D (Ctrl+Z Enter on Windows)
    python extract.py --url https://boards.greenhouse.io/...   # public job page (not LinkedIn)
"""

import argparse
import sys

from dotenv import load_dotenv

from extractor import extract


def fetch_url(url: str) -> str:
    import requests
    from bs4 import BeautifulSoup

    if "linkedin.com" in url:
        sys.exit("LinkedIn pages need a login and can't be fetched. Copy the job text and paste it instead.")
    resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0 job-extractor"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    return soup.get_text("\n", strip=True)


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Extract clean JSON from a messy job post.")
    parser.add_argument("file", nargs="?", help="Text file with the job post (omit to paste)")
    parser.add_argument("--url", help="Public job page URL (Greenhouse, Lever, careers pages)")
    parser.add_argument("--model", help="Groq model id (default: GROQ_MODEL env or openai/gpt-oss-20b)")
    parser.add_argument("--type", choices=["job", "resume"], default="job", help="What the input is")
    parser.add_argument("--job", help="With --type resume: a job post file to match the resume against")
    args = parser.parse_args()

    if args.url:
        text = fetch_url(args.url)
    elif args.file:
        with open(args.file, encoding="utf-8") as f:
            text = f.read()
    else:
        print("Paste the job post, then press Ctrl+D (Mac/Linux) or Ctrl+Z then Enter (Windows):",
              file=sys.stderr)
        text = sys.stdin.read()

    kwargs = {"model": args.model} if args.model else {}
    
    if args.type == "resume":
        import json
        from resume import extract_resume, match_resume_to_job, score_resume

        resume, warnings = extract_resume(text, **kwargs)
        out = {"resume": resume.model_dump() if resume else None, "warnings": warnings}
        if resume:
            out["score"] = score_resume(resume).model_dump()
            if args.job:
                with open(args.job, encoding="utf-8") as f:
                    job = extract(f.read(), **kwargs).data
                if job:
                    out["job_match"] = match_resume_to_job(resume, job)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return
    result = extract(text, **kwargs)
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()