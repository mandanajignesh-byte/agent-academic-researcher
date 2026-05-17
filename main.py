import os
import re
import sys
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

import requests


ARXIV_API_URL = "https://export.arxiv.org/api/query"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.1-8b-instant"
TIMEOUT = 10


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def clean_text(value: Any) -> str:
    if not value:
        return ""
    text = re.sub(r"\s+", " ", str(value))
    return text.strip()


def arxiv_text(entry: ET.Element, tag: str, namespaces: Dict[str, str]) -> str:
    node = entry.find(f"atom:{tag}", namespaces)
    return clean_text(node.text if node is not None else "")


def fetch_arxiv_papers(task: str) -> Dict[str, Any]:
    try:
        response = requests.get(
            ARXIV_API_URL,
            params={
                "search_query": f"all:{task}",
                "start": 0,
                "max_results": 5,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            },
            timeout=TIMEOUT,
            headers={"User-Agent": "agent-academic-researcher/1.0"},
        )
        response.raise_for_status()

        root = ET.fromstring(response.text)
        namespaces = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
        papers = []

        for index, entry in enumerate(root.findall("atom:entry", namespaces), start=1):
            authors = [
                clean_text(author.find("atom:name", namespaces).text)
                for author in entry.findall("atom:author", namespaces)
                if author.find("atom:name", namespaces) is not None
            ]
            links = entry.findall("atom:link", namespaces)
            paper_url = ""
            pdf_url = ""
            for link in links:
                href = link.attrib.get("href", "")
                title = link.attrib.get("title", "")
                rel = link.attrib.get("rel", "")
                if rel == "alternate":
                    paper_url = href
                if title == "pdf":
                    pdf_url = href

            papers.append(
                {
                    "id": index,
                    "title": arxiv_text(entry, "title", namespaces),
                    "authors": authors[:8],
                    "published": arxiv_text(entry, "published", namespaces)[:10],
                    "updated": arxiv_text(entry, "updated", namespaces)[:10],
                    "abstract": arxiv_text(entry, "summary", namespaces),
                    "url": paper_url,
                    "pdf_url": pdf_url,
                }
            )

        return {"papers": papers, "error": None}
    except Exception as exc:
        return {"papers": [], "error": f"{type(exc).__name__}: {exc}"}


def extract_method_clues(abstract: str) -> List[str]:
    clues = []
    lowered = abstract.lower()
    method_terms = [
        "dataset",
        "benchmark",
        "simulation",
        "model",
        "experiment",
        "evaluation",
        "case study",
        "survey",
        "framework",
        "algorithm",
        "empirical",
    ]
    for term in method_terms:
        if term in lowered:
            clues.append(term)
    return clues[:4]


def fallback_key_finding(paper: Dict[str, Any]) -> str:
    abstract = paper.get("abstract", "")
    sentences = [clean_text(sentence) for sentence in re.split(r"(?<=[.!?])\s+", abstract) if clean_text(sentence)]
    if sentences:
        return sentences[0]
    return "No abstract text was available for this paper."


def groq_report(task: str, papers: List[Dict[str, Any]], failures: List[str]) -> Optional[str]:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key or not papers:
        return None

    paper_blocks = "\n\n".join(
        (
            f"[{paper['id']}] {paper['title']}\n"
            f"Authors: {', '.join(paper['authors']) or 'Unknown'}\n"
            f"Published: {paper['published']}\n"
            f"URL: {paper['url']}\n"
            f"Abstract: {paper['abstract'][:1500]}"
        )
        for paper in papers
    )
    failure_note = "\n".join(failures) if failures else "No API failures."
    prompt = f"""
Research task: {task}

ArXiv papers:
{paper_blocks}

Status:
{failure_note}

Write an academic-style analysis that focuses on evidence, methodology, limitations,
conflicting findings, and what remains uncertain. Use only the provided papers.

Required headings exactly:
Academic Overview
Top Papers with key findings
Research Consensus
Open Questions

For each top paper, include title, year/date, likely method or evidence type, key finding,
and citation marker like [1]. Keep the tone analytical, not promotional.
"""

    try:
        response = requests.post(
            GROQ_API_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": GROQ_MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are an academic analyst who is careful about evidence and uncertainty.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
                "max_tokens": 1600,
            },
            timeout=TIMEOUT,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        failures.append(f"Groq API failed: {type(exc).__name__}: {exc}")
        return None


def fallback_report(task: str, papers: List[Dict[str, Any]], failures: List[str]) -> str:
    lines = [
        "Academic Overview",
        (
            f"This academic scan reviews the latest {len(papers)} ArXiv paper(s) retrieved for '{task}'. "
            "The analysis emphasizes abstracts, declared methods, and the degree to which findings appear settled or preliminary."
        ),
    ]
    if failures:
        lines.append("Some services failed, so conclusions are limited to the available ArXiv metadata and abstracts.")

    lines.extend(["", "Top Papers with key findings"])
    if papers:
        for paper in papers:
            authors = ", ".join(paper["authors"][:3])
            if len(paper["authors"]) > 3:
                authors += " et al."
            method_clues = extract_method_clues(paper["abstract"])
            method_text = ", ".join(method_clues) if method_clues else "method not clear from abstract"
            lines.append(
                f"- [{paper['id']}] {paper['title']} ({paper['published']}). "
                f"Authors: {authors or 'Unknown'}. Evidence/method: {method_text}. "
                f"Key finding: {fallback_key_finding(paper)}"
            )
    else:
        lines.append("- No ArXiv papers were retrieved.")

    lines.extend(["", "Research Consensus"])
    if papers:
        lines.append(
            "- The retrieved papers collectively suggest an active research area, but consensus should be treated cautiously "
            "because this agent only reviews the latest ArXiv abstracts and does not validate peer-review status, datasets, or results."
        )
        lines.append(
            "- Methodological claims appear abstract-dependent; stronger consensus would require comparing experiments, benchmarks, "
            "sample sizes, assumptions, and reproducibility artifacts across the full papers."
        )
    else:
        lines.append("- No research consensus can be inferred without retrieved papers.")

    lines.extend(["", "Open Questions"])
    lines.append("- Which findings have been independently replicated or peer reviewed?")
    lines.append("- What datasets, benchmarks, or real-world settings were used, and are they comparable?")
    lines.append("- Do the papers report limitations, negative results, or safety constraints that alter the interpretation?")
    lines.append("- How directly do the retrieved papers address the exact task rather than adjacent technical themes?")

    if failures:
        lines.append("")
        lines.extend(f"- {failure}" for failure in failures)

    return "\n".join(lines)


def main() -> None:
    configure_stdout()
    task = os.environ.get("TASK", "").strip()
    if not task:
        print(
            "Academic Overview\n"
            "No TASK environment variable was provided.\n\n"
            "Top Papers with key findings\n"
            "- Set TASK to an academic topic and run the agent again.\n\n"
            "Research Consensus\n"
            "- No consensus can be inferred without a task.\n\n"
            "Open Questions\n"
            "- What topic should be searched in ArXiv?"
        )
        return

    result = fetch_arxiv_papers(task)
    papers = result["papers"]
    failures = [f"ArXiv API failed: {result['error']}"] if result.get("error") else []
    report = groq_report(task, papers, failures) or fallback_report(task, papers, failures)
    print(report)


if __name__ == "__main__":
    main()
