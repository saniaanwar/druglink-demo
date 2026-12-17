# Find PubMed sentences that mention both drugs.
import re
import xml.etree.ElementTree as ET

import requests

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils" # free NCBI search API
TOOL = "druglink-demo"
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])") # split after . ! ? when a capital letter follows


def search_pmids(drug1, drug2, max_results=20):
    # Return PubMed IDs of articles whose title or abstract mentions both drugs
    # Both drugs plus "interact*", most relevant results first
    term = f'"{drug1}"[tiab] AND "{drug2}"[tiab] AND interact*[tiab]'
    r = requests.get(f"{EUTILS}/esearch.fcgi", timeout=15, params={
        "db": "pubmed", "term": term, "retmax": max_results, "retmode": "json",
        "sort": "relevance", "tool": TOOL})
    r.raise_for_status()
    return r.json()["esearchresult"]["idlist"]


def fetch_abstracts(pmids):
    # Returns a list of {pmid, title, abstract} for the given IDs
    if not pmids:
        return []
    r = requests.get(f"{EUTILS}/efetch.fcgi", timeout=30, params={
        "db": "pubmed", "id": ",".join(pmids), "retmode": "xml", "tool": TOOL})
    r.raise_for_status()
    # Pulls the ID, title and abstract text out of each article's XML
    articles = []
    for art in ET.fromstring(r.content).iter("PubmedArticle"):
        title_el = art.find(".//ArticleTitle")
        articles.append({
            "pmid": art.findtext(".//PMID"),
            "title": "".join(title_el.itertext()) if title_el is not None else "",
            "abstract": " ".join("".join(t.itertext()) for t in art.findall(".//Abstract/AbstractText")),
        })
    return articles


def find_span(drug, sentence):
    # Character span of the first mention of the drug (case-insensitive, allows a plural 's')
    m = re.search(r"\b" + re.escape(drug) + r"s?\b", sentence, flags=re.IGNORECASE)
    return (m.start(), m.end()) if m else None


def find_sentences(drug1, drug2, max_results=20):
    # Returns sentences that mention both drugs, with spans ordered as in training (e1 comes first)
    results = []
    for a in fetch_abstracts(search_pmids(drug1, drug2, max_results)):
        for sent in SENT_SPLIT.split(a["abstract"]):
            # Keep only sentences that mention both drugs
            s1, s2 = find_span(drug1, sent), find_span(drug2, sent)
            if not s1 or not s2:
                continue
            e1, e2 = sorted([s1, s2]) # whichever drug appears first becomes e1
            if e1[1] > e2[0]:  # overlapping mentions
                continue
            results.append({
                "pmid": a["pmid"], "title": a["title"], "sentence": sent,
                "e1_span": list(e1), "e2_span": list(e2),
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{a['pmid']}/",
            })
    return results

# Quick test: python pubmed.py
if __name__ == "__main__":
    hits = find_sentences("warfarin", "aspirin")
    print(f"{len(hits)} sentences found")
    for h in hits[:5]:
        print(h["pmid"], "|", h["sentence"])