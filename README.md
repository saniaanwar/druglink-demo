# DrugLink Demo

DrugLink shows what PubMed abstracts say about how two drugs interact. Type in two drug names, and it finds sentences that mention both, then a fine-tuned PubMedBERT model labels each sentence with the type of interaction it describes.


## How it works

1. **Search:** finds PubMed abstracts that mention both drugs, using the free NCBI E-utilities API.
2. **Filter:** splits the abstracts into sentences and keeps only those that mention both drugs.
3. **Label:** marks the two drugs in each sentence and classifies it with the model.
4. **Summarize:** shows how many sentences describe an interaction, with each sentence linked to its PubMed source.

## Interaction types

| Type | Meaning |
|---|---|
| mechanism | One drug changes how the body absorbs, breaks down, or clears the other |
| effect | Taking them together changes what the drugs do (for example, more bleeding) |
| advise | A warning or recommendation about using them together |
| int | Says the drugs interact, without details |
| none | No interaction between the two drugs is described |

## Model

[`saniaanwar/druglink-pubmedbert`](https://huggingface.co/saniaanwar/druglink-pubmedbert) is PubMedBERT (BiomedBERT-base) fine-tuned on the DDI 2013 corpus (SemEval-2013 Task 9.2). It reaches a test micro-F1 of 0.83 over the four interaction types. 

This was built for [DrugLink](https://github.com/aqeelzaman/DrugLink), a CS6120 (NLP) team project comparing a fine-tuned encoder with a prompted LLM.

## How to run

Requires Python 3.11.

```bash
git clone https://github.com/saniaanwar/druglink-demo.git
cd druglink-demo
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt gradio
MODEL_ID=saniaanwar/druglink-pubmedbert python app.py
```

Open the link it prints (usually http://127.0.0.1:7860). The first search downloads the model (about 440 MB), so it takes longer; later searches are fast.

Without `MODEL_ID`, the app runs with dummy predictions, which is useful for testing the page.

## Files

| File | What it does |
|---|---|
| `app.py` | The Gradio web page |
| `pubmed.py` | PubMed search and sentence filtering |
| `model.py` | Loads the model and labels sentences |

A single-file version of this demo is also in the DrugLink repo as `demo.py`.

## Limitations

- The model labels **what each sentence says**. It does not judge whether an interaction is real or clinically important.
- It was trained mostly on drug-label text, so it can be less accurate on research abstracts.
- Drug names must match exactly. Brand names and synonyms (for example, "acetylsalicylic acid" for aspirin) are not matched.
- "No interaction found" does **not** mean a combination is safe.

**This is a research demo, not medical advice.**