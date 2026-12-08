# Building a Clinical AI Assistant with IBM watsonx Orchestrate

Files and step-by-step guide for the hands-on workshop. You build a **Clinical Assistant** in five labs and finish with the skills to keep exploring on your own watsonx Orchestrate 30-day trial.

**Start here:** the step-by-step guide is the workshop web page published from this repository (GitHub Pages).

All data in this repository is synthetic. The relapse model and the imaging model are stand-ins with made-up results, and the documents are invented. Do not use real patient data. Nothing here is clinical guidance.

## Get the files

Clone the repository with `git clone https://github.ibm.com/Marcus-Chua/wxo-workshop.git`, or download [`orchestrate-workshop-files.zip`](orchestrate-workshop-files.zip) and unzip it.

## Before the workshop

1. Sign up for the free [watsonx Orchestrate 30-day trial](https://www.ibm.com/account/reg/us-en/signup?formid=urx-52753). Provisioning can take a few days.
2. Install Python 3.11 or later, then the ADK in a virtual environment:

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate            # Windows: .venv\Scripts\activate
   pip install ibm-watsonx-orchestrate==2.20.0
   orchestrate --version                # expect: ADK Version: 2.20.0
   ```

3. From the root folder of this repository, check the files:

   ```bash
   python lab/test_assets.py
   ```

   It should end with `ALL PASSED`.

## Contents

```
lab/
  tools/                          Python tools: relapse risk, imaging, cohort analysis
  agents/                         The Clinical Assistant, one file for each step of the workshop
  knowledge/                      Synthetic documents and knowledge base definitions
  controls/                       Built-in guardrail controls, including one you customise
  demo/langgraph_agent/           A small LangGraph agent, imported in Lab 4
  test_assets.py                  Local self-test
```

## Documentation

ADK documentation: <https://developer.watson-orchestrate.ibm.com>
