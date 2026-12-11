# MYbot

This project creates a local chatbot on my M5 MacBook. MYbot features experimental memory features running on my laptop at http://localhost:8000 . It is a variation on CSCLbot, adapted for experimentation and research on the nature of AI agent cognition. Because it runs locally, there are no restrictions due to copyrights or privacy concerns. Documents found in eLibrary, ijCSCL, the web, etc. are available as complete texts (not just summaries). MYbot uses "Inkling 2 Mini," a small, but powerful reasoning LLM that fits on my laptop. It was just released. It has open weights, so it can be fine-tuned. MYbot extends its knowledge base with RAG access to eLibrary and ijCSCL from my other projects. It allows setting relevance levels for documents included in query responses and additions of various forms of memory. It is instrumented to store all interactions, including the LLM’s thinking and responses. The rationale for MYbot is presented in: http://GerryStahl.net/pub/times.pdf 

The project includes: 
- setting up a local small LLM with open weights.
- defining multiple forms of memory
- post-training or fine-tuning the model with documents from ijCSCL and my eLibrary, as well as philosophy texts
- studying its reasoning
- saving its interactions to memory
- post-training or fine-tuning with its history of interactions so it learns and grows continuously
- investigating the model's thinking in order to compare human cognition, group cognition and agent cognition

## Project Goals

**Primary Objective:** 
- This project creates a chatbot running lcally. It includes experimental memory features that are included in its reasoning context.

- MYbot is downloaded from:

- MYbot's reasoning is permanently included in its memories of interactions.

- MYbot is post-trained or fine-tuning on my writings (300 essays) and on ijCSCL articles (300 articles) and on philosophy texts.

- MYbot learns from its interactions and is post-trained periodically on its past interactions.

- MYbot has models of itself, its past interactions, its users

**Key Targets:**
- Capture history of MYbots interactions
- Capture history of MYbots special post-trainings, and other experimental features added.

**Commentary & Notes:**
- MYbot is a "personal AI agent," not a universal one. It is based on a commercial LLM model that is universal. But then it is personalized to a specific user or user community -- those who use the particular computer that MYbot runs on.

- This particular bot started with the universal training common to the commercial model it started from. But it is open-weights, which means its parameters, which store its knowledge, can be changed, so that it is no longer identical to other models based on the same commercial model. All the experimental aspects of. MYbot are specific to the version running on this computer. For instance, weights are changed by post-training and other forms of continued learning, such as additional on-going training using the history of query/response interactions.

- MYbot is individualized and growing (learning, aging).

## Plan

**Goal and users:**
- a locally run LLM, that can replace some functions of Claude locally, avoiding charges for tokens.
- a chat agent based on it, that can answer my queries and assist in VSCode, etc.
- a platform for experimental research on AI agent cognition

**Concrete behaviors:** 
- post-training or fine-tuning of LLM on pdfs of writings that are relevant to me. Alternatively, RAG access to a library of pdfs (including from my other projects).
- analog of self-consciousness, 
- analog of continuous temporal awareness across sessions, 
- analog of theory-of-mind awareness of profiles of me and other people,
- analog of memory of all previous sessions, including queries and <thinking>
- analog of records of reasoning

**Constraints:** 
- run entirely locally on Mac Pro M5 with 32GB RAM and 4 TB storage

**Structure:** 
- File folders are defined in ~AI/mybot/
- Storage of session memory, etc in JSON/PKL files, synchronized for efficiencly and human-readability
 - End of development sessions: clean up code, tests of code, update documentation, upload to GitHub and commit

**Tests:**
          Request and facilitate user testing as appropriate.


## Inkling 2 Mini -- the LLM model

- General Information: Inkling 2 Mini is a general-purpose multimodal model that accepts text and image inputs and generates text outputs. It is intended for use in English and other languages, and across multiple coding languages. The model is designed to be used by developers building AI-powered applications, including agentic and tool-use systems, coding assistants, chatbots, and retrieval-augmented generation systems, and is suitable for general-purpose conversational use, instruction-following, and other natural language and visual tasks. It is released with open weights to support research, fine-tuning and integration into third-party products by downstream developers.

- Date of release: November 20, 2026

- On Apple Silicon: Ollama and Exo Labs

- Inkling 2 Mini can also be post-trained with: Miles, SkyRL

- Inkling 2 Mini can also be fine-tuned with: Tinker

 - Architecture type: A 24-layer decoder-only transformer with sparse Mixture-of-Experts (MoE) feed-forward layers. The middle 12 layers run three times with shared weights, giving 48 layer applications per token from 24 layers of weights. In each layer, each token is routed to 8 of 128 experts. Attention is a hybrid of local and global layers. The model is natively multimodal – images are encoded via a vision transformer – with image and text inputs projected into a shared hidden space and processed jointly by the decoder.

- Parameters:26.4B, 3.4B active; Note: each extra pass through the looped layers adds about 1.0B effective active parameters. Since the model runs with three passes, there are 5.4B effective active parameters per token.

## LLM models on this computer:
- Ollama has 8 entries installed: Manifest: /Users/GStahl2/.ollama/models/manifests/registry.ollama.ai/library/inkling-2-mini/latest

- Model	Parameters	Size on disk	Quantization
mybot:latest	        26.4B	20 GB	nvfp4
inkling-2-mini:latest	26.4B	20 GB	nvfp4
qwen2.5:14b	            14.8B	9.0 GB	Q4_K_M
llama3.1:8b	            8.0B	4.9 GB	Q4_K_M
llama3.1:latest	        8.0B	4.9 GB	Q4_K_M
llama3:latest	        8.0B	4.7 GB	Q4_0
gemma3:4b	            4.3B	3.3 GB	Q4_K_M
nomic-embed-text:latest	137M	274 MB	F16
- embedding length      2304               
- Same weights: mybot is your custom model from the Modelfile, built on inkling-2-mini, so they share the same weights. Likewise, llama3.1:8b and llama3.1:latest have the same ID. The real disk use is about 39 GB, not the roughly 72 GB you get by adding up the Size column.
- Embedding model: nomic-embed-text produces embeddings for search. It isn't a chat model.

## Initial steps

- Update Ollama. Use the menu-bar icon and choose "Restart to update", or install from ollama.com/download. Then check ollama --version shows 0.40.17 or newer.

- Pull the model. Run ollama pull inkling-2-mini. This is the default tag, 26b-a5b. There is also an MLX build, inkling-2-mini:26b-a5b-nvfp4, that may run faster on Apple Silicon.

- Smoke test. Run ollama run inkling-2-mini "Hello", then check memory use and speed in Activity Monitor.

- Set the context size. The model supports a 1M-token context, but your RAM can't handle that. Start with 32k, for example /set parameter num_ctx 32768. The server's default already comes out at 32768.

- Create a MYbot Modelfile. Build FROM inkling-2-mini with a system prompt, then run ollama create mybot -f Modelfile. Keep it in ~/AI/mybot/ so it is tracked in git.

- Call it from code. Use the Ollama Python client or the local API at localhost:11434 for the memory layer (JSON files, then RAG over your PDFs).

- Fine-tuning comes later. Ollama only runs models; it can't fine-tune them. The README lists Tinker for fine-tuning and Miles or SkyRL for post-training. Fine-tuned weights would need converting back to GGUF or MLX to run in Ollama.




## Status

Working: a local chat with the `mybot` model (Inkling 2 Mini) in a web front end; basic context (self-model, user profile, recent chats); six sources to tick, each with a level (Strict, Balanced, Off): past chat sessions, ijCSCL articles, Stahl eLibrary, AI papers (the last three are RAG over local indexes), web search and papers search (see "Options panel" below for what each searches); a model-based relevance filter; follow-up questions; and a history that records, for every answer, the options chosen and what each option contributed. References come from one shared source (`~/AI/elibrary/references/`) and chapters are cited by the year the essay was first published.

Not done yet: checking the reference data of the new AI papers (many authors, years and sites were guessed from the PDFs; see AI papers below); fine-tuning or post-training on your essays and the journal articles; filtering of RAG results; analysis tools for the saved reasoning.

CSCLbot port (1 Dec 2026): the MYbot interface (six sources with levels, optional profile, About pop-up) now runs as the online CSCLbot (https://csclbot.gerrystahl.net, branch history in `~/AI/csclbot`, decisions in `~/AI/csclbot/documentation/porting_decisions.md`), with Claude Haiku as the model, an entry gate (agree + Cloudflare Turnstile), per-visitor and global limits, a research log, and Brave web search and scholarly paper search. AI papers are online since 2 Dec 2026 (public documents only, via the `public` column in `~/AI/elibrary/references/documents.csv`: full text for 13 open-licence papers, section summaries and a keyword index for 45, Heimann's book never; `~/AI/csclbot/src/build_ai_index.py` copies them from `data/library/papers/` and `data/papers/summaries.jsonl`). Still to come: relevance-based recall of chats (not planned: nothing is saved online) and collaboration features.

## AI papers in the RAG

About 59 PDFs (arXiv papers, Anthropic and other research pages saved as PDF, a thesis, Heimann's book *Sutskever's List*, blog articles) are indexed and searched with the **AI papers** source (separate from **Stahl eLibrary** and **ijCSCL articles**); results are cited like "(Park et al., 2023, pp. 8-10)" and shown under "AI papers". Full text stays on this computer (`data/papers/`, `data/library/papers/`, both git-ignored); only reference data is shared with the other projects.

- **Add or change papers:** put PDFs in `data/papers/`, then run, in this order, `.venv/bin/python scripts/catalog_papers.py` (lists new files in `data/papers/catalog.csv`, where you can set `include` to `no`, and adds a row for each to `~/AI/elibrary/references/documents.csv`: arXiv papers get authors, year and title from arXiv; for other PDFs the title, site, URL and year are guessed and the row is flagged in its `review` column), then check the new `ai:` rows in `documents.csv` and run `~/AI/elibrary/references/build_references.py` (this also corrects references later, with no re-indexing), then `.venv/bin/python scripts/ingest_papers.py` (only new or changed files are embedded).
- **How the text is cut:** `scripts/ingest_papers.py` reads each PDF page by page (PyMuPDF), drops running heads, footers, page numbers and the reference list, joins hyphenated words, keeps paragraphs whole and gathers them into passages of about 170 words; a new section heading starts a new passage, and an overlong paragraph is split at sentence ends. Each passage keeps its PDF page range and section heading. Passages are embedded with `e5-base-v2` and indexed with BM25 in `data/library/papers/`; the search fuses the two rankings like it does for the books.
- **Pages** are PDF pages (page 1 = first page of the file), which for some documents differ from the printed pages. For a book, put its number of front-matter pages in the `page_offset` column of `catalog.csv` (21 for *Sutskever's List*): those pages are skipped and the rest are numbered as in print.
- **Level:** a paper is returned only if its best passage is close enough to the question (cosine similarity, `core.AI_PAPER_LEVELS`): Strict 0.85, Balanced 0.80 (default), Off none (the three closest papers however distant). A question about Marx then gets no AI papers while a question about agent memory gets up to three.
- **Reference types** for these documents are `preprint` (venue arXiv), `article`, `web_page` and `book`; see `~/AI/elibrary/references/README.md`. Documents are cited by author and year, and the id of each is `ai:arxiv-<id>` or `ai:<title words>`.

## Running MYbot

- Setup (once): `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`, then `ollama create mybot -f Modelfile` (Ollama must be running).
- RAG search needs the index in `data/library/` (see RAG search). Web search and the SearXNG sources of Find papers need SearXNG (see Web search and Find papers); start it with `scripts/start_searxng.sh`.
- Web front end (FastAPI + HTML): `.venv/bin/uvicorn app_fastapi:app --app-dir src --port 8000`, then open http://localhost:8000. The whole page (HTML, CSS, JavaScript) is the single file `src/web/index.html`, so colors, wording and options can be changed there.
- The front end only calls `core.chat_turn`, so another one (a CLI, say) could be added. Each chat, including the model's thinking, is saved as JSON in `history/`.
- Tests: `.venv/bin/pytest -q` (they use stand-ins for Ollama, SearXNG and the web, so they need no model or network).

## Project layout

| Path | Purpose |
|---|---|
| `Modelfile` | MYbot's identity (the SYSTEM prompt) for `ollama create mybot` |
| `src/core.py` | all chat logic, no UI code: one turn (`chat_turn`), memory and context, history format, follow-up rewriting, relevance filter |
| `src/library_search.py` | search of the e-library and ijCSCL index (copied from CSCLbot) |
| `src/web_search.py` | general web search through SearXNG |
| `src/paper_search.py` | paper search: OpenAlex, ERIC, and SearXNG science engines plus JSTOR and arXiv |
| `src/app_fastapi.py`, `src/web/index.html` | FastAPI server and the HTML page |
| `scripts/end_of_day.sh`, `scripts/start_searxng.sh` | end-of-day routine; start/stop SearXNG |
| `tests/` | pytest tests |
| `data/papers/` | PDFs of AI papers, `catalog.csv` (file, id, include) and `manifest.csv` (arXiv downloads); git-ignored |
| `scripts/catalog_papers.py`, `scripts/ingest_papers.py` | list new PDFs and seed their references; cut, embed and index them |
| `history/`, `memory/profiles/`, `personality/self.json`, `data/library/` | your chats, profiles, self-model and the library index; git-ignored because the repository is public |
| `config/`, `data/`, `learning/` | placeholders for later work |

## History format (one JSON file per chat in `history/`)

A chat has `id`, `model`, `user`, `created`, `title` (the chat name), `rating` (your own rating of the chat, 1-9, default 5; edit it by hand in the file) and `messages`. A user message is `{role: "user", time, query}`. Each MYbot message (`role: "MYbot"`) is a record of one turn with a slot for what every option and stage contributed, in this order (slots appear only when used):

| Slot | Holds |
|---|---|
| `options` | the choices for this question: `recall`, `ijcscl`, `elibrary`, `ai_papers`, `web`, `papers` (true/false), the level of each source `recall_filter`, `ijcscl_filter`, `elibrary_filter`, `ai_papers_filter`, `web_filter`, `papers_filter` (off/balanced/strict), `context` (always true now), `user`, `model` (older chats have `RAG` and one `filter` instead) |
| `searched_for` | the standalone question that was searched, if it differs from the question asked |
| `context` | each document in the context: `identity` (Modelfile), `self-model` and `profile` (saved in full, since they change), `earlier_session` (id, title, date), each with its `chars` |
| `context_chars` | size of the whole system prompt |
| `recalled_chats` | with "Recall relevant past chats": the earlier chats considered (up to 10) (`title`, `created`, `rating`, embedding `similarity`) with the relevance judgment, as for web results; the kept ones are also listed in `context` as `relevant_chat` |
| `ijcscl`, `elibrary`, `ai_papers`, `web`, `papers` | what each search returned, in rank order, with the citation data and passages or snippets MYbot was given (library and AI-paper results also have `score` and `similarity`). An empty list means it searched and found nothing. With the relevance filter on, each web and paper result also has `relevance: {score, kept, reason?}` and only the kept ones were used. |
| `filter` | how the relevance filter ran: `model`, then `web_level`/`web_min_score`, `papers_level`/`papers_min_score` and `recall_level`/`recall_min_score` for the sources that were judged, results `judged` and `kept`, `seconds` |
| `notices` | searches that failed in whole or in part |
| `thinking`, `response` | the model's reasoning and its answer |
| `sources` | the references shown to the user (RAG, web and paper results combined) |

In the file, `thinking` and `response` are lists of lines that end with a blank line (join the lines with newlines, dropping the last blank one, to get the text), so an editor can fold them like the other slots; `sources` and the search slots are lists or objects and fold already. In memory and in the front ends they are plain strings. `scripts/rewrite_history.py [--backup DIR]` rewrites every chat in `history/` in this format (safe to repeat; it also converts older chats).

The page shows `response` as the main text and every other slot as a section that opens and closes. Chats saved before this layout (user text under `content`, role `assistant`, slots `memory` and `library`, or the answer under `content`) still load under the current names and are shown the same way; they are rewritten in the new layout only if you continue them. The layout is defined by `core.MESSAGE_KEYS`.

## Follow-up questions

- A chat holds up to 8 questions (`core.MAX_QUESTIONS`, as in CSCLbot); the page shows how many are left.
- Without RAG, a follow-up works because the whole conversation is sent to the model each time.
- With RAG, web, paper search or chat recall on, a follow-up is first rewritten into a standalone question by the local model (`core.standalone_question`, using the last 3 question/answer pairs), so "How do they differ from individual cognition?" is searched as "How does group cognition differ from individual cognition?". The rewritten question is shown as "Searched for: ..." and saved with the answer. This adds about 5-7 seconds to a follow-up.

## Options panel, Web search and Find papers

MYbot always uses its basic context (its identity from the Modelfile, the self-model, the profile of the person it is talking with and the most recent chats). The sidebar then lists six sources, one row each: a checkbox, a level selector (active only while the box is ticked) and a "?" that opens that source's instructions (they live in `src/web/index.html`).

| Source | What it searches | Level means |
|---|---|---|
| Past chat sessions | your earlier chats rated above 3 | embedding similarity picks 10 candidates, the model judges them 0-3 |
| ijCSCL articles | the 470 ijCSCL articles, editorials and corrections: a summary of each, the full text of the ~90 open-access ones, and a keyword index for rare words (same index as the e-library, group "article") | embedding similarity of the best passage |
| Stahl eLibrary | the 22 volumes (337 chapters): passages with book page numbers and chapter summaries (group "book") | embedding similarity |
| AI papers | the PDFs in `data/papers/` (see above) | embedding similarity |
| Web search | the open web through the local SearXNG server (Bing, Brave, Yahoo, Google CSE): titles, links, snippets | the model judges each result 0-3 |
| Papers search | scholarly sources (OpenAlex, ERIC, Semantic Scholar, Crossref, arXiv, and JSTOR and arXiv through web search): citation data, links and abstracts | the model judges each result 0-3 |

Strict keeps close or direct matches, Balanced also related ones, Off keeps everything (the best few for the local sources). The similarity cut-offs are `core.LIBRARY_LEVELS` (0.86 / 0.82) and `core.AI_PAPER_LEVELS` (0.85 / 0.80); on the e-library index, related questions score 0.86-0.90 and unrelated ones 0.73-0.81.

Web search and Papers search are independent (use none, one or both):

- **Web search** gives MYbot titles, links and snippets from the open web, to answer from. It uses a local SearXNG metasearch server (`src/web_search.py`).
- **Papers search** lists scholarly works with an in-text citation, an APA-style reference and a link, often best as a follow-up question after a web or RAG answer. It searches, in parallel (about 5 seconds, `src/paper_search.py`): OpenAlex and ERIC directly (no account), plus Semantic Scholar, Crossref and arXiv through SearXNG, plus `site:jstor.org` and `site:arxiv.org` web searches. Results are merged, de-duplicated and interleaved (at most 14). If some sources fail, you get a notice and the rest are used.
- Only titles, citation data and abstracts or snippets are retrieved, not the papers. MYbot is told to cite only what the results show and never to invent links. Links in answers and in the saved `sources` are clickable.
- Not searched directly: Google Scholar (blocks automated queries) and arXiv's own API (rate-limits strictly; arXiv is reached through SearXNG instead). JSTOR has no free search API, so only titles and snippets from a `site:jstor.org` search are available, and most JSTOR full texts need access.
- Both options send your (rewritten) question to outside services; everything else in MYbot stays on this computer.
- Web results that are also in the paper list (same arXiv or JSTOR page) are dropped from the web list, and garbled titles (JSTOR) are replaced by the start of the snippet.

**Levels.** Every source has its own level selector in the options panel (Strict, Balanced, Off): web search, online papers, recalled chats and AI papers; the library has none. For web results, online papers and recalled chats the local model reads each result (title and abstract or snippet) with your question and the last three question/answer pairs, and scores it 0-3: 3 directly addresses the question, 2 is related but narrower or from a different angle, 1 shares keywords only, 0 is unrelated. The level sets what is kept: **Strict** (default for web and online papers) keeps only 3, **Balanced** keeps 2 and 3, **Off** keeps everything. Only kept results go into the prompt and the Sources list, and if none are kept MYbot is told so. The filter takes about 10-20 seconds (one model call for all results) and RAG results are not filtered. If the model call fails you get a notice and all results are used. Every result stays in its slot in the history with its score and, for dropped ones, a short reason, and the page lists them under "Filtered out", so you can check what the filter did. The levels are set in `core.RELEVANCE_LEVELS`.

**SearXNG setup** (once; no Docker): `git clone --depth 1 https://github.com/searxng/searxng searxng` (inside this project; the folder is git-ignored), then in that folder `python3 -m venv .venv`, `.venv/bin/pip install -U pip setuptools wheel pyyaml msgspec typing_extensions`, `.venv/bin/pip install -r requirements.txt`, `.venv/bin/pip install --use-pep517 --no-build-isolation -e .`. Its settings are in `searxng/mybot-settings.yml` (JSON output on; Brave, Bing, Yahoo and Crossref on; Google Scholar off. DuckDuckGo and Google CSE are on by default but soon show a CAPTCHA or rate limit when you test heavily, which is why the others are added). Start it with `scripts/start_searxng.sh` (`status` and `stop` also work; log in `searxng/searxng.log`); it listens on http://127.0.0.1:8888 (override with `SEARXNG_URL`). If it is not running, "Search the web" and the SearXNG sources of "Find papers" report that and the answer goes on without them. OpenAlex allows a small free daily allowance per network; for more, get a free key at openalex.org and `export OPENALEX_API_KEY=...` before starting the server.

## Memory (in `core.py`)

- `build_context(session)` builds the system message sent with every request and returns it together with a list of what went into it (saved in the history's `context` slot): the SYSTEM text from the `Modelfile` (Ollama drops the Modelfile SYSTEM when a request has its own system message, so it is re-sent), the self-model, the profile of the current user, and a condensed recall of the most recent earlier sessions, including shortened thinking (budget: 5 sessions / 6000 characters). Retrieved RAG, web and paper results are appended.
- Self-model: `personality/self.json`. User profiles: `memory/profiles/<Name>.json`. Both are created with empty fields on first use; edit them by hand. A profile of 2,000-4,000 characters is comfortable; the context is 32k tokens. A file that is not valid JSON gives an error naming the file instead of breaking the page.
- The sidebar lets you pick or add the person you are talking with (saved in each message's `options`) and switch memory off to compare behavior with and without it.
- **Recall relevant past chats** (checkbox): finds earlier chats about your question and adds the relevant ones to the context (kept ones are listed as `relevant_chat`). Only chats whose `rating` is above `core.MIN_RATING` (3) are considered; a chat's rating is a top-level key in its history file (1-9, default 5) that you change by hand. An active chat is kept in memory by the server, so change a rating when that chat is not open.
  1. **Candidates by embedding.** `nomic-embed-text` (Ollama) embeds the question and each chat (title, every question and the start of every answer); the 10 closest chats (`core.RECALL_CANDIDATES`) become candidates. The embeddings are not stored in the history (they are derived data, and would swamp the readable JSON); they are cached in `data/chat_index.json` (git-ignored) and recomputed only when a chat's text changes, so each question costs one embedding call.
  2. **Judging.** The model scores the candidates 0-3 in the same call as any web and paper results. **Chat recall level** (its own selector; web and online papers stay Strict by default) decides which chats are kept: Balanced (default) keeps 2-3, Strict only 3, Off keeps all candidates without judging, which suits a small history.
  3. **More than 10?** If there are more rated chats than candidates and the last candidate was also kept, a notice says more of them may be relevant. Raise `core.RECALL_CANDIDATES` if that happens often.
  4. **Context size.** Kept chats share 12,000 characters (each is cut to its share, from the start). While recall is on, the recent-session part of the basic context drops from 5 to `core.RECENT_WITH_RECALL` (2) sessions, and chats already included there are not repeated. Recent sessions ignore ratings.

## RAG search (over the e-library and ijCSCL articles)

- Tick **ijCSCL articles** and/or **Stahl eLibrary** in the sidebar to retrieve passages for your next message. They are added to the system prompt with their APA in-text citations, and the results are saved in the answer's `ijcscl` and `elibrary` slots (with rank order, scores, similarity and the passages MYbot was given) and shown under "ijCSCL articles", "Stahl eLibrary" and "Sources" (full APA references). Chats saved before the split have one `RAG` slot.
- `src/library_search.py` is copied from the CSCLbot project (`~/AI/csclbot/src/search.py`): dense `e5-base-v2` + BM25 + a page-level keyword index, merged by reciprocal rank fusion. It covers 17,441 e-library chunks, 335 chapter summaries, 463 ijCSCL article summaries and 8,226 passages of open-access articles. Retrieval only; Inkling writes the answer.
- Reference data (authors, years, titles, APA references) is kept apart from the index, so correcting it needs no new embeddings. It is maintained in one place for all projects, `~/AI/elibrary/references/` (see its README): edit `books.csv` or `documents.csv` there and run `build_references.py`, which also writes `data/library/references.json` here. A chapter is cited by the year the essay was first published, for example "(Stahl, 1975, pp. 19, 22)".
- The index (about 140 MB) is a copy of `~/AI/csclbot/data/index` and `references.json` in `data/library/`. It is git-ignored, so on a new machine copy it from CSCLbot again. The `e5-base-v2` model must be in the Hugging Face cache (`~/.cache/huggingface`); it is loaded offline.
- Follow-up questions are rewritten before searching (see Follow-up questions).

## Look and feel

- Light green: the colors are CSS variables at the top of `src/web/index.html`, which also holds any HTML, instructions and widgets you want to change. The sidebar's options each carry a visible instruction; the response is the main text of an answer, and context, recalled chats, RAG, web search, papers, thinking and sources are sections that open and close.

## End-of-day routine

- Run `scripts/end_of_day.sh [-m "commit message"] [-n]` (`-n` = dry run). It cleans caches, lints and formats with ruff, runs pytest, warns if code changed without a README update, then commits and pushes. It stops at the first failure.
- To add a Co-authored-by line to the commit, set `COMMIT_TRAILER="Co-authored-by: Name <email>"` when running it.
- Chat history (`history/*.json`), profiles, the self-model and the library index are git-ignored because the repository is public. SearXNG (`searxng/`, its own git clone) and `mybot_history_backup/` (old chat backups) sit inside the project folder but are git-ignored.
