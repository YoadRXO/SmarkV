# SmarkV — Master Plan

> Status: **draft, waiting for approval**. No code is written until this plan is approved.

## 1. The goal

One local app that:

1. **Teaches the AI** — drop in your files, click a button, and the AI knows them.
2. **Teaches you** — the same files become flashcards, quizzes and summaries, with spaced repetition.
3. **Does everything** — text, code, math, seeing images, making images, speech, and (later) video.
4. **Runs on your own computer** — fast, private, no cloud, on a normal gaming laptop.
5. **Is super easy** — no config files, no terminal needed for normal use.

## 2. Honest limits

- We do **not** train a giant model from scratch (that costs millions of dollars).
  We **combine the best open models**, make them fast, and **fine-tune them on your data**.
- What makes SmarkV special: all of it in one place, running locally, fast, and dead simple.
- Video generation on 6GB of VRAM will be short, low-res clips, and slow. That's an experimental phase.

## 3. Target hardware

| Part | Minimum | Dev machine |
|---|---|---|
| RAM | 16GB | ~26GB (WSL) |
| GPU | NVIDIA, 6GB VRAM (CPU-only mode works, slower) | RTX 4050 Laptop, 6GB |
| Disk | ~60GB free (SSD) | 786GB free |

## 4. Architecture: "a library of experts on disk"

```
                    ┌──────────────────────────┐
  You ── Web UI ──▶ │  Router (tiny, always on)│  decides which expert to use
                    └────────────┬─────────────┘
                                 │ loads ONE heavy expert at a time
        ┌───────────┬────────────┼────────────┬────────────┬───────────┐
        ▼           ▼            ▼            ▼            ▼           ▼
   Main brain    Personal     Vision       Image gen     Speech      Video
   (MoE: text,   expert       (see         (make         (listen/    (experimental)
   code, math)   (fine-tuned  images)      images)       talk)
                 on YOUR data)
        │
        └── Speculative decoding: a tiny "draft" model guesses words,
            the brain checks many at once → 2–3× faster
                                 │
                    ┌────────────┴─────────────┐
                    │ Knowledge base (your     │  search over your files (RAG)
                    │ files, indexed)          │
                    └──────────────────────────┘
```

**Models live on disk (~40–60GB total); only what's needed goes into RAM/VRAM.**

### Speed techniques (all three ideas)

| Technique | What it does | When |
|---|---|---|
| **Mixture of Experts (MoE)** | Main brain is big (~30B params), but only ~3B work per word. Experts stay in RAM, shared layers on GPU. | Phase 1 |
| **Speculative decoding** | Tiny model drafts 5–10 words, big model checks them in one pass. 2–3× faster, same quality. | Phase 1 |
| **Diffusion text models** | Writes the whole answer at once, then refines it. Can be 5–10× faster. | Phase 8 (research, added when good open models exist) |

Specific model names are **chosen by benchmark at build time** (the field changes monthly). Every expert is swappable.

## 5. "Teach the AI" — two ways, used together

| Way | Good for | How |
|---|---|---|
| **Knowledge base (RAG)** | **Facts** from your files — instant, no training | Files → chunks → search index; the AI looks things up before answering |
| **Fine-tuning (QLoRA)** | **Style, format, skills** (how to answer, your domain's language) | One "Train" button; trains a small adapter on the 6GB GPU (~4–8B base model) |

Important: fine-tuning is bad at memorizing facts and RAG is great at it, so SmarkV uses both automatically.

The training pipeline: your files → clean → auto-generate Q&A training examples (using the main brain) → you review/approve (optional) → train → test → done.

## 6. "Teach me" — the learning tool

- Drop in files → auto-generated **summaries, flashcards, quizzes** (multiple choice + open).
- **Spaced repetition** (FSRS algorithm): hard cards come back sooner.
- Progress dashboard: what you know, what you're weak on.
- "Explain it to me" mode: chat with your material and the AI quizzes you back.
- Shared data with the AI side: one upload feeds both.

## 7. Tech stack

| Layer | Choice | Why |
|---|---|---|
| Backend | Python + FastAPI | All AI tools are in Python |
| Text models runtime | llama.cpp (GGUF, quantized) | Fastest local runtime; supports MoE offload + speculative decoding |
| Image / video | diffusers (quantized) | Standard, supports small-VRAM tricks |
| Speech | Whisper (speech → text) + a small TTS | Local, multilingual |
| Fine-tuning | Unsloth / PEFT (QLoRA) | Fits 6GB VRAM |
| Knowledge base | SQLite + vector search | One file, zero setup |
| Frontend | Web UI in the browser (local) | Works everywhere, easy to make pretty |
| Install | One install script + first-run model downloader | "Super easy" |

Languages: **Hebrew + English** from day one (model choice is tested on both).

## 8. Phases

Each phase ends with something you can actually use.

| # | Phase | You get |
|---|---|---|
| 0 | **Foundation** | Repo structure, installer, hardware detector, model manager (download/store/load/unload models) |
| 1 | **The Brain** | Web chat with the MoE main model + speculative decoding. Measures speed (words/sec). |
| 2 | **Teach the AI** | Upload files → knowledge base (RAG). Then the "Train" button (QLoRA fine-tuning). |
| 3 | **Teach me** | Flashcards, quizzes, summaries, spaced repetition, progress dashboard |
| 4 | **Router + experts** | Auto-routing between brain, code, math, and vision (send it images) |
| 5 | **Image generation** | Make images from text, fast on the 6GB GPU |
| 6 | **Voice** | Talk to it, it talks back |
| 7 | **Video (experimental)** | Short clips from text/images |
| 8 | **Research track** | Diffusion text models, distilling our own small SmarkV models from the big ones |

## 9. Success targets (measured, not guessed)

- Chat: **≥ 20 words/sec** on the dev machine
- Switching experts: **≤ 3 sec**
- Upload a file → ask about it: **≤ 30 sec**
- Fine-tune on a small dataset: **≤ 1 hour**
- Image: **≤ 20 sec** each
- Peak RAM: **≤ 16GB**

## 10. Repo rules

- Model weights are **never committed** (too big, separate licenses); they're downloaded by the model manager into `models/` (git-ignored).
- Every model's license is shown before download.
