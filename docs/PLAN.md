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
| **Mixture of Experts (MoE)** | Main brain is big (~30B params), but only ~3B work per word. Experts stay in RAM, shared layers on GPU (placement decided automatically by llama.cpp `--fit`). | Phase 1 ✅ |
| **Speculative decoding** | Tiny model drafts 5–10 words, big model checks them in one pass. Same quality, faster. Also **n-gram speculation** (reuses repeated text, needs no extra model). The benchmark picks whichever is fastest on your machine. | Phase 1 ✅ |
| **Diffusion text models** | Writes the whole answer at once, then refines it. Can be 5–10× faster. | Phase 8 (research, added when good open models exist) |

Specific model names are **chosen by benchmark at build time** (the field changes monthly). Every expert is swappable.

## 5. Adaptive compute engine ("think harder when it's hard")

**Core rule: easy tasks use almost nothing. Hard tasks get more thinking, RAM, GPU and CPU, and give them back when they're done.**

### Effort levels (picked automatically, or by you with a slider)

| Level | Example | What runs | Idle → peak RAM |
|---|---|---|---|
| ⚡ **Instant** | "hi", "translate this word" | Tiny model only, no thinking | ~1–2GB |
| 🟢 **Normal** | Explain, summarize, short code | Main MoE brain + speculative decoding, answers without thinking | ~8–12GB |
| 🔵 **Deep** | Hard math, big code, multi-step problems | Brain in thinking mode, up to 16k tokens (Phase 4 adds tools: it runs code/calculator to check itself) | up to ~16GB |
| 🔴 **Max** | "Solve this, take your time" | Deep + several attempts in parallel + self-check, best answer wins | up to the limit you set |

- A **difficulty detector** (part of the router) estimates how hard the request is in a few milliseconds and picks the level.
- *(Phase 4)* If the model notices mid-answer that it's harder than expected, it **escalates** to the next level.
- *(Phase 4)* Hard math/code answers are **checked by actually running them** (Python, calculator), not just "thought about". That's smarter and cheaper than thinking longer.

### Resource governor (keeps everything lean)

- Watches free RAM, VRAM, CPU and temperature **live**.
- Gives resources to the current task, **frees them right after** (unloads idle models, shrinks caches).
- Never goes over the limit you set (default: 16GB RAM), so the computer never freezes.
- Keeps the most-used models "warm" so they start instantly.

### CPU + GPU working together (both at full speed, never waiting for each other)

| Job | Runs on | Why |
|---|---|---|
| Shared layers + attention of the brain | **GPU** | The heaviest math, GPU is fastest at it |
| MoE experts (the big part) | **CPU + RAM** | Only ~3B active per word, the CPU handles it well with all 12 threads |
| Draft model (speculative decoding) | **CPU** (in parallel) | Guesses next words while the GPU verifies the previous ones |
| Router, difficulty detector, file search (RAG), embeddings | **CPU** (in parallel) | Small jobs, keep the GPU free |
| Image generation, training | **GPU** | Pure GPU work |

The engine **benchmarks your machine on first run** and picks the best split automatically (how many layers on GPU, how many CPU threads, etc.).

### Efficiency tricks on every calculation

- **4-bit weights** (quantization): ~4× less RAM/VRAM, almost the same quality.
- **Compressed memory of the conversation** (8-bit KV cache): long chats use ~half the RAM.
- **Flash attention**: faster and lighter math for long texts.
- **Prompt caching**: what was already read (system prompt, your files) is never processed twice.
- **Memory-mapped models**: models open from disk instantly; only the needed parts go into RAM.
- **Mixture of Experts**: only ~10% of the brain works per word.
- **Speculative decoding**: several words per pass.
- Later: **early exit** (easy words skip the last layers) and **diffusion text** (whole answer at once).

> Honest note: "thinking more" makes answers **smarter but takes longer**. The engine keeps **words/sec high** at every level; deeper levels just write more internal thoughts first. Easy questions stay instant.

## 5b. Freedom and control (no unnecessary refusals)

SmarkV is **your** AI on **your** computer, so **you** are in control:

- **No extra filter layer** from SmarkV on text. The model answers directly, without lectures or "I can't help with that" for normal requests.
- **You choose the models.** The model manager can load any compatible open model (GGUF / safetensors), including community **"less-restricted" variants** that refuse much less.
- **You write the system prompt** (the AI's personality and rules). Defaults are neutral, not preachy.
- **Fine-tuning** lets you shape behavior further on your own data.
- When picking default models, we test both **smartness** and **refusal rate**. Note: some "uncensored" variants lose a bit of intelligence, so we measure and pick the best balance.

**Hard limits that are always on** (non-negotiable, legal requirement for a public project):
- Image and video generation will **never** produce sexual content involving minors, and blocks sexual deepfakes of real people. These checks are built into the image/video pipeline and are not configurable.

## 6. "Teach the AI" — two ways, used together

| Way | Good for | How |
|---|---|---|
| **Knowledge base (RAG)** | **Facts** from your files — instant, no training | Files → chunks → search index; the AI looks things up before answering |
| **Fine-tuning (QLoRA)** | **Style, format, skills** (how to answer, your domain's language) | One "Train" button; trains a small adapter on the 6GB GPU (~4–8B base model) |

Important: fine-tuning is bad at memorizing facts and RAG is great at it, so SmarkV uses both automatically.

The training pipeline: your files → clean → auto-generate Q&A training examples (using the main brain) → you review/approve (optional) → train → test → done.

## 7. "Teach me" — the learning tool

- Drop in files → auto-generated **summaries, flashcards, quizzes** (multiple choice + open).
- **Spaced repetition** (FSRS algorithm): hard cards come back sooner.
- Progress dashboard: what you know, what you're weak on.
- "Explain it to me" mode: chat with your material and the AI quizzes you back.
- Shared data with the AI side: one upload feeds both.

## 8. Tech stack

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

## 9. Phases

Each phase ends with something you can actually use.

| # | Phase | You get |
|---|---|---|
| 0 ✅ | **Foundation** | Repo structure, installer, hardware detector + profiles, RAM/VRAM fit planner, model manager (download / SHA-256 verify / remove), CLI, tests + CI. Loading models into memory comes with the engine in Phase 1. |
| 1 ✅ | **The Brain + Engine** | Prebuilt llama.cpp engine (pinned, verified, no compiling). Web chat (Hebrew/RTL aware) with live RAM/GPU/CPU meters. Effort levels Instant → Max with auto difficulty detection; Max = 2 parallel thinking attempts + judged final answer. Resource governor (one heavy model at a time, RAM check before loading, idle unload). Speculative decoding (draft model or n-gram). Auto-benchmark that saves the fastest settings. `smarkv start / ask / bench`. |
| 2 ✅ | **Teach the AI** | Upload files → knowledge base (RAG): PDF/Word/HTML/text/code, multilingual embeddings (GPU while indexing, CPU while chatting), hybrid meaning + keyword search in one SQLite file, answers cite [1] sources (55-page PDF indexed in 6s, upload → answer ≈10s). "Train" button: the brain writes Q&A examples from your files (half of them framed with their passage, so the model learns to cite) → QLoRA on Qwen3-4B-Instruct (3.3GB VRAM, ~5 min for ~115 examples) → GGUF LoRA on the installed fast model. Measured: error on unseen questions 3.13 → 0.94; it learns the domain's terms and style, but like any fine-tune it can state wrong facts confidently, so it keeps searching your files for facts. |
| 3 ✅ | **Teach me** | Flashcards (the brain writes them from your files, ~25s per passage) with spaced repetition (SM-2 variant, Again/Hard/Good/Easy), multiple-choice quizzes (validated, answers shuffled, graded with explanations), study summaries (map-reduce, cached per file version), progress dashboard (due today, streak, 30-day retention, 7-day forecast, mastery per file). CLI `smarkv learn ...` and a Learn view in the web app. |
| 4 ✅ | **Router + experts** | Router (vision / math / code / general, microseconds, English + Hebrew). Math and code: the brain calls a `run_python` tool; code runs sandboxed (no network namespace, CPU/memory/file limits, audit hook blocking writes outside a temp folder, processes and native code; a final expression prints like the Python prompt). Vision: Qwen3-VL-4B + projector via llama.cpp (2.5s per image answer); images by 📎, paste or `ask -i`. Escalation: in auto mode the fast model can answer `[ESCALATE]` and the thinking brain takes over. Measured: sum of primes < 100k computed correctly in 42s; "is 2^61−1 prime" right only after auto-printing (the model forgot print() and guessed). |
| 5 ✅ | **Image generation** | SDXL-Lightning (4 steps) + fp16-fixed VAE through diffusers in the GPU environment's long-lived media worker (CPU offload + tiled VAE for 6GB). Measured: 8.6–21s per 1024px image once loaded (first ~30s more to load). "draw …" / "צייר …" in the chat (non-English prompts translated by the brain), `smarkv image`, gallery in ~/.smarkv/images. The governor keeps one heavy GPU user at a time (chat model or media worker). |
| 6 ✅ | **Voice** | Speech to text: Whisper large-v3-turbo (MIT) in a voice worker on the GPU (1.3s per 5s of speech; the CPU took 12.8s). It shares the GPU with the fast model (Whisper first, then llama.cpp fits the rest: 59 tok/s, ~0.7–1s per spoken turn); the brain makes way for it. Text to speech: Piper on the CPU (~25× real time): English LJSpeech (public domain) and Hebrew SASPEECH (non-commercial dataset terms, shown before download). Web: 🎤 records → 16kHz WAV in the browser → transcribed and sent; 🔊 reads answers. Round trip Hebrew/English TTS→STT: word for word. |
| 7 ✅ (experimental) | **Video** | Wan 2.1 T2V 1.3B (Apache-2.0) at 832×480, 16 fps, 1–5s. The 5.7B-parameter UMT5 text encoder comes as a 4.1GB GGUF and runs on the CPU once per prompt; transformer and VAE take turns on the GPU; tiled VAE decode (full-frame decode ran out of GPU memory, reported by WSL as "device not ready"). Measured: ~18s per denoising step for a 2s clip → ~7 min per clip at 20 steps, plus ~3 min first load. "make a video of …" in the chat (progress shown), `smarkv video`. |
| 8 🔬 | **Research track** | Measuring before claiming: `smarkv research eval` (27 checkable questions: math, facts, reasoning, Hebrew, code run in the sandbox; history to compare setups). Baselines: fast model 93% at 1.6s/question, brain 96% at 7.3s. Hybrid SSD/RAM/CPU/GPU (`smarkv research hybrid`, RAM capped with cgroups, model evicted from cache first): the MoE brain still runs when RAM is short by streaming experts from the SSD (5.8 words/s with 10GB, 2.7 with 6GB, 1.5 with 4GB) - the fit planner now says "from SSD" instead of "won't fit", and such machines use the fast model for everyday answers and the brain for Deep/Max. All experts on the CPU uses 3.3GB VRAM instead of 5.8GB for ~10% less speed - the governor does this automatically so the brain and Whisper share the GPU. Distillation (`smarkv research distill`): the brain wrote and answered 54 questions (10 topics, EN/HE), the fast model was fine-tuned on them (2 min): benchmark 93% → 96% (fixed its 347×29 error; still wrong on one Hebrew item) at 1.45s/question, but 58 → 45 words/s because the adapter is applied at run time. One question of 27 is not a significant difference: more data and a bigger benchmark are the next step. Diffusion text models: watched, not built - the pinned llama.cpp release has no diffusion runner and the open ones (LLaDA 8B, Dream 7B) don't fit 6GB. |

### Hybrid compute: measured on the dev machine (RTX 4050 6GB, 12 threads, NVMe SSD, Qwen3-30B-A3B Q4_K_M)

| Setup | Words/sec | VRAM | Notes |
|---|---|---|---|
| GPU + RAM, tuned (40 of 48 layers' experts on CPU) | 20–23 | 5.8GB | default after `smarkv bench` |
| All experts on CPU, attention on GPU | 16–20 | 3.3GB | used automatically next to Whisper |
| CPU only | 7.9 | 0 | |
| GPU + 10GB RAM, rest from SSD | 5.8 | 5.8GB | 12GB read from the SSD per 128 words |
| GPU + 6GB RAM, rest from SSD | 2.7 | 5.8GB | |
| GPU + 4GB RAM, rest from SSD | 1.5 | 5.8GB | below 4GB SmarkV refuses |

## 10. Success targets (measured, not guessed)

- Chat: **≥ 20 words/sec** on the dev machine
- Switching experts: **≤ 3 sec**
- Upload a file → ask about it: **≤ 30 sec**
- Fine-tune on a small dataset: **≤ 1 hour**
- Image: **≤ 20 sec** each
- Peak RAM: **≤ 16GB** (Max level), idle RAM: **≤ 2GB**
- Instant-level reply: **starts in < 0.5 sec**
- CPU and GPU both busy during generation (no side waiting idle)

## 11. Repo rules

- Model weights are **never committed** (too big, separate licenses); they're downloaded by the model manager into `models/` (git-ignored).
- Every model's license is shown before download.
