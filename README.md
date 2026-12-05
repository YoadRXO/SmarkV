# SmarkV

**Teach your AI. Let it teach you. All on your own computer.**

SmarkV is a local AI app (work in progress) that:

- 🧠 **Learns from your files.** Drop them in and the AI knows them (knowledge base + one-click fine-tuning).
- 📚 **Teaches you the same material** with flashcards, quizzes, summaries and spaced repetition.
- ⚡ **Is fast and efficient on a normal laptop.** It keeps a library of expert models on disk, uses Mixture of Experts and speculative decoding, runs the CPU and GPU together, and thinks harder (using more resources) only when a task is hard.
- 🎨 **Does more than text.** Code, math, vision and image generation are planned, then voice, then video.
- 🔒 **Is private and yours.** Everything runs locally and nothing goes to the cloud. You choose the models and the rules, with no unnecessary refusals.

**Target hardware:** 16GB RAM and an NVIDIA GPU with 6GB+ VRAM (CPU-only mode is slower).

📋 See the full plan in [docs/PLAN.md](docs/PLAN.md).

> Status: **all phases built** (video experimental, research ongoing): a local AI that routes each question
> to the right expert (math/code computed in a sandbox, images understood), reads and cites your files,
> trains a personal model, teaches you with flashcards and quizzes, draws pictures, talks (Hebrew and
> English), makes short video clips, and runs its big MoE brain even on smaller machines by combining
> GPU, CPU, RAM and the SSD. See [docs/PLAN.md](docs/PLAN.md) for measurements.

## Quick start (Linux / WSL)

```bash
git clone https://github.com/YoadRXO/SmarkV.git
cd SmarkV
./install.sh
source .venv/bin/activate
smarkv setup          # checks your computer, downloads the engine + right models (verified)
smarkv bench          # finds the fastest settings for your computer (~5 min)
smarkv start          # opens the chat in your browser
```

Other commands:

```bash
smarkv kb add ~/Documents/notes  # teach it your files (PDF, Word, HTML, text, Markdown, code)
smarkv ask "what did my notes say about the launch date?"   # answers with [1] sources
smarkv kb list                  # the files it knows (smarkv kb remove <id> to forget one)
smarkv train setup              # once: installs the trainer (~7GB: PyTorch + a 4-bit base model)
smarkv train run                # makes your personal model from your files (~15-20 min, NVIDIA GPU)
smarkv ask --personal "..."     # answer with it (the web chat has a 🎓 Personal button)
smarkv learn cards <file-id>    # flashcards from a file; then: smarkv learn review
smarkv learn quiz <file-id>     # multiple-choice quiz · smarkv learn summary <file-id> · smarkv learn stats
smarkv ask "what is 17*23?"   # quick answer in the terminal (math is computed, not guessed)
smarkv ask -i photo.jpg "what's in this picture?"   # the vision expert (web: 📎 or paste an image)
smarkv image "a lighthouse on a cliff, watercolor"  # or just say "draw ..." in the chat
smarkv voice transcribe memo.wav   # speech to text (web chat: 🎤, and 🔊 to hear answers)
smarkv video "waves crashing on rocks at sunset"   # 2s clip, ~7 minutes (experimental)
smarkv research eval            # score a setup: accuracy per category + speed (research history to compare)
smarkv research hybrid          # how fast with less RAM (SSD), less GPU, or CPU only
smarkv research teach --hard --code --probe --hours 2 --train   # make the fast model smarter (verified data)
python scripts/night_train.py --hours 6.5   # a whole night: data, train, test 3x, keep only a real winner
smarkv mcp add github -e GITHUB_TOKEN=... -- npx -y @modelcontextprotocol/server-github   # the brain gets its tools
smarkv mcp test                 # start the MCP servers and list their tools (config: ~/.smarkv/mcp.json)
smarkv ask -l deep "prove that √2 is irrational"
smarkv doctor                   # what can this computer do?
smarkv models list              # models, installed or not, and if they fit
smarkv models download <id>     # download + verify one model
smarkv config set ram_limit_gb 12   # never use more than 12GB of RAM
```

Everything SmarkV stores (models, data, settings) lives in `~/.smarkv` (change it with `SMARKV_HOME`).

## License

Open source under the [Apache License 2.0](LICENSE). You can use, change and share it freely, including commercially.
Model weights downloaded by SmarkV have their own licenses, which are shown before download.
