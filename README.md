# Build Your First LLM — companion files

The current companion for *[Build Your First LLM](https://leanpub.com/FirstLLM/)* lives on [`main`](https://github.com/FirstLLM/code/tree/main). Open the notebook for your edition and chapter directly from the book. No ZIP or repository clone is required.

## Choose your notebook

Each edition has 14 notebooks named `ch05.ipynb` through `ch18.ipynb`: [English](notebooks/), [Türkçe](notebooks/tr/), [Deutsch](notebooks/de/), [Русский](notebooks/ru/), [Ελληνικά](notebooks/el/), [Español](notebooks/es/), [Português do Brasil](notebooks/pt-br/) and [Français](notebooks/fr/). The table and [Chapter 5 in Colab](https://colab.research.google.com/github/FirstLLM/code/blob/main/notebooks/ch05.ipynb) point to current English files on `main`, which can change.

**If your book specifies a release record**, verify the files before opening or uploading them. Use the exact record printed in your book. For this refresh: [es](releases/es/colab-2026-12-18/), [pt-br](releases/pt-br/colab-2026-12-18/), [fr](releases/fr/colab-2026-12-18/). Earlier records remain in each parent directory. Match the record’s revision to the copyright page. Download `companion-<language>.sha256` separately, compare its SHA-256 with the record’s `README.md`, and match its `# FirstLLM code commit:` header to the full commit in that record. Download each raw file from `https://raw.githubusercontent.com/FirstLLM/code/<commit>/<path>` using the full commit and the exact manifest path. Compare each file’s SHA-256 with its own entry (macOS: `shasum -a 256 ch05.ipynb`; Linux: `sha256sum ch05.ipynb`; PowerShell: `Get-FileHash -Algorithm SHA256 ch05.ipynb`). Stop if a record or value is missing or differs. Use **Upload** in Colab for these verified notebooks, not a `main` link.

| Chapter | Notebook |
|---|---|
| 5 | [Your First Python Program](notebooks/ch05.ipynb) |
| 6 | [NumPy & PyTorch Survival Guide](notebooks/ch06.ipynb) |
| 7 | [Preparing Your Data](notebooks/ch07.ipynb) |
| 8 | [Building the Tokenizer](notebooks/ch08.ipynb) |
| 9 | [The Embedding Layer](notebooks/ch09.ipynb) |
| 10 | [Attention Is All You Need](notebooks/ch10.ipynb) |
| 11 | [Building the Transformer](notebooks/ch11.ipynb) |
| 12 | [Training Your Model](notebooks/ch12.ipynb) |
| 13 | [Fine-Tuning Your Model](notebooks/ch13.ipynb) |
| 14 | [Prompt Engineering](notebooks/ch14.ipynb) |
| 15 | [Building Applications](notebooks/ch15.ipynb) |
| 16 | [Preparing for Production](notebooks/ch16.ipynb) |
| 17 | [Deployment Options](notebooks/ch17.ipynb) |
| 18 | [What’s Next](notebooks/ch18.ipynb) |

## Start a notebook

- **Colab:** use the chapter’s Colab link, or use **File → Open notebook → GitHub** and paste the GitHub notebook URL. Run the Setup cell first. Opening a notebook from GitHub does **not** copy its neighboring files into the runtime. Upload any additional files through **Files**; a runtime reset can discard uploads and generated files.
- **Jupyter or VS Code:** download the notebook you want from its GitHub page. Create a virtual environment with `python -m venv .venv`, activate it, and run `python -m pip install jupyter ipykernel`. Select that environment as the kernel and run the notebook’s Setup before the examples. Use an empty, writable working directory for each chapter.

**Before Run all**, choose the options at the top of the notebook. Start in an empty folder. The first run may download packages, data, tokenizers and model weights. Chapters 8 and 9 include the three records from the worked example; use your own exports only for the transfer exercise. In Chapters 12 and 13, `QUICK_RUN = True` trains on a small sample on CPU. Chapter 13 trains its own base. Expect a check of the training loop, not the scores from the full run (`QUICK_RUN = False`). Download files and save their SHA-256 values before resetting Colab. Chapter 5 needs no helper, training data or provider key. A free GPU is not guaranteed. Stop on installation errors and restart if you replaced an imported library.

## Files that cross chapter boundaries

- **7 → 8 → 9:** Set `USE_CHAPTER7_EXPORT = True` in Chapter 8 and `USE_CHAPTER8_EXPORT = True` in Chapter 9 to use your own files. Supply each SHA-256 recorded at export. Spanish Chapter 9 uses `run_exercise_8` and Brazilian Portuguese uses `run_ch08_handoff` instead. Transfer `train.jsonl`, then `chapter8_output.jsonl`, before leaving the source runtime. These are not a Chapter 12 training corpus.
- **12 → 13:** to transfer your own full TinyShakespeare run instead, set `QUICK_RUN = False` in both notebooks. Use the same edition. Transfer the file below and its original export receipt before selecting a base. Never load an untrusted checkpoint or pass quick state to a full resume.

| Edition | Chapter 13 input |
|---|---|
| English, Turkish, German, Greek | Select `USE_CHAPTER12 = True` and put `best_model.pt` in the kernel’s working directory. |
| Russian | Select `USE_CHAPTER12 = True` and transfer `best_weights.pt` to the working directory. When prompted, enter the SHA-256 printed at export. |
| Spanish, Brazilian Portuguese | Put `best_model_weights.pt` in the working directory and select `BASE_KIND = 'shakespeare'`. In Brazilian Portuguese, set `BASE_SHA256_EXPECTED` to the export hash. |
| French | Set `MAIN_BASE_PATH` to the export (default `entrainement-shakespeare/best_model_weights.pt`) and `EXPECTED_BASE_SHA256` to the export hash. |

In Spanish, Brazilian Portuguese and French, `last_model.pt` is training state, not the Chapter 13 input. For Chapter 13, let the notebook generate `faq_dataset.jsonl` in a fresh directory. The [English FAQ sample](data/faq_dataset.jsonl) is separate; don’t overwrite the generated file with it. For the Brazilian Portuguese file-input option, set `VERIFIED_FAQ_PATH` and `FAQ_SHA256_EXPECTED` using the selected file’s trusted path and hash.

## Use the helper in Chapters 14–16

No manual upload or digest entry is required. Chapters 14–15 load the helper only for selected calls. Chapter 16 verifies it for local HTTP route tests, without a key or server. The loader uses an identical local copy or fetches [the pinned helper](https://raw.githubusercontent.com/FirstLLM/code/799363b2a5af83347df2a4f137382a1c98b127c9/llm_helper.py) when absent. A SHA-256 mismatch stops execution: remove the unexpected copy and restart, never replace the trusted digest.

Before **Run all**, choose `PROVIDER` and the switches in the notebook. `TEST_CONNECTION` sends one request; `RUN_PROVIDER_DEMOS` enables the chapter’s other calls. `RUN_OLLAMA_DEMOS` is for native Ollama examples only. Keep all three off for the local exercises. A hosted Colab kernel can’t reach your computer’s `localhost`. In Chapter 14, `RUN_VOTING` is a separate five-vote option. See the notebook for request counts. The suggested hosted choice is `sophea`; the helper itself still defaults to Ollama. For local generation, start Ollama on the kernel’s machine, run `ollama pull lfm3`, and choose `PROVIDER = "ollama"`. The notebook sets `LLM_PROVIDER` before executing the verified bytes.

| `LLM_PROVIDER` | Default model | Environment variable |
|---|---|---|
| `ollama` (default) | `lfm3:latest` | No key required |
| `sophea` | `qwen4-35b-a3b:free` | `SOPHEA_API_KEY` |
| `openrouter` | `openrouter/free` | `OPENROUTER_API_KEY` |
| `openai` | `gpt-6-luna` | `OPENAI_API_KEY` |

For hosted calls, supply the chosen key through the kernel environment or grant the verified notebook access to the matching Colab Secret. Only opt-in calls read the key. Prompts, history and retrieved context are sent to the provider. Use fictitious data. Never save or print keys. Check prices, data policies and quotas before enabling live examples. See the [Sophea quickstart](https://platform.sophea.ai/docs/quickstart) and [model list](https://platform.sophea.ai/models); daily limits and availability can change. If the free model is unavailable, stop or choose local Ollama. The helper does not switch to a paid model automatically. To change providers, restart the kernel and set the new provider before loading the helper. Missing key or `401`: check the name, access and active key. `402`: stop and check the exact free ID and account status. `429`: respect `Retry-After` when present or wait for the daily UTC quota to reset. If the model is missing, stop or restart with local Ollama. Never drop `:free` or retry with a paid model.

## Verify the default paths locally

Use a new, disposable **Python 3.11+** environment with compatible wheels (tested setup: Python 3.14). No GPU, API keys, service or mounted storage required. The first run downloads public packages, model weights, tokenizers, data and the pinned helper. Allow several GB of disk space. These commands use a POSIX shell in the repository root:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install nbclient==0.11.0 nbformat==5.11.1 ipykernel==7.4.0 jupyter-client==8.10.0
python -m pip install torch==2.15.0 transformers==5.23.0 tokenizers==0.23.3 tiktoken==0.14.0 \
  sentence-transformers==6.3.0 numpy==2.3.5 tqdm==4.70.1 matplotlib==3.10.7 \
  blobfile==4.0.0 markdown-it-py==4.4.0 requests==2.34.2 fastapi==0.168.3 \
  pydantic==2.14.4 httpx==0.28.1 uvicorn==0.58.0 pytest==9.2.0
python -m pip check
proof=$(mktemp -d)
python scripts/verify_notebooks.py --report "$proof/results.tsv"
```

The runner executes all 112 notebooks, one fresh kernel and working directory at a time, sharing only download caches. It never saves outputs to the notebook. Use `--language en` and/or `--chapter 16` to narrow the selection. Supply a **new absolute path outside the repository** each time. The tab-separated report flushes after every notebook: relative path, input SHA-256, seconds, completed/total nonempty code cells, first failed cell (one-based, including Markdown), and error type. A failure or a 600-second cell timeout makes the command exit nonzero. After interruption, rerun missing cases with filters and keep results only for identical input and environment versions. This verifies default examples, not full training, live generation, deployment or Colab compatibility.

## Contributing

If you spot an issue or have an improvement, please open an issue or pull request.

## License

The companion code is provided under the [MIT License](LICENSE). The book text and PDFs are not included in that grant.
