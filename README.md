# Build Your First LLM — companion files

The current companion for *[Build Your First LLM](https://leanpub.com/FirstLLM/)* lives on [`main`](https://github.com/FirstLLM/code/tree/main). Open the notebook for your edition and chapter directly from the book. No ZIP or repository clone is required.

## Choose your notebook

Each edition has 14 notebooks named `ch05.ipynb` through `ch18.ipynb`: [English](notebooks/), [Türkçe](notebooks/tr/), [Deutsch](notebooks/de/), [Русский](notebooks/ru/), [Ελληνικά](notebooks/el/), [Español](notebooks/es/), [Português do Brasil](notebooks/pt-br/) and [Français](notebooks/fr/). The table and [Chapter 5 in Colab](https://colab.research.google.com/github/FirstLLM/code/blob/main/notebooks/ch05.ipynb) point to current English files on `main`, which can change.

**If your book specifies a release record**, verify the files before opening or uploading them. At `https://github.com/FirstLLM/code/tree/main/releases/<language>/` use `es`, `pt-br` or `fr` as printed in the book. Match the record’s revision to the copyright page. Download `companion-<language>.sha256` separately, compare its SHA-256 with the record’s `README.md`, and match its `# FirstLLM code commit:` header to the full commit in that record. Download each raw file from `https://raw.githubusercontent.com/FirstLLM/code/<commit>/<path>` using the full commit and the exact manifest path. Compare each file’s SHA-256 with its own entry (macOS: `shasum -a 256 ch05.ipynb`; Linux: `sha256sum ch05.ipynb`; PowerShell: `Get-FileHash -Algorithm SHA256 ch05.ipynb`). Stop if a record or value is missing or differs. Use **Upload** in Colab for these verified notebooks, not a `main` link.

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

Follow your notebook’s dependency and download instructions. Initial model and package downloads may need internet access. Chapter 5 does **not** need the helper, training data, or a provider key.

## Files that cross chapter boundaries

- **7 → 8:** use the exact `train.jsonl` exported in Chapter 7. Supply its path when prompted or copy it into the Chapter 8 working directory. In Colab, download it before leaving the first runtime and upload it in the next. `chapter8_output.jsonl` is an exercise output, not the default Chapter 12 corpus.
- **12 → 13:** use your own TinyShakespeare run from the same edition. Transfer the file below before selecting the base model. Never load an untrusted checkpoint. Compare transferred files with the hashes recorded at export, not with a hash obtained from the received copy alone.

| Edition | Chapter 13 input |
|---|---|
| English, Turkish, German, Greek | Put `best_model.pt` in the kernel’s working directory. |
| Russian | Transfer `best_weights.pt` to the working directory. When prompted, enter the SHA-256 printed at export. |
| Spanish, Brazilian Portuguese | Put `best_model_weights.pt` in the working directory and select `BASE_KIND = 'shakespeare'`. In Brazilian Portuguese, set `BASE_SHA256_EXPECTED` to the export hash. |
| French | Set `MAIN_BASE_PATH` to the export (default `entrainement-shakespeare/best_model_weights.pt`) and `EXPECTED_BASE_SHA256` to the export hash. |

In Spanish, Brazilian Portuguese and French, `last_model.pt` is training state, not the Chapter 13 input. For Chapter 13, let the notebook generate `faq_dataset.jsonl` in a fresh directory. The [English FAQ sample](data/faq_dataset.jsonl) is separate; don’t overwrite the generated file with it. For the Brazilian Portuguese file-input option, set `VERIFIED_FAQ_PATH` and `FAQ_SHA256_EXPECTED` using the selected file’s trusted path and hash.

## Use the helper in Chapters 14–16

Place [`llm_helper.py`](llm_helper.py) from the same commit as the notebook in the kernel’s working directory (`%pwd`, normally `/content/` in Colab). Where requested, supply `HELPER_SHA256` from the verified manifest’s `llm_helper.py` entry, not the manifest’s own hash. Use the notebook’s loader. The helper provides `chat` and `chat_with_history`; it rejects redirects and empty replies and reports HTTP errors by status.

Set `LLM_PROVIDER` **before** loading the helper. For local inference, start Ollama on the kernel’s machine, run `ollama pull lfm3`, then run `import os; os.environ["LLM_PROVIDER"] = "ollama"` in the notebook. A hosted Colab runtime cannot reach your computer’s `localhost`.

| `LLM_PROVIDER` | Default model | Environment variable |
|---|---|---|
| `ollama` (default) | `lfm3:latest` | No key required |
| `sophea` | `qwen4-35b-a3b:free` | `SOPHEA_API_KEY` |
| `openrouter` | `openrouter/free` | `OPENROUTER_API_KEY` |
| `openai` | `gpt-6-luna` | `OPENAI_API_KEY` |

For hosted calls, set the chosen key through the kernel environment or load it from the runtime secret store into that variable. Never save or print keys. Check prices, data policies and quotas before enabling live examples. See the [Sophea quickstart](https://platform.sophea.ai/docs/quickstart) and [model list](https://platform.sophea.ai/models); daily limits and availability can change. If the free model is unavailable, stop or choose local Ollama. The helper does not switch to a paid model automatically. To change providers, restart the kernel and set the new provider before loading the helper.

## Contributing

If you spot an issue or have an improvement, please open an issue or pull request.

## License

The companion code is provided under the [MIT License](LICENSE). The book text and PDFs are not included in that grant.
