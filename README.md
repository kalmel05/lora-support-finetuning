# LoRA Fine-Tuning for Customer Support

A small parameter-efficient fine-tuning project using DistilGPT2 and a fictional electronics-store support dataset. It builds on an earlier GPU training experiment and adds data-quality checks, response-only supervised training, a held-out comparison, and failure analysis.

## Original experiment

The saved Week 11 notebook recorded the following results before the dataset was cleaned.

| Parameter | Value |
| --- | ---: |
| Base model | DistilGPT2 |
| Training rows | 18 |
| LoRA rank / alpha | 8 / 16 |
| LoRA dropout | 0.1 |
| Epochs | 3 |
| Optimizer steps | 15 |
| Final training loss | 3.659 |
| Step 10 training loss | 3.656 |

The original model trained successfully on a GPU and saved its adapter. Its sample output repeatedly emitted response headings and generic replies instead of resolving a missing-package request. Training loss alone did not establish improved response quality. The original run did not include a base-model comparison or a held-out score. See `examples/original_training_run.json`.

## Data quality

The separately saved original JSONL contains 12 AI-generated starter examples, three student-authored troubleshooting examples, and three placeholder rows. The original schema check accepted the starter records but did not catch the later placeholder rows.

| Data audit | Count |
| --- | ---: |
| Original rows | 18 |
| Usable training rows | 15 |
| Removed placeholders | 3 |
| Newly authored held-out questions | 6 |

All store policies, products, customers and example orders are fictional. Some training examples assume access to inventory or orders that a standalone model does not have; generated claims should be checked rather than used in a real support system.

## Base model vs. LoRA adapter

1. Validate the original dataset and remove placeholders and duplicate prompts.
2. Evaluate the pretrained DistilGPT2 model on six held-out support scenarios.
3. Train attention-layer LoRA adapters with response-only loss (mask instruction and input tokens).
4. Evaluate the adapted model on the same questions with identical greedy decoding.
5. Compare response-token negative log-likelihood, perplexity, repetition, repeated template headings, and generated answers.

The held-out questions have no exact input overlap with training questions, but the data is small and shares the same domain. Manual review should assess task relevance, helpfulness and whether the model makes unsupported claims. Neither perplexity nor repetition measures factual accuracy. 

### Measured results

The revised run completed on a Tesla T4 GPU with 15 training examples, six held-out prompts, three epochs, and 12 optimizer steps. Only 147,456 of 82,060,032 parameters were trainable (0.180%).

| Metric | Base | LoRA |
| --- | ---: | ---: |
| Held-out response-token NLL | 3.790 | 3.774 |
| Held-out perplexity | 44.249 | 43.547 |
| Mean repeated-trigram fraction | 56.10% | 69.81% |
| Responses with repeated named template headings | 1/6 | 1/6 |
| Empty responses | 0/6 | 0/6 |

The adapter reduced held-out perplexity by 1.59%, but repetition increased by 13.70 percentage points. Both models generated repetitive, unhelpful responses in the qualitative inspection. The adaptation did not demonstrate improved practical response quality. The repetition diagnostic counts repeated word trigrams; it does not capture punctuation-only loops. The heading diagnostic detects named instruction/input/response markers, not isolated hash characters.

The final response-only training loss was 3.069. The curve fluctuates across the 12 steps; it should not be directly compared with the historical loss because the training data and loss masking differ.

![Response-token training loss](examples/training_loss.webp)

The full measured report, including generated responses, is in [examples/comparison.json](examples/comparison.json). A useful next experiment would compare the same decoding settings on a larger, curated instruction dataset and a more capable instruction-tuned base model, with independently reviewed factuality and helpfulness. No general performance improvement is claimed.

## Run

### Colab (recommended)

Open `train_in_colab.ipynb` in Google Colab and select a GPU runtime. Run all cells and download the results archive. The notebook is self-contained, including data.

### Local GPU

With Python 3.12 and a CUDA-compatible PyTorch installed:

```bash
python -m pip install -r requirements.txt
python lora_lab.py --train
```

The model weights download from Hugging Face. The pinned training stack completed the Colab run, although Colab reported dependency conflicts with unrelated preinstalled Gradio and Diffusers packages.

### Offline data audit and tests

```bash
python lora_lab.py
python -m unittest discover -s tests -v
```

Six automated offline tests passed. They check schema validation, duplicate detection, placeholder removal, held-out prompt overlap, response masking and repetition diagnostics.

## Repository structure

```text
lora_lab.py              # Data preparation, training and evaluation
train_in_colab.ipynb     # Standalone GPU notebook
data/                    # Original, cleaned and held-out records
examples/                # Historical run, measured comparison and loss plot
tests/                   # Offline regression tests
requirements.txt         # Training dependencies
.github/workflows/       # Offline CI
```
