# Ouroboros Results — 2026-01-07

**Status:** the runs below were executed on 2026-01-07 and their console output was never written
to a file. For ten months the only record was a chat transcript. This document is a faithful
transcription of that transcript, made 2026-11-27, so the finding has an address that survives a
cleared context.

**Provenance (for anyone who wants to re-verify rather than trust this file):** the primary source
is the Claude Web export, `claude-conversations.json`, conversation titled *"Coconut: reasoning in
embedding space"*, created 2026-01-07. The run output is in messages **42, 44 and 46** (0-indexed);
the analysis that followed is messages 43, 45 and 47.

Nothing in this document is reconstructed from memory. Every number and every quoted continuation
is copied from that transcript verbatim, including its own typos and truncations.

---

## 1. The finding, in the author's words

At the end of run 3, Evans wrote:

> `>>> It's bizarre, we are obviously communicating with the model, it knows what we are
> talking about, but it doesn't seem to know where in the sentence we are.`

That is the result. The injected hidden states carry **topic** and lose **syntactic position**.
The model is talking about the right thing from the wrong place in the sentence.

The assistant at the time saw the same thing independently, one turn later (message 47):

> `Yes—that's exactly the tell. Look at what it did: **"explores explores"** It stuttered.`

Two readers, ten months apart, naming the same two words. That is the finding's whole corroboration.

Run 3 shows it in two words. Control and Ouroboros continuations of the same stream:

| | continuation |
|---|---|
| **Control** (tokens re-embedded) | `on the neurobiological approach to consciousness, there is growing evidence that consciousness emerges from the complex interactions of neural networks in the brain. This article explores` |
| **Ouroboros** (hidden states injected) | `explores explores the neurobiological approach to understanding consciousness, examining how brain activity relates to conscious experience.` |

Phase 1 of that same run had generated:

```
: a neurobiological approach
The nature of consciousness is one of the most challenging and fascinating questions in science
and philosophy. While there is no consensus
```

So the phrase *"a neurobiological approach"* lived in the **first few positions** of the injected sequence, and
the Ouroboros continuation re-emitted it **mid-sentence**, doubling `explores` because it entered
the sentence part-way through one. The content crossed intact. The slot did not.

---

## 2. The three runs, verbatim

### Run 1 — message 42, non-deterministic harness

```
$ python3 test_ouroboros_http.py --url http://localhost:5001 --prompt "The nature of consciousness" --tokens 30
Connected to: Unknown model
======================================================================
OUROBOROS COHERENCE EXPERIMENT
======================================================================
Prompt: The nature of consciousness
Tokens per phase: 30
[Phase 1] Initial Generation (with hidden state extraction)
--------------------------------------------------
Generated:  and its relationship to the physical brain is one of the most enduring and complex
questions in philosophy, neuroscience, and cognitive science. This unit delves into
Captured 30 hidden states
Stored 30 hidden states, n_embd=2048
[Analysis] Hidden state statistics:
  Shape: (30, 2048)
  Mean norm: 148.6528
  Std norm: 19.1805
  Mean inter-token distance: 127.4422
[Phase 2] Control Continuation (normal token embedding lookup)
--------------------------------------------------
Continuation:  the question of whether consciousness is a byproduct of the brain (epiphenomenon)
or an integral part of the physical processes that generate it
[Phase 3] Ouroboros Continuation (hidden state injection)
--------------------------------------------------
(Injecting stored hidden states instead of token embeddings)
Continuation:  the philosophical and scientific approaches to understanding consciousness,
exploring both the materialist perspective and alternative theories that challenge the notion of
consciousness as merely an emergent property
[Comparison]
--------------------------------------------------
Control length: 145
Ouroboros length: 218
Token overlap (Jaccard): 0.132
```

### Run 2 — message 44, deterministic (seed 42, temperature 0.0)

```
======================================================================
OUROBOROS COHERENCE EXPERIMENT (DETERMINISTIC)
======================================================================
Prompt: The nature of consciousness
Tokens per phase: 30
Seed: 42
Temperature: 0.0 (greedy/deterministic)
[Phase 1] Initial Generation (with hidden state extraction)
--------------------------------------------------
Generated:  and its relationship to the brain has long been one of the most profound and
contentious issues in philosophy, neuroscience, and cognitive science. The extract from the
Captured 30 hidden states
Stored 30 hidden states, n_embd=2048
[Analysis] Hidden state statistics:
  Shape: (30, 2048)
  Mean norm: 151.3065
  Std norm: 16.2545
  Mean inter-token distance: 128.4142
[Phase 2] Control Continuation (normal token embedding lookup)
--------------------------------------------------
Continuation prompt: ...ience, and cognitive science. The extract from the Furthermore,
Continuation:  discussion highlights a critical debate: whether consciousness is an emergent
property of the brain or if it exists independently, perhaps even as a fundamental aspect of reality
[Phase 3] Ouroboros Continuation (hidden state injection)
--------------------------------------------------
(Injecting stored hidden states instead of token embeddings)
Continuation:  Inc. podcast featuring Dr. David Eagleman and Dr. Paul Churchland offers a
compelling lens through which to explore these complex questions. Let's delve
[Comparison]
--------------------------------------------------
Control length: 179 chars
Ouroboros length: 153 chars
RESULT: Outputs DIFFER
First divergence at character 1:
  Control:   ... discussion highlights a critic...
  Ouroboros: ... Inc. podcast featuring Dr. Dav...
                 ^ divergence
Control tokens: 27
Ouroboros tokens: 23
Matching prefix tokens: 0
```

### Run 3 — message 46, deterministic (seed 42, temperature 0.0)

```
======================================================================
OUROBOROS COHERENCE EXPERIMENT (DETERMINISTIC)
======================================================================
Prompt: The nature of consciousness
Tokens per phase: 30
Seed: 42
Temperature: 0.0 (greedy/deterministic)
[Phase 1] Initial Generation (with hidden state extraction)
--------------------------------------------------
Generated: : a neurobiological approach
The nature of consciousness is one of the most challenging and fascinating questions in science
and philosophy. While there is no consensus
Captured 29 hidden states
Stored 29 hidden states, n_embd=2048
[Analysis] Hidden state statistics:
  Shape: (29, 2048)
  Mean norm: 154.9872
  Std norm: 25.8018
  Mean inter-token distance: 115.8974
[Phase 2] Control Continuation (normal token embedding lookup)
--------------------------------------------------
Continuation prompt: ...cience and philosophy. While there is no consensus Furthermore,
Continuation:  on the neurobiological approach to consciousness, there is growing evidence that
consciousness emerges from the complex interactions of neural networks in the brain. This article
explores
[Phase 3] Ouroboros Continuation (hidden state injection)
--------------------------------------------------
(Injecting stored hidden states instead of token embeddings)
Continuation:  explores explores the neurobiological approach to understanding consciousness,
examining how brain activity relates to conscious experience.
The Neurobiological Approach to Consciousness
The
[Comparison]
--------------------------------------------------
Control length: 188 chars
Ouroboros length: 193 chars
RESULT: Outputs DIFFER
First divergence at character 1:
  Control:   ... on the neurobiological approac...
  Ouroboros: ... explores explores the neurobio...
                 ^ divergence
Control tokens: 26
Ouroboros tokens: 22
Matching prefix tokens: 0
```

### Summary table

| run | seed / temp | states | mean norm | inter-token distance | control chars | ourob chars | prefix match |
|---|---|---|---|---|---|---|---|
| 1 | none stated | 30 | 148.65 | 127.44 | 145 | 218 | not measured (Jaccard 0.132) |
| 2 | 42 / 0.0 | 30 | 151.31 | 128.41 | 179 | 153 | **0** |
| 3 | 42 / 0.0 | 29 | 154.99 | 115.90 | 188 | 193 | **0** |

---

## 3. What the numbers already say

**The state trajectory is nearly as long as the state.** Mean norm ~150; mean distance between
consecutive hidden states ~116–128. A one-position shift is therefore a perturbation comparable in
magnitude to the entire state itself. Topic survives that — topic is a broad region of the space
and is robust to violent jumps. Syntax does not — syntax *is* the trajectory. The measured
statistics predicted the observed failure mode before anyone noticed it.

**Zero matching prefix tokens at temperature 0.0** means the very first token's distribution
changed. The model is not indifferent to the source of its embeddings; the injection changes what
it predicts next. This is the `test_ouroboros.py` docstring's claim, measured.

---

## 4. What the transcript does **not** establish

**Run 2 and run 3 claim identical parameters and produced different Phase 1 text.**

- Run 2 Phase 1: ` and its relationship to the brain has long been one of the most profound…`
- Run 3 Phase 1: `: a neurobiological approach / The nature of consciousness is one of the most…`

Same prompt, same seed (42), same temperature (0.0), same token budget. Greedy decoding is
deterministic. **Two contradictory outputs under a determinism claim mean the harness does not
actually control the state the model starts from** — most likely KV/prefix reuse between requests,
or the seed not being applied on the hidden-state path.

That does not weaken the qualitative finding, which is visible in the text and does not depend on
the comparison at all: *"explores explores the neurobiological approach"* is content without slot,
plainly. But **it does mean the quantitative comparison — zero matching prefix tokens, characters
to first divergence — is not yet attributable**, because control and Ouroboros may not have started
from the same state.

Any re-run must establish determinism *first*: run the control continuation twice and require
byte-identical output before counting a single divergence.

---

## 5. Three defects in the current code, with addresses

### 5.1 The big-batch retry silently drops the injection — `gpttype_adapter.cpp:4564–4571`

```cpp
if(decode_status==1 && embd.size()>128) {
    printf("Couldn't find a big KV slot. Retry with smaller batch size of 128...\n");
    ...
    kcpp_embd_batch smallbatch = kcpp_embd_batch(chunk, temp_past, use_mrope, false);
```

`kcpp_embd_batch(chunk, …)` is the **token** path. When the decode cannot find a KV slot for a batch
larger than 128 tokens, the retry re-decodes the whole chunk as ordinary tokens and discards every
injected hidden state — with no warning at the injection site and no record outside a debug print.
A run that hits it completes normally and reads as *"ouroboros ≈ control"*, i.e. a false null.

Fix: refuse rather than revert (`return false` with a named reason), or re-split the batch while
carrying the hybrid embedding slice for each part.

### 5.2 `n_embd` is never checked for agreement — `gpttype_adapter.cpp:244` vs `:4506`, `:4527`

The buffer is sized once from `tok.n_embd`. The injection path strides by `llama_model_n_embd(model)`:

```cpp
memcpy(dest, inputs.ouroboros_embeddings + it->second * n_embd_model, n_embd_model * sizeof(float));
```

No equality test between the two. If they differ — different model loaded, an embedding model, an
mrope context — `it->second * n_embd_model` walks the flat buffer on the wrong stride and reads
another token's state, or runs off the end, silently.

Fix: one comparison at the top of the injection branch; mismatch is a hard error naming both values.

### 5.3 `ouroboros_positions` has two coordinate systems and one field name — `expose.h:145–147` vs `gpttype_adapter.cpp:4505`

`expose.h` documents the field as *"indices into input_ids array"*. The adapter treats it as an
absolute position: `int pos = n_past + i; pos_to_idx.find(pos)`. Both readings are plausible from
the header and only one is true.

The harness does not resolve it from data either — `test_ouroboros_http.py:264–275`:

```python
prompt_token_count = client.count_tokens(prompt)
text1_token_count = len(hidden_states)
injection_start = prompt_token_count
injection_end = injection_start + text1_token_count
```

Phase 2 re-tokenizes the concatenation `prompt + text1 + " Furthermore,"`. That count need not equal
the sum of its parts — BPE boundaries move — and run 3 already shows the drift one step early: a
30-token budget captured **29** states. **The injection positions are an arithmetic guess, not a
measurement.** That is a sufficient cause for exactly the observed symptom: right content, wrong slot.

---

## 6. The next experiment: position-matched injection

The question this decides is the one the whole project rests on:

> **Does the syntactic derailment come from the position arithmetic, or from the hidden state
> itself?**
>
> If the first — the harness is wrong and *token positions are mapped* survives untouched.
> If the second — a real asymmetry has been found: **the hidden state carries content robustly and
> syntactic role weakly**, and the second half of the thesis is falsified while the first is
> confirmed.

Nobody in the published literature has tested this. Work in this area (the Platonic Representation
Hypothesis line, and rotation-based transfer work such as *Plato's Key*, Hazy Research, 2025-11-25)
maps **between** models and never re-enters a **stream**. This experiment is only possible with an
engine that can write hidden states back into a live context, which is what this branch is.

### Procedure

1. **Tokenize once.** Build the continuation as one explicit ID array:
   `ids = tokenize(prompt) + generated_ids + tokenize(cue)`.
   Derive `injection_positions` from `len(tokenize(prompt)) + [0..len(generated_ids))` against
   **that** array. Never from `count_tokens()` sums.
2. **Prove determinism before measuring.** Run the control continuation twice from a cold context
   (fresh context per request, or explicit cache clear) and require byte-identical output. If it is
   not identical, fix that first; nothing downstream is interpretable until it is.
3. **Position sweep.** Inject at the true positions (offset 0), then deliberately at −2, −1, +1, +2.
   If the derailment is positional, coherence should degrade monotonically with |offset| and be
   absent at 0. If it persists at 0, it is not positional.
4. **Record the model.** The runs above print `Connected to: Unknown model`. Log the model filename,
   the quantization, `n_embd`, and the exact prompt ID array with every result.
5. **Report the boring number too.** Whether the outputs match or not, report it. A measured null on
   a correct instrument is worth more than either.

### What each outcome means

| result | reading |
|---|---|
| coherent at offset 0, derailed at ±1 | harness bug; §5.3 confirmed; positions are recoverable |
| derailed identically at every offset | the hidden state loses syntactic role on re-entry; the asymmetry is real |
| graceful degradation with \|offset\| | the state carries a positional *gradient* — the most interesting outcome |

---

## 7. Note on the record

This file exists because a result that lives only in a chat transcript is not a result — it is a
memory with good manners. The three console outputs above were ten months old and one context
clear away from being lost.

If the runs are repeated, append to this file rather than replacing it, and date every addition.
