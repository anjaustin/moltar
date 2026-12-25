# Can the connected generator sustain a conversation?

## RAW

The [training calculation](../README.md) favored the reverse message
within a proposed set. It omitted competing routes and never generated
a response. Test the complete distribution through END and then let
GEN live with its own replies. Preserve all original experiments,
checkpoints, tests and production defaults.

1. Retain the original WikiText-2 reader, training observations, validation
   prompts and one-time MEM handoffs. This validation set is familiar.
2. Independently train the same mechanism from blank on all training
   conversations of [Stanford CoQA](https://huggingface.co/datasets/stanfordnlp/coqa)
   at revision `0d9e9952f1ef6e5415492d3d84b5873259137e3c`. We inspected
   the training schema, examples and sizes. Keep validation unopened
   until training and the scoring rules are frozen. Use all 500
   validation conversations in order, with no examples removed. Never
   read a test split. Keep the source data local.

## NODES

Fit the four broad-first cuts on each entire training tape using the
[original objectives and tie rules](../../hierarchy/formation/PLAN.md).
Reconstruct the frozen WikiText case tape byte for byte. Check cuts and
counts independently. In the corpus depth-zero route only, keep the
set probability `g` intact and change the relative odds *inside* the
set. `u` is its unadjusted ticket share. Compare:

* `original`: original growing set reader, no extra draws.
* `half`: equal mixture of conditional corpus tickets and broad evidence.
* `reverse` (primary): broad share `(1 + u − g)/2`.
* `forward`: broad share `(1 + g − u)/2`, direction control.

Use a fair switch between two Bernoulli draws to implement the last two
shares. Hold outside probabilities, suffixes, copying, spelling and END
fixed at the same prefix. Record the probability of the observed word
summed over all routes. Keep the existing single private offer and
growing key/value history. No forced END, length limit, answer cleanup,
reference substitution, rescoring of generated replies or reranking.

CoQA adds a passage memory before the same GEN. Encode lowercased words
and individual punctuation with `\w+|[^\w\s]`; retain article, question
and reply roles separately. Standalone `. ? !` close evidence sentences.
Store all sentences. Each distinct question key votes once for sentences
containing it, by the difference between the bit lengths of the sentence
count and the count containing the key. Carry the prior question and
reply scores on separate paths, halving each by a right shift before
adding the current question score. Read the earliest maximum positive
sentence, or none. The GEN prefix is that sentence, a question marker,
the current question and a reply marker. After END add the reply's votes
to its private path. Training replies are external observations. Free
replies never update the corpus, the external path or any learned weight.
Clear both paths at a new story. This is a supplied attention mechanism;
the model gets no answer offsets, supporting spans, semantic labels or
question-specific rules. Training observations end at each reply.

## REFLECT

Commit checkpoints, sources, executable and scoring rules before
validation. Separate the prediction inputs from the references. Record
all free replies and seal them before scoring or supplying reference
replies for conditional losses. Follow each dataset question exactly
once per run. Subsequent questions are the recorded human questions;
the questioner does not adapt to GEN's errors.

Check disconnected WikiText against original growing outputs. Score
all four distributions, all 1,893 original free prompts with and without
the opening MEM forecast, seeds 1–4, seed 1 primary. Report full loss on
the original continuations through END, changed probabilities, exact
body continuations, completion, repetition and prompt reuse.

On CoQA compare all four versions with persistent history. For reverse,
also disconnect prior replies only (`questions`), both histories
(`reset`) and the passage as well (`bare`). Run seeds 1–4 separately.
Track which passage each version selected and whether earlier replies
changed it. Check the identical initial turn where required. Include
a training-only modal answer control. Separately score conditional
probabilities through END with previous reference replies, disclosed
as a different experiment.

## SYNTHESIZE

Primary dialogue result: count conversations that match **every** answer
under lowercasing, ASCII punctuation removal, article removal and
whitespace normalization. Report all turns, later turns, token F1,
longest uninterrupted exact run, and runs of at least three including
an answer other than yes/no/unknown. Report empty replies, role markers,
repetitions, evidence selection, and changes of annotated evidence
sentence separately. Use only the single reference per turn present
in this release; this is not the official multi-reference leaderboard.
Check the first conversation in order. No tuning on validation.

An exact conversation is a witness on that dialogue. Require every
conversation for a claim of complete reference coverage. Compare the
primary reader against original, fixed mixture and history removal before
attributing gains to the connection or memory. Exact match can miss valid
paraphrases; overlap, lower loss and isolated hits cannot certify meaning.
Reliable open conversation still requires independent human assessment
and replication on fresh interactive sessions.
