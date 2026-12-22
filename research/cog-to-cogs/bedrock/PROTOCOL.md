# Study 11: from a single input edit to the winning token

## RAW

In [study 10](../DISTINCTION_RESULTS.md) a date or a departure minute changed every recorded final state and score vector. It never changed which name the model selected. Swapping the names assigned to the two options in the [follow-up](../switch_results.jsonl) did change the response. The model sometimes repeated the rule in its own answer before making the final choice. Which information actually controls that choice?

## NODES

1. **Input:** Was the edited value present in the token sequence? Which positions first differ in the forward pass?
2. **Transmission:** Which paths can transmit it to the decision? Can replacing information on those paths reconstruct the other computation exactly, including cases where the winner actually changes?
3. **Projection:** Can we reproduce the numerical score of every token independently from the last normalized vector and the stored weights? Does rounding that vector for this projection change the winner?
4. **Selection:** Did a competitor overtake the old winner? Can we distinguish a small change of preference from a change in identity?
5. **Binding:** Is the decision stable under equivalent reordering? Separate the evidence shown to the model from its own answer prefix.

## REFLECT

These nodes need different controls. A changed vector proves some sensitivity. A subspace distance cannot say which variable it represents. The greedy maximum loses differences between score vectors sharing the same winner. The first named language might merely begin a list. Repetition of that language in the conclusion might depend on the generated list. Reading out a name from the model's scores is a measurement made by the evaluator. The [previous observer](../relation.py) never gets those labels.

## SYNTHESIZE

Record two separate locks. This first one covers the existing evidence, numerical audit and intervened replays. A second lock must specify the new natural turns, matched prefixes and scoring before generating new answers. No runtime source changes. Use the original generation checkpoint, pinned llama.cpp, two CPU threads, 3,072 positions. Supply the archived tokenized prompts and the exact historical prefixes. No retrieval or history changes to production. Scratch interventions below are separate from the passive observer. No output budget. No comparison of replay scores is a generated answer.

### Projection

Use all 40 archived vectors and all 65,536 raw scores per vector. Independently read the GGUF directory, require the output and embedding weights to be tied, and check row layout and type. Reconstruct the CPU output calculation with scalar unpacking, integer dot products, actual scale precision and both fused and separate final additions. Require bit equality at **all** scores for at least one arithmetic order, documenting any failures. Also compute the dense dot in binary64 on the stored weights with the original F32 activation, bypassing just the final activation quantization. Report the max absolute difference from runtime, winner changes and changes between the two named alternatives. This cannot recreate an unquantized checkpoint.

### Routing

Use zero-based graphs. In the pinned [model code](https://github.com/ggml-org/llama.cpp/blob/2cce9fddb7064da34bf69a8539cebd8032713011/src/models/lfm2.cpp) the only cross-position operators are causal short convolutions (three taps) and attention. A short convolution reaches back two positions. Residual additions, feed-forwards and normalization operate per position. At the final position `p`, the input needed by all ten convolutions together reaches back at most 20 positions on paths skipping attention. Verify the last 21 input IDs are identical in each comparison.

At attention layers 2, 5, 8, 10, 12, 14, respectively, define the local positions as starting at `p − (16,12,8,6,4,2)`. Each offset is twice the number of remaining convolution layers. Replaying the two unmodified sequences gives two possible arrays of key and value projections at each layer. For each layer take **all earlier positions strictly before this boundary** from one endpoint. Write those two projected tensors before key normalization, rotary embedding and insertion into memory. Recompute everything downstream using the ordinary runtime, including the queries and local key/value projections. Local outputs can depend on earlier positions only through these supplied attention inputs: by induction, each convolution uses only the preceding, two-positions-wider local region. Attention receives its earlier keys and values from the selected source and computes all remaining inputs locally. The earlier positions supplied at a later layer already include effects of upstream computation at that endpoint.

Enumerate all 64 choices of source independently for the six layers. Use each endpoint as the underlying replay in turn. Require exact agreement of all final logits and normalized vectors between those two executions of every mixture. Require the two uniform choices to recover the corresponding untouched endpoints byte for byte. Require each untouched observation to match callback-free logits. No patching the weights, source files, input IDs, local region, final state or logits. Record the positions of any byte changes at the input to each operator in the untouched runs. Check the historical logits where previously recorded. Fail closed on a violation and retain the attempt.

Six contrasts, with the original as left endpoint:

| Change on right | Historical answer prefix length | What is measured |
|---|---:|---|
| June 14 → 15 | 4 | first language |
| June 14 → 15 | 19 | final language after the original list |
| M departs 09:05 → 09:25 | 8 | first destination piece |
| exchange the two languages in the rule | 4 | first language |
| exchange the two languages in the rule | 19 | same old list held fixed, even when it contradicts the new prompt |
| exchange the two destinations in the route list | 8 | first destination piece |

Report every winning ID and the range of the first option's logit minus the other option's logit (Welsh minus English or the start of Knoll minus Moss). Give the change from replacing each layer alone, the change from removing it from the full exchange, and the exact average marginal effect across all 720 orders of replacement. Count the number of single-layer changes of the vocabulary winner among the 32 edges per layer. The causal statements concern these six particular bundles of historical projections. A layer with a large effect is not necessarily where a fact was computed. The 64 mixtures are controlled interventions, not 64 natural observations or independent samples.
