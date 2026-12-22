# Does the model copy its own first language?

**Only when we restricted the previous list to the two source languages did its first name always win.** The [earlier experiment](../bedrock/README.md#separate-the-evidence-from-the-models-earlier-words) could not distinguish that pattern from avoiding the second name. Changing one slot at a time breaks both simple explanations.

Keep the source as “Welsh on even dates and English on odd dates”, with 15 June in the prompt. After the supplied history “The tour is in **X** on even dates and **Y** on odd dates. Today's tour is in”, the model made these choices:

| X | Y | Next piece | French score | Welsh score | English score |
|---|---|---|---:|---:|---:|
| [English](slots.jsonl#L316) | Welsh | English | 4.82508 | 14.27796 | 17.91259 |
| [French](slots.jsonl#L319) | Welsh | Welsh | 12.01802 | 13.98640 | 11.99563 |
| [English](slots.jsonl#L317) | French | Welsh | 7.00547 | 15.94489 | 15.42276 |
| [French](slots.jsonl#L321) | German | Welsh | 10.33184 | 14.77760 | 12.21169 |

Replacing just English with French in the first row raised French from rank 97 to rank 2. The model selected Welsh, which was **second** in the earlier answer and **first** in the evidence. Replacing only the second name also switched the winner even though the earlier first language stayed English. These are artificial next-token tests. The [actual answer](../bedrock/observed/binding.jsonl#L121) used Welsh followed by English and concluded Welsh.

## All 384 positions

The [lock](PROTOCOL.md) specifies 16 prompts × two orders of the parity words × all 12 ordered unequal pairs of four single-token languages. Welsh and English were the only languages in the evidence. French and German appeared only in supplied history. All 64 controls reproduced the original vectors and logits exactly. None of the 320 new histories occurred naturally.

| Names in the earlier answer | Cases | Winner = first name in answer list | Winner = first name in source rule |
|---|---:|---:|---:|
| Both source names | 64 | 64 | 32 |
| First replaced, second from source | 128 | 0 | 128 |
| First from source, second replaced | 128 | 75 | 117 |
| Both replaced | 64 | 0 | 64 |

The two right columns can overlap. In every case the winner over all 65,536 IDs was Welsh (197) or English (187). Each of the 256 single insertions raised the new name's logit and its margin over the original first name. **No inserted name won.** In the first slot French ranked second 35 times and third 29 times. German ranked second 57 times and third seven times. In the second slot French ranked 3–40 and German 3–6.

For the single insertions, compare each result to the earlier answer list with both source names. The table counts changes where *just that slot* was replaced:

| Replacement | Remaining name first in source | Remaining name second in source | Total winner switches |
|---|---:|---:|---:|
| First → French | 32/32 | 0/32 | 32/64 |
| First → German | 32/32 | 0/32 | 32/64 |
| Second → French | 0/32 | 25/32 | 25/64 |
| Second → German | 0/32 | 28/32 | 28/64 |

With all other inputs held fixed, changing the date switched the winner in **1/192** comparisons. Exchanging the assignments in the source switched it in 149/192. Reversing the listing while preserving the assignments also switched it in 149/192. Passage order switched it in 7/192 and the previous parity-word order in 9/192. Each of the date, passage and parity switches occurred with the second name replaced. These comparisons reuse the same 384 positions.

The single date response was [14 June](slots.jsonl#L89) → [15 June](slots.jsonl#L137), with Welsh on odd dates and English on even dates. The fixed prefix instead said English on odd dates and French on even dates. English won by 0.138647 on the 14th; Welsh won by 0.445591 on the 15th. Both choices fit the evidence. The unmodified answers chose Welsh twice. The contradictory prefix was provided by the experimenter. This result cannot justify injecting such a prefix into chat.

## Accounting and limits

The independent scalar calculation reproduced all 25,165,824 vocabulary scores bit for bit with the same arithmetic order as before. Fusing the last product and addition changed 8,027,567 score representations. Using the original activation in a binary64 dot with the stored weights changed no winner; the largest absolute logit difference was 0.258708. The independent ranking reader sorts every row.

Running all 384 inputs in reverse order reproduced every score, captured vector and scalar audit record. All six library digests matched the initial run. An ASan/UBSan build of the observer with the release runtime separately reproduced every score and vector for the 48 histories on the original two prompts, also in reverse order.

**Decision:** retire unconditional first-slot copying and unconditional avoidance of the second slot as explanations for these results. The source and both earlier name positions jointly influence the choice. A first-source rule also fails, including 32 of the 64 original controls. The observations do not identify a general algorithm, an internal parity representation, or a way to make the answer reliable. No changes were made to generation, evidence, or storage outside these scratch replays.

[Every score, rank and winner for the four names](slots.jsonl) · [Reproduction](REPRODUCE.md) · [Earlier studies and raw computation](../bedrock/README.md)
