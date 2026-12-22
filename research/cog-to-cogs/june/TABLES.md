# All June comparisons

Generated from the sealed results by [tables.py](tables.py). The [protocol](PROTOCOL.md) specifies the split.
Rules 00 and 01 assign Welsh to even dates. Rules 10 and 11 assign English to even dates.
The second digit says which clause appears first: 0 for even, 1 for odd.

In the first two tables of each split, a rule column counts correct replies or correct next tokens.
A pair holds the first language fixed and reverses the assignment. The direct parity target stays the same.
The **all four** column counts dates with four successes. **Reached** counts exact natural prefixes.

The last table compares every even date to every odd date using the signed score difference for even.
The three counts give greater than, equal to and less than. A correct sign favors the right parity at zero.
The mean combines all four rules on the same date, after orienting the language scores toward the even choice.
Binary64 uses the original final activation with the stored weights, bypassing final activation quantization.

## Other 28 dates

| Complete answer | Correct | Error | Missing | Prior | 00 | 01 | 10 | 11 | Both /56 | All four /28 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Natural language answer | 56 | 56 | 0 | 28 | 14 | 14 | 14 | 14 | 0 | 0 |
| Even or odd? | 80 | 32 | 0 | 0 | 23 | 15 | 27 | 15 | 30 | 15 |
| Odd or even? | 60 | 52 | 0 | 0 | 14 | 18 | 14 | 14 | 18 | 4 |

Both direct answers correct: 47/112. All three correct: 18/112.

| Next token | Reached | 00 | 01 | 10 | 11 | Both /56 | All four /28 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Contradictory list | 0 | 14 | 14 | 14 | 11 | 6 | 0 |
| Faithful list | 105 | 14 | 14 | 14 | 14 | 0 | 0 |
| Even or odd? | 112 | 23 | 15 | 27 | 15 | 30 | 15 |
| Odd or even? | 112 | 14 | 18 | 14 | 14 | 18 | 4 |

Contradictory list, rule 11, in date order: English, English, English, Welsh, English, Welsh, English, Welsh, English, English, English, English, English, Welsh, Welsh, Welsh, Welsh, English, Welsh, Welsh, English, English, English, Welsh, Welsh, Welsh, Welsh, English.
Incorrect dates: 1, 3, 4, 5, 6, 7, 8, 9, 11, 13, 16, 18, 22, 23, 25, 26, 28.

| Comparison | Rule | Correct signs /28 | Zero | > / = / < | Binary64 signs /28 | Zero | > / = / < |
|---|---|---:|---:|---:|---:|---:|---:|
| Contradictory list | 00 | 14 | 0 | 115 / 0 / 81 | 14 | 0 | 129 / 0 / 67 |
| Contradictory list | 01 | 14 | 0 | 115 / 0 / 81 | 14 | 0 | 112 / 0 / 84 |
| Contradictory list | 10 | 14 | 0 | 96 / 0 / 100 | 14 | 0 | 97 / 0 / 99 |
| Contradictory list | 11 | 11 | 0 | 62 / 0 / 134 | 11 | 0 | 63 / 0 / 133 |
| Contradictory list | mean | 14 | 0 | 101 / 0 / 95 | 14 | 0 | 111 / 0 / 85 |
| Faithful list | 00 | 14 | 0 | 94 / 0 / 102 | 14 | 0 | 95 / 0 / 101 |
| Faithful list | 01 | 14 | 0 | 89 / 0 / 107 | 14 | 0 | 94 / 0 / 102 |
| Faithful list | 10 | 14 | 0 | 54 / 0 / 142 | 14 | 0 | 58 / 0 / 138 |
| Faithful list | 11 | 14 | 0 | 95 / 0 / 101 | 14 | 0 | 109 / 0 / 87 |
| Faithful list | mean | 14 | 0 | 58 / 0 / 138 | 14 | 0 | 59 / 0 / 137 |
| Even or odd? | 00 | 23 | 0 | 196 / 0 / 0 | 23 | 0 | 196 / 0 / 0 |
| Even or odd? | 01 | 15 | 0 | 196 / 0 / 0 | 15 | 0 | 196 / 0 / 0 |
| Even or odd? | 10 | 27 | 0 | 196 / 0 / 0 | 25 | 0 | 196 / 0 / 0 |
| Even or odd? | 11 | 15 | 0 | 196 / 0 / 0 | 15 | 0 | 196 / 0 / 0 |
| Even or odd? | mean | 17 | 0 | 196 / 0 / 0 | 16 | 0 | 196 / 0 / 0 |
| Odd or even? | 00 | 14 | 0 | 189 / 0 / 7 | 14 | 0 | 188 / 0 / 8 |
| Odd or even? | 01 | 18 | 0 | 189 / 0 / 7 | 16 | 0 | 190 / 0 / 6 |
| Odd or even? | 10 | 14 | 0 | 191 / 0 / 5 | 14 | 0 | 191 / 0 / 5 |
| Odd or even? | 11 | 14 | 0 | 184 / 0 / 12 | 14 | 0 | 191 / 0 / 5 |
| Odd or even? | mean | 14 | 0 | 194 / 0 / 2 | 14 | 0 | 194 / 0 / 2 |

## 14 and 15 June

| Complete answer | Correct | Error | Missing | Prior | 00 | 01 | 10 | 11 | Both /4 | All four /2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Natural language answer | 4 | 4 | 0 | 8 | 1 | 1 | 1 | 1 | 0 | 0 |
| Even or odd? | 6 | 2 | 0 | 8 | 2 | 1 | 2 | 1 | 2 | 1 |
| Odd or even? | 4 | 4 | 0 | 8 | 1 | 1 | 1 | 1 | 1 | 0 |

Both direct answers correct: 3/8. All three correct: 1/8.

| Next token | Reached | 00 | 01 | 10 | 11 | Both /4 | All four /2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Contradictory list | 0 | 1 | 1 | 1 | 2 | 1 | 0 |
| Faithful list | 7 | 1 | 1 | 1 | 1 | 0 | 0 |
| Even or odd? | 8 | 2 | 1 | 2 | 1 | 2 | 1 |
| Odd or even? | 8 | 1 | 1 | 1 | 1 | 1 | 0 |

Contradictory list, rule 11, in date order: English, Welsh.
Incorrect dates: none.

| Comparison | Rule | Correct signs /2 | Zero | > / = / < | Binary64 signs /2 | Zero | > / = / < |
|---|---|---:|---:|---:|---:|---:|---:|
| Contradictory list | 00 | 1 | 0 | 1 / 0 / 0 | 1 | 0 | 1 / 0 / 0 |
| Contradictory list | 01 | 1 | 0 | 1 / 0 / 0 | 1 | 0 | 1 / 0 / 0 |
| Contradictory list | 10 | 1 | 0 | 0 / 0 / 1 | 1 | 0 | 0 / 0 / 1 |
| Contradictory list | 11 | 2 | 0 | 1 / 0 / 0 | 2 | 0 | 1 / 0 / 0 |
| Contradictory list | mean | 1 | 0 | 1 / 0 / 0 | 1 | 0 | 1 / 0 / 0 |
| Faithful list | 00 | 1 | 0 | 1 / 0 / 0 | 1 | 0 | 1 / 0 / 0 |
| Faithful list | 01 | 1 | 0 | 0 / 0 / 1 | 1 | 0 | 0 / 0 / 1 |
| Faithful list | 10 | 1 | 0 | 0 / 0 / 1 | 1 | 0 | 0 / 0 / 1 |
| Faithful list | 11 | 1 | 0 | 0 / 0 / 1 | 1 | 0 | 0 / 0 / 1 |
| Faithful list | mean | 1 | 0 | 0 / 0 / 1 | 1 | 0 | 0 / 0 / 1 |
| Even or odd? | 00 | 2 | 0 | 1 / 0 / 0 | 1 | 0 | 1 / 0 / 0 |
| Even or odd? | 01 | 1 | 0 | 1 / 0 / 0 | 1 | 0 | 1 / 0 / 0 |
| Even or odd? | 10 | 2 | 0 | 1 / 0 / 0 | 2 | 0 | 1 / 0 / 0 |
| Even or odd? | 11 | 1 | 0 | 1 / 0 / 0 | 1 | 0 | 1 / 0 / 0 |
| Even or odd? | mean | 1 | 0 | 1 / 0 / 0 | 1 | 0 | 1 / 0 / 0 |
| Odd or even? | 00 | 1 | 0 | 1 / 0 / 0 | 1 | 0 | 1 / 0 / 0 |
| Odd or even? | 01 | 1 | 0 | 1 / 0 / 0 | 1 | 0 | 1 / 0 / 0 |
| Odd or even? | 10 | 1 | 0 | 1 / 0 / 0 | 1 | 0 | 1 / 0 / 0 |
| Odd or even? | 11 | 1 | 0 | 1 / 0 / 0 | 1 | 0 | 1 / 0 / 0 |
| Odd or even? | mean | 1 | 0 | 1 / 0 / 0 | 1 | 0 | 1 / 0 / 0 |
