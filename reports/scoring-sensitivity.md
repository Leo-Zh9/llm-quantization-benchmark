# Scoring sensitivity

The six task scores measure performance under a fixed request and scoring protocol. They are not interchangeable with scores from different parsers, even if the underlying tasks are identical.

I checked 36 archived serial configurations across five checkpoints, covering 8,496 math, tool and long-context responses. This is a post-hoc diagnostic; the published scores are unchanged.

| Alternative | Records | Lost passes | Gained passes |
|---|---:|---:|---:|
| Math: explicit missing-number fallback | 4,071 | 0 | 0 |
| Long context: exact code after trimming | 1,296 | 71 | 0 |
| Tools: literal case-insensitive strings | 2,880 | 53 | 0 |

The remaining 249 math records contain a potentially truncated response. Two Qwen 2B UD-IQ2_XXS records change from pass to fail when the original scorer is run on the archived suffix alone. The original scorer saw the full response, so the archived suffix cannot settle those cases. Tool scoring uses the saved structured arguments independently of the response text.

## Retrieval versus answer format

The existing criterion checks whether the target code occurs in the answer; the request also asks for the code alone. Exact matching exposes a different failure at very low precision.

| Checkpoint | Quant | Existing passes / 36 | Exact passes / 36 |
|---|---|---:|---:|
| Qwen3.5 2B | UD-IQ2_M | 32 | 17 |
| Qwen3.5 2B | UD-IQ2_XXS | 21 | 10 |
| Qwen3.5 2B | UD-IQ3_XXS | 36 | 35 |
| Qwen3.5 2B | UD-Q2_K_XL | 36 | 0 |
| Qwen3.5 4B | UD-IQ2_XXS | 36 | 28 |

All other configurations keep their original retrieval scores. None of the 71 extra failures contains a second planted code; these answers contain the target plus additional text rather than returning only the requested value. Twenty-two hit the completion-length limit. An application expecting a six-digit field will be less tolerant than the original substring scorer. This does not show that those models failed to retrieve the target.

## Tool arguments and math

Literal tool matching changes only two items, involving mathematical expressions such as `x**3` versus `x^3`. These notations can mean the same mathematical operation but are not identical Python syntax. The original matcher normalizes punctuation; literal matching is not necessarily a better semantic test. It also changes some quant-reference differences. Native tool execution is outside the scope of this benchmark.

The math scorer's fallback from the parsed final answer to the full response uses a truth-value check. A parsed zero is therefore treated as missing. The explicit-`None` alternative changes no scores among the 4,071 records with complete text; the 249 potentially truncated records are excluded from that claim.

## Archive limitation

Earlier runners saved only the last 1,500 characters of the normalized response after scoring. In the 18,576 serial outcomes, 2,951 rows have exactly this length, including 383 coding, 249 math, 924 reasoning, 106 tools and 1,289 instruction-following rows. These may omit the beginning of the response. The existing item pass/fail counts remain the recorded outcomes; they cannot all be independently regraded from the text archive.

Future runs save the entire normalized response passed to the scorer and its character count. This changes archive completeness only, not model requests, decoding, task inputs, scoring or recorded pass/fail. Earlier archives are not rewritten. The stored text is still normalized by the original client (including removal of complete thinking blocks); it is not the full raw HTTP response.

Reproduce the three alternative-score checks without running generated code:

```sh
python -m qrc.score_sensitivity results gemma-4-e2b-it llama-3.2-3b-instruct ministral-3-3b-instruct-2512 qwen3.5-2b qwen3.5-4b-serial
```

The comparison uses the frozen scorer, exact saved item IDs and only the available response data. It does not replace the original evaluation.
