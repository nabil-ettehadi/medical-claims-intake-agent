# Examples

The agent's output for five claims: the files the command (`claim-intake`, or `python -m intake`) wrote for
each. A claim's folder holds `claim.json`, the claim as data with the confidence of each value and the
decision. A claim sent to a person also gets `review.md`: what to check, with a close-up of each box, or for
an 837 file the segments the problem is in. An item to check is a *reading doubt* (a value with low or
medium confidence: is this what the form says? A damaged PDF, an unrecognized form and a claim the LLM could
not read get one too), a *claim problem* (the form really says this, and it is wrong: back to the provider),
a *file problem* (an 837 file that breaks an X12 rule or holds a value the reader does not map, a secured
PDF, an image that cannot be made a PDF, or a file of any other type), or a *random audit* (an accepted
claim picked for a person to check). (The command also writes a hidden `.claim-intake` file, which lets a
later run replace the folder safely. It is left out here.)

| Claim | Input | Decision | What happened | LLM calls, cost, time |
|---|---|---|---|---|
| [claim_0005](claim_0005/claim.json) | [Digital CMS-1500](../data/pdfs/claim_0005.pdf), 1 page | Accepted | Every value confirmed by the PDF's text layer, read by code | 1, $0.061, 16 s |
| [claim_0201](claim_0201/claim.json) | [Scanned UB-04](../data/pdfs/claim_0201.pdf), 2 pages, heavy damage | Accepted | Every value confirmed by a second reading of the scan, made without seeing the first | 6, $0.378, 76 s |
| [claim_0204](claim_0204/review.md) | [Faxed UB-04](../data/pdfs/claim_0204.pdf), heavy damage | To a person | The two readings disagree on two boxes. On one, the first reading read a 6 of the insured's ID as an 8; on the other, the second reading read the K of a diagnosis code as an R | 5, $0.262, 43 s |
| [claim_0084](claim_0084/review.md) | [Digital UB-04](../data/pdfs/claim_0084.pdf) | To a person | The line charges add up to 21340.32, but the printed total is 21340.23: a claim problem, to send back to the provider | 3, $0.115, 12 s |
| [claim_0034](claim_0034/review.md) | [X12 837P file](../data/x12/claim_0034.837) | To a person | The subscriber's member ID is missing, and the line charges add up to 966.00 but the total is 1016.00 | None: code reads it, for free |

claim_0005 and claim_0201 are dev claims, run through the command with live LLM calls: the
[README](../README.md) shows that run's screen. claim_0204 and claim_0084 are held-out claims of the
[final evaluation](../results/final_eval.md), and their files come from that run's readings. claim_0034 is an
electronic claim: code reads it, so it runs for free, and you can make this example yourself:

```bash
claim-intake data/x12/claim_0034.837          # writes outputs/claims/claim_0034/
```

Like every claim in this repository, these are synthetic: there is no real patient data or protected health
information (PHI) in them ([docs/DATASET.md](../docs/DATASET.md)).
