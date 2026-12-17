# W12: licenses of every artifact used (checked 2026-12-18)

`licenses.csv` has columns: artifact, use in paper, license, url, restriction, checked_on, plus revision_checked
and flag.

**Sources.** Licenses were read from the Hugging Face card metadata (`cardData.license` and the gated licence
text) at the pinned revision where the code pins one: Tülu 3 at b14afda6, MURI-IT at 4987fc82, GlotLID at
85cd6716. Every other artifact was read at its current main commit, which is recorded in revision_checked,
because the code does not pin it. Three further sources were used:
- the GitHub licence API, for XSTest, FLAN and Super-NaturalInstructions;
- the Gemma Terms of Use page;
- lm-evaluation-harness v0.4.12 task files, for the dataset repos the evals actually load.

MURI-IT's per-source make-up comes from datasets-server statistics (train split) for the 20 configs we sampled.

## Flags

1. **Llama-2-7b-hf, used for the RDS+ and SemDeDup embeddings: unclear.** Llama 2 licence s.1.b.v says: "You
   will not use the Llama Materials or any output or results of the Llama Materials to improve any other large
   language model (excluding Llama 2 or derivative works thereof)." Our Llama-2-based selections choose training
   data for Gemma-3-4B and Llama-3.1-8B. Whether ranking data by Llama-2 embeddings counts as using its "results
   to improve" another model is a judgement call.
2. **Tülu 3 FLAN v2 subset (974 audit-pool rows): no license stated.** The Tülu card lists none, and FLAN
   aggregates task datasets with their own licenses.
3. **Tülu 3 OpenMathInstruct-2 GSM8K subset (491 rows): not on the Tülu card's license list at b14afda6.**
   Its upstream, nvidia/OpenMathInstruct-2, is CC-BY-4.0.
4. **CulturaX, the source of part of the MURI-IT outputs in 11 of our 20 configs (all of Kyrgyz): unclear.** The
   card has no license field, and its terms sit behind an access gate we have not accepted. The gate text says
   the data is offered as is, must not be used for harmful purposes, and that users are responsible for legality.

## Not flagged, but restrictive

- **No Robots (104 audit-pool rows) is CC-BY-NC-4.0.** The Tülu card itself calls the mixture a research artifact
  with non-commercial portions.
- **MURI-IT's Wikipedia text** is CC-BY-SA-3.0 plus GFDL (share-alike). **FLORES-200 and Belebele** are
  CC-BY-SA-4.0.
- **Gemma** carries its Prohibited Use Policy, which flows down to our LoRA adapters.
- **Llama 3.1** carries its AUP, "Built with Llama" for distribution, and a requirement that distributed
  fine-tunes have names starting with "Llama".
- **Both Llama licences** have the 700M monthly-active-user clause.
- **GlotLID** is Apache-2.0 plus notices: no warranty that its training data is licensed.

**Not an issue:** the configs we sampled contain no WikiHow rows (CC-BY-NC-SA) from MURI-IT.

Other notes:
- The code's MURI id `akoksal/muri` resolves to `akoksal/muri-it-language-split`. 4987fc82 is valid there, not on
  `akoksal/muri-it`.
- The model revisions actually loaded on the server were not pinned in code.
