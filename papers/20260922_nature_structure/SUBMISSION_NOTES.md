# Submission preparation and evidence boundaries

## What is complete

The scientific prose covers the question, completed designs, results, interpretation, limitations,
reproducible methods, availability statements and figure legends. Source-derived tables and figures
cover all nine students and all four new diffusion recipe pairs, including unfavourable or unresolved
outcomes. No pending N9 experiment is represented as a result.

Nature's [formatting guide](https://www.nature.com/nature/for-authors/formatting-guide) and
[initial-submission guidance](https://www.nature.com/nature/for-authors/initial-submission) were checked
on 2026-09-22. The draft uses a referenced summary below 200 words, separate Methods and availability
statements, and the requested article order. Initial-submission format flexibility does not remove the
journal's requirement for substantial and broadly important scientific advances. This work has not
been assessed as meeting that editorial threshold.

## Facts still required from the authors

- Author names, affiliations, corresponding author and contact details.
- Factual contributions, acknowledgements, funding/grant information and competing interests.
- Approved public/reviewer data access, exact release scope, third-party rights and persistent links.
- A historical software/hardware manifest suitable for independent reproduction; present environment
  versions must not be substituted for those of every completed experiment.
- Final target-journal choice, author review and approved AI-assistance disclosure.

These facts cannot be inferred from project filenames. Their absence prevents submission-ready status
but does not prevent completing the scientific manuscript.

## Scientific issues to settle before submission

1. Broader novelty positioning needs a dedicated, current literature review. The six verified citations
   here support the methods actually described; their small number is not evidence of an exhaustive
   review or a claim that no related robustness study exists.
2. Diffusion shares a random stream within each batch. The manuscript explicitly conditions the exact
   paired tests on assumptions that this dependence may limit. Batch-aware uncertainty or independent
   inference replication would strengthen a submission; no additional significance is invented here.
3. The demonstration experiment has three runs per allocation from one pool, with optimizer and
   selection seeds changing together. It supports a bounded empirical account, not a population-level
   coverage intervention claim.
4. Historical cross-policy comparisons do not isolate architecture. The newer diffusion comparison
   changes update count and cosine schedule together and reuses a development window.
5. The current paper is an empirical study. A method paper about improving generalization would need a
   defined intervention, appropriate controls and independent confirmation.

## Bibliographic corrections

The earlier N8 bibliography contained a mismatched Diffusion Policy author list and an unverified
`coupy2019` entry. Neither was copied. The new bibliography uses the RSS 2023 proceedings version of
Diffusion Policy, whose author list differs from the later expanded arXiv version. ACT and Diffusion
metadata were checked against RSS; Ross et al. against PMLR; McNemar against Springer; Wilson against
Taylor & Francis; Holm against the journal issue's publisher archive table of contents. The Holm
article landing page itself did not expose useful body text through the browser, and no full-text
verification is implied. Prior manuscript files and references were not rewritten.

## Audit interpretation

The source audit validates all 25,500 included episode JSON records against their job identities and
gate counts. It recomputes student region summaries and paired recipe results. It does not newly
rehash every trace, load policies, reproduce stochastic action streams or independently replicate a
scientific effect. Input file hashes and per-node record-bundle digests are retained. The successful
verifier and numerical-mutation refusal show text/data consistency, not peer review.
