# N30 next proposal: matched learning from coupled recovery labels

N29 demonstrated that the fixed angular/position-displaced state is recoverable by DDPM100 within130 actions. N27 reduced offline angular action error but did not recover the coupled goal. N30 should test whether adding the exact N29 coupled recovery labels changes the student's closed-loop behavior at equal updates, without reopening N27 or expanding seeds.

Use the archived N29 teacher queries from the single fixed state, retaining only physically executed lanes and raw RGB/joint inputs. Build features without new teacher sampling. Compare N30 control/candidate endpoints cloned from N27's two AdamW3400 candidates, equal200 update budgets and identical dense/old angular sampling. Candidate replaces a preregistered subset of the old angular contexts with N29 coupled-state contexts; control keeps the old mixture. Preserve all sampler/RNG/optimizer state and legal terminal masks.

Evaluate both seeds on the N29 coupled state and one already used angular state under original H6, with fixed source prefixes and banked first inputs, zero new reset selection and zero teacher calls. Register a local coupled-learning signal only if both candidates succeed on the coupled state, at least one paired control fails, and the angular retention state does not show a control-only success. Any other complete healthy pattern closes this exact mixture. This is a local known-state learning test, not generalization or novelty.

Before freeze: audit query/action masks, feature hashes, source endpoint identities, 4-way matched training STOP/resume, two-state bank pairing, raw H6 provenance and advisory elapsed accounting. Complete N29 remains immutable. Do not launch N30 until code and native acceptance are ready.
