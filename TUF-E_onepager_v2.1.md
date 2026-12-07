# TUF-E — Summary v2.1

**The question**
Amputees operate myoelectric prosthetic hands in daily life with comparatively little training [source needed]. Dexterous robot hands running large learned policies still struggle with sim-to-real transfer, latency, and changes in materials [source needed]. Our hypothesis is that part of the gap is **architectural**, not just a matter of model size.

**The conjecture (falsifiable, untested)**
An agent that must act through a low-bandwidth, lossy channel benefits from a layered compression architecture. Frequent skills get compiled into cheap fast codes, and only novel situations pay the full cost of deliberation. In concrete terms: L0 deterministic reflexes (~1 ms), L1 compiled skill library (10–100 ms), L2 deliberation (0.1–1 s), plus a dual valve. Verified success crystallizes a skill; verified obsolescence dissolves it.

**How it will be tested**
v1.1 was pre-registered: to pass, a state-dependent learner had to beat **all four** baselines in one domain (random, no-op, best-fixed-action, state-blind bandit) by 0.10. **It has run and did not pass (H-NOADV):** 0.367 against 0.336 for the best fixed action, a margin of 0.031. All five numbers are in `REPRO.md` §5. A follow-up with new mechanisms named in advance is drafted: `poc/preregister/v11b_credit_scorer_calibration.yaml`.

**Where we are, stated plainly**
- v1.0 is published and has been externally reviewed. It does **not** beat simple baselines yet.
- v1.1, the first pre-registered test of a state-dependent learner, has run: **H-NOADV** (did not beat the best fixed action by the required margin).
- Supporting material we published in v2.0 contained errors, now corrected and logged in `REPRO.md`. The historical-numeral and hexagram analyses are interesting structure, but they are **not** evidence for the conjecture, and we no longer present them as such.
- Independent reproductions so far: 0. Invitation: run `/repro` against commit `[COMMIT_HASH]` (under 5 minutes) and tell us what you find.

**Engineering direction**
A self-checking command protocol for dexterous hands: layered command space with cross-layer checksums, a validation matrix per release, and corruption-injection tests that publish which errors escape detection. Hardware-agnostic by design.

**Contributor**
Linda Liu — Senior Software / AI Engineer & Architect

**Repository**
Original project: github.com/qingJaysonZhao/neuroforge-lab (author: Jayson Zhao) · This fork: github.com/LindaLiu2013/neuroforge-lab (pinned: `[COMMIT_HASH]`) · Reproduction guide: `REPRO.md`

---
*v2.1 (2026-11-27): corrected v2.0 errors; numerology demoted from evidence; added test plan and reproduction status.*
