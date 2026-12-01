# memory.md — Long-term repository decisions

Durable decisions about what this repository is and how it is built. Read this **before**
[`CLAUDE.md`](CLAUDE.md) and before making changes. It answers "why is it like this?" so that
future sessions do not re-litigate settled questions.

**Never store here:** credentials, personal data, private information, or transient chat details.

---

## Repository identity

| Field | Decision |
| --- | --- |
| **Name** | `ai-ml-mastery` |
| **Purpose** | One repository that takes a learner from zero to production-capable AI engineering |
| **Roles it serves** | Roadmap · self-paced course · trainer's guide · lab repository · interview prep · project collection · production reference · visual concept library · revision handbook |
| **License** | MIT for repository content and code; third-party material stays under its own licence |

## Target audience

Complete beginners, students, software developers, cloud engineers, DevOps engineers, data analysts,
data engineers, ML engineers, AI engineers, researchers, technical trainers, interview candidates.

The binding constraint: **a learner with only basic computer knowledge must be able to start at
module 00 and keep going.** If a change makes that harder, it is the wrong change.

---

## Teaching style — settled decisions

1. **Three explanation levels, always in this order:** Simple → Technical → Production.
2. **Every abbreviation is expanded on first use in each file.** Files are entry points, not chapters.
3. **Analogies come first.** Concrete before abstract, always.
4. **Maths is never presented as disconnected formulas.** Each formula states which AI problem it solves.
5. **Sections are used only where they add value.** The 29-section template is a menu, not a mandate.
6. **No time promises.** Effort bands only: Quick concept / Short module / Detailed module /
   Multi-session project. Rationale: learner backgrounds differ by an order of magnitude.
7. **Depth over volume.** Five excellent modules beat forty thin ones. No placeholder files, ever.
8. **Teaching examples are labelled as teaching examples**, never presented as production systems.

## Difficulty system

🟢 Beginner · 🟡 Intermediate · 🔴 Advanced · 🟣 Production

Applied to modules, topic files and projects. Projects are additionally tiered into
`projects/{beginner,intermediate,advanced,production}/`.

## Section markers

🎯 Learning Objective · 🍰 Simple Explanation · 🏠 Real-Life Analogy · ⚙️ How It Works ·
📐 Mathematics · 🧪 Hands-On Lab · 💻 Code Example · 🌍 Real-World Use Case · ⚠️ Common Mistake ·
🔐 Security Note · 💰 Cost Note · 🎤 Interview Question · ✅ Key Takeaway · 📚 Official References

---

## Technical decisions

| Decision | Choice | Rationale |
| --- | --- | --- |
| Primary language | **Python 3.14 and 3.15** (3.14 is the minimum) | Repository owner's decision, 2026-12-01: use the latest Python and dependency versions. Python 3.10 is end-of-life, and current NumPy and SciPy need 3.12 or newer |
| Primary DL framework | **PyTorch** | Dominant in research and increasingly in production; TensorFlow/Keras appear only as comparison notes |
| Environment manager | `venv` taught first, Conda documented as an alternative | `venv` ships with Python; one fewer install for beginners |
| Notebook platform | Jupyter locally, Google Colab for GPU work | Colab removes the "I have no GPU" blocker |
| Diagram format | **Mermaid**, rendered inline on GitHub | No build step, version-controllable, renders in the browser |
| Container runtime | Docker + Docker Compose; Kubernetes for production tier | Standard path from laptop to cluster |
| Test framework | pytest | Convention in the Python data ecosystem |
| Line style | Markdown, ~100 char soft wrap | Readable diffs |
| Assistant instructions filename | **`CLAUDE.md`** (uppercase, single file) | Claude Code loads the uppercase name; a lowercase `claude.md` is never read on a case-sensitive filesystem, and keeping both collides on macOS/Windows. Documented deviation from the original specification. |
| External link verification | `scripts/check_links.py --external`, run locally or by starting the CI workflow manually | A verification date must be reproducible, not asserted |
| CI triggers | Pushes to `main`, pull requests and manual starts; **no schedule**. The external link check and the blocking dependency audit run only on a manual start; the audit on pushes and pull requests is advisory | Repository owner's decision, 2026-12-01. A host outage or a newly published CVE must not block a push. Without a schedule nothing finds link rot or new CVEs automatically, so start the workflow by hand before finishing a module and after changing any pin |
| Documented example verification | `scripts/check_examples.py --strict` in CI, on **3.14 and 3.15** | Output can differ by interpreter version. When 3.10–3.12 were supported, examples authored on 3.12 broke on 3.11 (traceback frames, f-string syntax, a json message, pandas memory figures), so one version is not proof |
| Project layout and tests | Each project's package has a **unique name** (`house_prices`, not `src`). Its tests live in its own `tests/` folder with a unique file name. The root pytest settings collect `projects/`, so CI runs them | The tests share one pytest process, so packages called `src` would clash. CI previously collected only the root `tests/` folder |
| Unpinned heavy libraries in lessons | Teach behaviour with a pinned equivalent; show the library's API as labelled reference code behind `<!-- check-examples: skip -->` | XGBoost, LightGBM, CatBoost and UMAP would add compiled dependencies to every learner install and CI run for a few examples. Same precedent as Parquet in module 03 |
| Examples run single-threaded | `scripts/check_examples.py` sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `NUMEXPR_NUM_THREADS` to 1; outputs are authored the same way | Thread count changes the summation order in parallel numeric code, so t-SNE, lbfgs and k-NN results differed in the last digit between a 16-core laptop and a 4-core CI runner. This, not the CPU kernel, kept CI red while every local and Docker run passed. Never print a timing comparison either — it flips on different hardware |
| Examples run as on a learner's machine | `scripts/check_examples.py` removes `CI`, `BUILD_NUMBER` and `GITHUB_ACTIONS` from each example's environment | pytest 8 prints a longer failure summary when it detects CI, which failed an example only on GitHub. When CI fails, read the `::error` annotations through the public checks API before guessing |
| Deep-learning dependency | PyTorch pinned in a separate `requirements-dl.txt` (`torch==2.15.0`), installed from the CPU wheel index; CI's `examples` job installs it, and both `pip-audit` steps check it with `--no-deps --disable-pip` | PyTorch is the largest dependency in the repository; learners on modules 00–07 never download it. The default Linux wheel pulls several gigabytes of CUDA libraries a CPU runner cannot use. The pin `==2.15.0` also matches the local build `2.15.0+cpu` |
| torchvision for vision modules | `torchvision==0.29.1` in `requirements-dl.txt`, the newest release on the CPU wheel index; it accepts `torch>=2.14.0`. PyPI also has 0.29.2, but pinning it would break the documented CPU install. PyPI has no 0.29.1 wheel for Python 3.15, so **every system, including macOS, installs from the CPU index**. Architectures are built with `weights=None` — on the meta device when only shapes are needed — and published accuracy is read from weight metadata; examples never download weights or datasets | Real architecture definitions and reference box operations are worth a small pinned dependency; downloads would make CI depend on third-party hosts and caches |
| PyTorch examples in float64 | Training examples call `torch.set_default_dtype(torch.float64)`; chaotic runs print a band, not digits | Module 08's float32 examples gave different last digits under the generic and MKL-compatible CPU kernels after a few hundred training steps. In float64 they were identical under every kernel tested. A teaching choice, stated in the module overview, not a production recommendation |
| Example runtime and hardware independence | Each block must finish well inside the 60 s timeout on a **CI runner**, and must not print roundoff digits | A 52 s block passed on every laptop and Docker image but timed out on every GitHub runner. Linear-algebra residuals such as `2.35e-12` change with the CPU's BLAS kernels — print a band (`below 1e-9: True`) instead. The harness warns above 15 s |

## Supported operating systems

Windows 10/11, Windows Subsystem for Linux (WSL2), macOS (Intel and Apple silicon), Linux
(Ubuntu/Debian primary). **Every setup instruction must give commands for all four.**

## Directory conventions

- `NN-kebab-case/` for curriculum modules; **numbers are permanent, never renumber**
- `kebab-case.md` for topic files, `snake_case.py` for Python, `test_*.py` for tests
- Answers live separately from questions (`quizzes/` vs `quizzes/answers/`) so learners attempt first
- Diagram sources in `diagrams/*.mmd`; image-generation prompts in `40-visual-learning/image-prompts/`

## Code standards

Readable · commented for *why* · meaningful names · PEP 8 · type hints where practical ·
error handling · input validation · no hardcoded secrets · environment variables for config ·
logging where useful · tests · **expected output shown** · pinned dependency versions ·
fixed seeds where determinism aids learning · small datasets · no expensive GPU unless marked 🟣.

## Reference standards

Official documentation preferred over blogs. Never invent a link. Verify before adding. Record
title, organisation and a verification date. Note volatile sources. Mark community resources as
such. Summarise rather than copy. **No pricing figures** — link to the vendor's calculator instead.

## Security posture

All security content is **defensive**. No offensive tooling, no detection evasion. Secrets never
committed. `.env.example` documents required variables. Every module touching user input,
retrieval, tools or deployment carries a 🔐 Security Note. Unsafe patterns (`pickle` on untrusted
input, `eval` on model output, unvalidated tool arguments) are called out wherever they could appear.

## Legal posture

No definitive legal advice anywhere. Regulatory content points to current regulations and advises
qualified counsel. Copyrighted papers are summarised and linked, never reproduced.

---

## Content review checklist

The gate is [`CONTENT_CHECKLIST.md`](CONTENT_CHECKLIST.md). A module is not complete until every
item passes. Summary of the gate: beginner-understandable, technically accurate, abbreviations
expanded, maths explained, practical example present, real-world use case present, code runs,
dependencies documented, expected output shown, diagrams valid, references verified, security
addressed, limitations and trade-offs stated, exercises with separate answers, navigation updated,
glossary updated, changelog updated, no duplication, no unsupported claims.

---

## Build status

### ✅ Completed
- Repository blueprint: directory structure, root navigation documents, governance files
- Templates: module, project, diagram
- `00-getting-started` — fully authored (setup for Windows / macOS / Linux / WSL, terminal, Git,
  Python, environments, pip, Jupyter, Colab, Docker, VS Code, troubleshooting, quiz, lab)
- `38-interview-preparation` — fully authored (7 question banks, 126 questions with explained
  answers, scenario walkthroughs, real-world use-case mappings). Built out of phase order at the
  repository owner's request.
- `scripts/generate_module_readmes.py` — regenerates backlog entries; skips authored modules
- `scripts/verify_setup.py` — learner environment self-check
- `01-python-foundations` — fully authored: all 14 topics from variables to a working scikit-learn
  model, a 74-question quiz with explained answers, and 6 assignments. Every code example is
  executed by CI.
- `02-mathematics-for-ai` — fully authored: all 9 topics from notation to optimisers, a
  60-question quiz with explained answers, and 4 assignments. Every example is NumPy/SciPy code
  executed by CI, and several outputs deliberately contradict the textbook story (Adam losing to
  momentum on Rosenbrock; PCA finding nothing on uncorrelated features).
- `03-data-foundations` — fully authored: all 9 topics from data types to batch-versus-stream, a
  65-question quiz with explained answers, and 4 assignments. The cleaning, leakage and split
  examples run against the committed sample datasets and find their real, documented faults.
- `04-ai-foundations` — fully authored: all 6 topics from definitions of intelligence to the AI
  winters, a 60-question quiz with explained answers, and 3 assignments. Examples are small and
  deliberately expose failure: a spurious top feature, a 96% classifier at 0% on inverted input with
  confidence unchanged, a silent expert system, ELIZA mis-parsing a negation.
- `05-machine-learning` — fully authored: all 10 topics from types of learning to self-supervised
  learning, a 66-question quiz with explained answers, and 4 assignments. XGBoost, LightGBM, CatBoost and
  UMAP appear only as labelled, non-executed reference code; the executed examples use scikit-learn
  equivalents so no heavy dependency was added.
- `06-feature-engineering` — fully authored: all 7 topics from the feature pipeline to leakage hunting and
  feature stores, a 68-question quiz with explained answers, and 4 assignments. Builds on module 03's encoding,
  leakage and feature-store topics by linking, not repeating; every leak it demonstrates is collected in topic 7
  as an automatic test.
- `07-model-evaluation` — fully authored: all 8 topics from cross-validation to ranking metrics, a 70-question quiz
  with explained answers, and 4 assignments. Every metric section includes "when this metric misleads".
  Bayesian optimisation is built from scikit-learn's Gaussian process; Optuna appears only as unexecuted
  reference code, following the unpinned-library decision above.
- `08-deep-learning` — fully authored: all 8 topics from the perceptron to diffusion models, graph networks and
  mixture-of-experts, a 64-question quiz with explained answers, and 4 assignments. The first module to execute
  PyTorch; attention and transformers are deliberately left to `11-transformers`.
- `09-computer-vision` — fully authored: all 6 topics from images as tensors to detectors, vision transformers, SAM and
  CLIP, a 70-question quiz with explained answers, and 4 assignments. Uses only scikit-learn's bundled images and
  synthetic data, and torchvision architectures built on the meta device without weights, so nothing is downloaded.
  Face recognition is taught with digits standing in for identities, so no personal data is used.
- `projects/beginner/house-price-prediction/` — project B1, and the pattern for later projects: model choice on
  training rows only, one final test, a JSON model file, refusal outside the training ranges, and tests.
- `datasets/samples/` — four synthetic datasets generated by `scripts/make_sample_datasets.py`,
  with dataset cards and tests that fail if a committed file or a documented fault drifts.
- `scripts/check_examples.py` — executes every documented code example and fails if its stated
  output is wrong. Added after three fabricated outputs were caught in a single file; documented
  output is now enforced, not asserted.

### 🚧 In progress
- Nothing currently mid-flight. Phase 2 (modules 00–04), Phase 3's modules (`05`–`07`), `08-deep-learning` and
  `09-computer-vision` are complete. Next in phase order: `10-natural-language-processing`. Phase 3's beginner projects
  are under way: B1 is complete. B2, B4, B5 and B7 are ready to build. B3 and B6 need module 10, B8 needs 20, B9
  needs 21, and B10 needs 14 and 15.
- **Known gap:** CLAUDE.md asks for an image-generation prompt in `40-visual-learning/image-prompts/` for every major
  concept; module 09 has them, modules 00–08 have none yet.

### 📋 First five modules (agreed build order — all now complete)
1. `01-python-foundations`
2. `02-mathematics-for-ai`
3. `03-data-foundations`
4. `04-ai-foundations`
5. `05-machine-learning`

Rationale: these five are the hard prerequisite chain for everything downstream, and they are
where beginners drop out. Building them well matters more than breadth.

### 📋 Planned
Modules 10–37 and 39–42 have defined backlog entries in their own `README.md` files, and all
40 projects are scoped in [`PROJECT_CATALOG.md`](PROJECT_CATALOG.md). Phase ordering is in
[`IMPLEMENTATION_TRACKER.md`](IMPLEMENTATION_TRACKER.md).

---

## Decisions deliberately deferred

| Question | Status |
| --- | --- |
| Which orchestration framework to show for RAG after the native implementation | Deferred until `16-rag` is authored; native Python first regardless |
| Whether to add a hosted docs site (MkDocs / Docusaurus) | Deferred; GitHub Markdown rendering is sufficient for now |
| Whether to vendor small datasets or download at runtime | Leaning download-at-runtime with checksums; revisit at `03-data-foundations` |
| Non-English translations | Out of scope until the English content is substantially complete |

---

[🏠 Repository Home](README.md) · [← claude.md](CLAUDE.md)
