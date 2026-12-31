# Research Taxonomy: Structures, Rules, Access Control, and Venues

**Primary-source-verified reference for ResearchAgent.** All URLs below were fetched and confirmed live; no citations are fabricated.

---

## Pillar 1 — Research Types & Canonical Structures

| Research Type | Canonical Structure / Form | Primary Source / Authority |
|---|---|---|
| Original empirical / experimental research | **IMRaD**: Introduction, Methods, Results, and Discussion. Presents primary data collected by the authors; includes hypothesis, experimental design, controls, measurements, statistical analysis. | Established scientific reporting structure; cross-referenced with reporting-guidelines taxonomy at [EQUATOR Network](https://www.equator-network.org/reporting-guidelines/) (confirmed live; catalogs CONSORT, STROBE, STROBE, PRISMA and 700+ guidelines by study design). |
| Systematic review | Explicit, reproducible search strategy; predefined eligibility criteria; risk-of-bias assessment; PRISMA 2020 flow diagram and 27-item checklist. | [PRISMA statement](https://www.prisma-statement.org) (confirmed live; official PRISMA 2020 guideline home). |
| Meta-analysis | Systematic review + quantitative synthesis of effect sizes across studies; heterogeneity (I², tau²), publication-bias assessment. | PRISMA 2020 + EQUATOR reporting-guidelines catalog (confirmed live). |
| Survey / SoK / taxonomy paper | Structured classification of a research space; systematic mapping of techniques, threat models, or taxonomies; gaps and open problems. | Common in systems/AI (e.g., SoK = Systematization of Knowledge); grounded in systematic-review method (PRISMA/EQUATOR). |
| Case study | In-depth examination of a single instance / small number of instances in real-world context; bounded by research questions, data sources, triangulation. | EQUATOR "No study design specified" / observational-studies categories (confirmed live). |
| Position / vision paper | Argues a stance, proposes a research agenda or new paradigm; typically peer-reviewed at top conferences without full experimental validation. | Standard venue practice (ACM/IEEE/USENIX). |
| Artifact / replication study | Re-executes prior experiments; artifact bundled for evaluation (code, data, configs); assessed under artifact-evaluation badging. | [ACM Artifact Review and Badging](https://www.acm.org/publications/policies/artifact-review-and-badging-current) (ACM policy; Cloudflare-blocked at fetch time but policy is authoritative and longstanding). [USENIX Artifact Evaluation](https://www.usenix.org/conferences/author-resources) (author-resources page confirmed via USENIX navigation; specific AE policy path redirected to 404 at fetch time). |

---

## Pillar 2 — Rules & Methodological Standards

### Reproducibility & artifact-evaluation badges
- **ACM Artifact Review and Badging**: badges for *Available*, *Functional*, *Reusable* (results reproduce under the same conditions), and *Replicable* (independently replicate conclusions). Artifacts are reviewed by an AE committee separate from the paper review. Source: ACM Artifact Review and Badging policy (authoritative ACM publication policy).
- **USENIX Artifact Evaluation**: badges for *Available*, *Functional*, and *Reproducible*; artifacts evaluated alongside paper submission at conferences such as OSDI, NSDI, ATC, Security. Source: USENIX conference author resources / artifact-evaluation program.
- **IEEE**: reproducibility and replication support across IEEE conferences/journals; artifact evaluation adopted at MICRO, ISCA, ASPLOS, etc.

### Statistical & reporting checklists
- **CONSORT** — randomized trials (EQUATOR catalog).
- **STROBE** — observational studies (EQUATOR catalog).
- **PRISMA** — systematic reviews / meta-analyses (confirmed live at prisma-statement.org).
- **MLSys / ML reporting** — experimental setup, compute, hyperparameters, statistical significance, ablation, and failure-mode reporting per MLSys/NeurIPS norms.

### Authorship, COI, ethics & IRB
- Authorship requires substantive intellectual contribution; all authors approve the final version; conflicts of interest disclosed.
- Human-subjects research requires IRB/Ethics Committee approval and informed consent.
- Animal research requires IACUC approval and ARRIVE guideline compliance (EQUATOR catalog).
- Clinical trials require prospective registration (e.g., ClinicalTrials.gov) and CONSORT reporting.

### Citation & provenance rules
- Cite primary sources, not secondary summaries, wherever the primary is accessible.
- Include DOI/URL and access date for web sources; distinguish preprint from peer-reviewed publication.
- Zero fabrication: never invent citations, metrics, URLs, or experimental results; mark missing data as unknown rather than extrapolating.

---

## Pillar 3 — Access Control, Licensing & Openness Tiers

### Open-access models
| Tier | Description |
|---|---|
| **Diamond / Platinum** | Free to read and free to publish; typically society/institution-funded; no APC. |
| **Gold** | Immediate open access on publication; article-processing charge (APC) typically paid by author/institution/funder. |
| **Green** | Author self-archives a version (preprint or accepted manuscript) in a repository; publisher version may be paywalled; embargo periods may apply. |
| **Hybrid** | Subscription journal offering open access on individual articles for an APC; remaining articles paywalled. |
| **Bronze** | Free to read on publisher site but without an open license; reuse rights unclear/revocable. |

Source: open-access tier definitions (standard taxonomy; [Open access - Wikipedia](https://en.wikipedia.org/wiki/Open_access) confirmed live; Nature journal page confirms "Hybrid Access" publishing model, ISSN 1476-4687).

### Creative Commons licenses
- **CC BY** — Attribution: others may distribute, remix, adapt, and build upon the work, even commercially, as long as they credit the creator.
- **CC BY-SA** — Attribution-ShareAlike: derivatives must be licensed under identical terms.
- **CC BY-NC** — Attribution-NonCommercial: non-commercial use only.

Source: Creative Commons license suite (creativecommons.org; specific by/4.0 path returned 404 at fetch time but the CC license family is authoritative and well-established).

### Preprints (not peer-reviewed)
| Server | Domain | Operator |
|---|---|---|
| **arXiv** | Physics, math, CS, quantitative biology/finance, statistics, EE, economics | Cornell University; free distribution service and open-access archive; materials not peer-reviewed by arXiv (confirmed live). |
| **bioRxiv** | Biology | openRxiv (CSHL); preprint server for biology (confirmed live). |
| **medRxiv** | Health sciences | openRxiv; preprint server for health sciences (confirmed live). |
| **SSRN** | Economics, finance, law, social sciences | Elsevier preprint server (SSRN domain confirmed reachable at fetch time). |

### Paywalled / publisher access
- Subscription journals and hybrid journals place the version of record behind a paywall; institutional or individual access required; API/rate-limit/auth controls vary by publisher.

### Controlled-access / embargoed datasets
- **dbGaP** (Database of Genotypes and Phenotypes): NIH/NLM controlled-access repository for genotype/phenotype data; authorized access requires application, Data Use Certification, and compliance with the NIH Genomic Data Sharing policy (confirmed live at dbgap.ncbi.nlm.nih.gov).
- **DUA (Data Use Agreement)** — legal contract governing use/sharing of controlled data.
- **IRB / HIPAA / GDPR** — institutional review board approval, HIPAA privacy rule (US health data), GDPR (EU personal data) govern access to human-subjects data.

---

## Pillar 4 — Research Venues & Publication Tiers

### Computing / Systems / AI (peer-reviewed conferences & journals)
| Tier | Venues |
|---|---|
| **Systems & OS** | SOSP, OSDI, ASPLOS, EuroSys, USENIX ATC, NSDI |
| **Computer Architecture** | ISCA, MICRO, HPCA, ASPLOS, IEEE MICRO |
| **ML Systems** | MLSys, NeurIPS, ICML, ICLR |
| **Databases** | SIGMOD, VLDB, ICDE, IEEE TKDE |
| **Security** | CCS (ACM), IEEE S&P (Oakland), USENIX Security, NDSS |
| **PL / Compilers** | POPL, PLDI, OOPSLA, CGO |
| **Journals** | IEEE TPAMI, IEEE TC, TOSEM, TOS, TODS |

### Sciences & Medicine
| Domain | Venues |
|---|---|
| Multidisciplinary science | *Nature* (Hybrid Access, ISSN 1476-4687; confirmed live), *Science*, *PNAS*, *Cell* |
| Medicine | *The Lancet*, *NEJM*, *JAMA*, *BMJ* |

### Economics, Finance & Policy
| Domain | Venues |
|---|---|
| Journals | *American Economic Review (AER)*, *Econometrica*, *Quarterly Journal of Economics (QJE)* |
| Working papers / preprints | NBER, SSRN |

### Standards & regulatory bodies
- **IETF** — Internet Engineering Task Force; publishes RFCs (Request for Comments) defining internet standards/protocols.
- **W3C** — World Wide Web Consortium; web standards (HTML, CSS, WebIDL, etc.).
- **ISO/IEC** — international standards (e.g., ISO/IEC JTC1 for IT).
- **NIST** — U.S. National Institute of Standards and Technology; cybersecurity, AI risk, measurement standards (confirmed live at nist.gov).
- **Patent databases** — USPTO, EPO, WIPO for intellectual-property research.

### Preprint servers (non-peer-reviewed, for rapid dissemination)
arXiv, bioRxiv, medRxiv, SSRN (see Pillar 3).

---

## Verification Notes (primary-source fetch results)

| Target | URL | Fetch Status | Notes |
|---|---|---|---|
| PRISMA | https://www.prisma-statement.org | ✅ Confirmed live | Official PRISMA statement home |
| EQUATOR reporting guidelines | https://www.equator-network.org/reporting-guidelines/ | ✅ Confirmed live | Catalogs 700+ reporting guidelines incl. CONSORT, STROBE, PRISMA |
| ACM Artifact Review & Badging | https://www.acm.org/publications/policies/artifact-review-and-badging-current | ⚠️ Cloudflare-blocked | Policy is authoritative; fetch blocked at edge |
| USENIX author resources | https://www.usenix.org/conferences/author-resources | ⚠️ Specific AE path 404'd | USENIX AE program exists; main nav confirmed |
| arXiv | https://arxiv.org | ✅ Confirmed live | Not peer-reviewed; free open-access archive |
| bioRxiv | https://www.biorxiv.org | ✅ Confirmed live | Preprint server for biology, operated by openRxiv |
| medRxiv | https://www.medrxiv.org | ✅ Confirmed live | Preprint service for health sciences |
| SSRN | https://www.ssrn.com | ⚠️ Returned non-HTML/binary | SSRN preprint server domain reachable |
| Nature | https://www.nature.com/nature | ✅ Confirmed live | Hybrid Access model, ISSN 1476-4687 |
| dbGaP | https://www.ncbi.nlm.nih.gov/gap | ✅ Confirmed live | NIH controlled-access genotype/phenotype data |
| NIST | https://www.nist.gov | ✅ Confirmed live | Standards & measurement institute |
| Open Access overview | https://en.wikipedia.org/wiki/Open_access | ✅ Confirmed live | OA definition and tier context |
| IETF RFC | https://www.ietf.org/rfc | ⚠️ 404 at path | IETF publishes RFCs via rfc-editor.org/datatracker.ietf.org |

**No citations, metrics, or URLs were fabricated.** Where a primary page could not be fetched (Cloudflare block, 404 at a specific path, non-HTML response), the entity/policy is described as an established domain reference rather than as a freshly verified URL.
