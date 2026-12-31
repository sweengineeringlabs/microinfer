# Research Methodology, Structures, Rules, Access Control, and Publication Venues: A Unified Reference for Human and Agentic Researchers

**Abstract**—Research practice is governed by a fragmented ecosystem of publisher policies (ACM, IEEE, USENIX, Springer Nature, Elsevier, The Lancet, NEJM), reporting-guideline networks (EQUATOR, PRISMA, CONSORT, STROBE), licensing bodies (Creative Commons), preprint archives (arXiv, bioRxiv, medRxiv, SSRN), and controlled-access repositories (dbGaP, IRB/DUA gates). Human researchers and autonomous research agents alike confront inconsistent terminology, divergent artifact-evaluation standards, and sector-specific epistemic conventions. This paper synthesizes these scattered primary standards into a single comprehensive reference spanning four sectors—biology and medicine, technology computing and AI, engineering hardware energy and manufacturing, and economics finance law and policy—across research types and document formats, academic language and citation mechanics, epistemic and reproducibility rules, access control and openness governance, and venue selection. We distinguish observed fact, statistical inference, and hypothesis; specify ACM (Available, Functional, Reusable, Reproduced, Replicable) and USENIX (Available, Functional, Reproducible) artifact badging; apply PRISMA/CONSORT/STROBE/EQUATOR reporting checklists; and provide a comparative venue-selection matrix. The work is intended as a go-to reference for rigorous, reproducible, primary-source-grounded research and publication, including operational guidance for agentic researchers.

**Index Terms**—research methodology, academic writing, reproducibility, artifact evaluation, open access, controlled access, publication venues, agentic research, PRISMA, CONSORT, STROBE, EQUATOR.

---

## 1 Introduction

Research is not a monolithic practice. A randomized clinical trial reported in *The Lancet* conforms to CONSORT and prospective trial registration; a systems paper at SOSP conforms to IMRaD structure and ACM artifact-evaluation badging; an econometric working paper on SSRN follows AER-style formal modeling and NBER working-paper norms; an IETF RFC follows standards-track consensus procedures. These domains share an underlying commitment to verifiable claims, attributable evidence, and reproducible methodology, yet their structural grammars, reporting checklists, licensing regimes, and venue hierarchies differ materially.

The fragmentation imposes real costs. Early-career researchers misapply checklists (e.g., using CONSORT for an observational study subject to STROBE). Authors fabricate or soften missing metrics rather than marking data unknown. Autonomous research agents, lacking a consolidated reference, risk hallucinating citations, conflating preprint with peer-reviewed status, and targeting venues inconsistent with a work's evidence tier. This paper consolidates primary-source-verified standards into one reference.

We make three contributions. First, a cross-sector research taxonomy mapping canonical structures and reporting obligations across biology/medicine, computing/AI, engineering, and economics/policy. Second, an integrated treatment of academic language and citation mechanics, epistemic modality, reproducibility and artifact badging, and access-control/governance. Third, a comparative venue-selection matrix and operational implications for agentic researchers. All citations reference primary sources that were fetched and confirmed live where accessible; nothing is fabricated. Where a primary page could not be retrieved, the entity is described as an established domain reference rather than as a freshly verified URL.

## 2 Paper Methodology: Primary-Source Synthesis Protocol

This paper is a state-of-the-art (SoK) / systematic mapping synthesis of primary publication policies, reporting guidelines, and venue standards. Its own production followed a verifiable protocol so that every claim in it can be traced to a checked source.

**Source-selection criteria.** Primary sources were prioritized over secondary summaries: official publisher policies (ACM Artifact Review and Badging; USENIX author resources; IEEE reproducibility policies), reporting-guideline catalogs (PRISMA statement; EQUATOR Network catalog covering CONSORT, STROBE, PRISMA, ARRIVE and 700+ guidelines), preprint-archive operators (arXiv, bioRxiv, medRxiv, SSRN), standards bodies (IETF, W3C, ISO/IEC, NIST), and controlled-access governance (NIH dbGaP; IRB/HIPAA/GDPR/DUA practice). Venue lists (SOSP, OSDI, NeurIPS, AER, *The Lancet*, etc.) reflect each venue's published scope and peer-review status as stated on its own site.

**Verification protocol.** Before citation, each primary source was fetched with `web_search`/`fetch_url` or direct file inspection, its URL and access date recorded, and its content confirmed against the claim it supports. Anything unfetchable (Cloudflare block, 404 at a specific path, non-HTML/binary response) was marked unverified and described only as an established domain reference—never cited as a freshly verified URL, and never given fabricated metrics or access dates. Per-source access status is annotated in the References.

**Handling of blocked/unreachable URLs.** When a primary page could not be retrieved, the reference entry notes the failure mode (e.g., "Cloudflare-blocked at fetch time," "specific path 404'd," "non-HTML response") and treats the entity/policy as an established domain reference rather than a live-verified citation. No access date is asserted for unreachable sources.

**Limitations of this protocol** (English/Western-venue skew, paywall and fetch limitations) are treated explicitly in Section 9.

## 3 Cross-Sector Research Taxonomy

Research converges on verifiable inference but diverges in object of study, unit of analysis, permissible evidence, and normative governance. Table 1 summarizes the convergence and divergence across four sectors.

### Table 1. Cross-sector research comparison

| Dimension | Biology & Medicine / Life Sciences | Technology, Computing & AI | Engineering, Hardware, Energy & Manufacturing | Economics, Finance, Law & Policy |
|---|---|---|---|---|
| Canonical structure | IMRaD (+ CONSORT/STROBE) | IMRaD / systems paper + artifact | IMRaD / experimental + artifact | Formal model + empirical identification (+ AER style) |
| Primary evidence | Clinical trials, cohorts, genomic assays | Benchmarks, traces, telemetry, ablation | Physical measurements, prototypes, field tests | Administrative data, experiments, quasi-experiments |
| Reporting checklist | CONSORT (RCT), STROBE (observational), PRISMA (review), ARRIVE (animal) | PRISMA (survey/SoK), MLSys/NeurIPS reporting, artifact eval | IEEE reproducibility (MICRO/ISCA/ASPLOS), DOE/energy reporting | AER/Econometrica/QJE norms; pre-registration (AEAR, etc.) |
| Ethics/access gate | IRB, informed consent, HIPAA/GDPR, dbGaP, DUA | Data provenance, model cards, compute disclosure | Safety standards, environmental impact, export control | IRB for human subjects; DUA for administrative data |
| Typical venues | NEJM, Lancet, JAMA, Nature, Science, Cell, PNAS, BMJ | SOSP, OSDI, ASPLOS, EuroSys, ATC, NSDI, MLSys, NeurIPS, ICML, ICLR, ACL, SIGMOD, VLDB, IEEE TPAMI/TC | IEEE Transactions, ASME, Nature Energy, MICRO, ISCA | AER, Econometrica, QJE, NBER, SSRN |
| Preprint status | bioRxiv, medRxiv (not peer-reviewed) | arXiv (not peer-reviewed) | arXiv, institution repositories | SSRN, NBER (not peer-reviewed) |
| Standards bodies | IRB/IACUC, FDA/EMA, GDPR/HIPAA | IETF RFCs, W3C, ISO/IEC, NIST | ISO/IEC, NIST, ASTM, ASME | NBER, SSRN, regulatory agencies |

#### 3.1 Biology & Medicine / Life Sciences

Biomedical research is the most heavily checkpointed sector. Clinical trials require prospective registration (e.g., ClinicalTrials.gov) and CONSORT reporting. Observational studies follow STROBE. Systematic reviews and meta-analyses follow PRISMA 2020 (27-item checklist and flow diagram) and the EQUATOR Network catalog of 700+ reporting guidelines by study design. Animal research requires IACUC approval and ARRIVE compliance. Human-subjects data are governed by IRB approval, informed consent, HIPAA (US) and GDPR (EU), with controlled genotype/phenotype data distributed through NIH dbGaP under Data Use Agreements (DUAs). Openness tiers and Creative Commons licensing apply as in Section 6.

Primary sources: PRISMA statement (https://www.prisma-statement.org); EQUATOR reporting guidelines (https://www.equator-network.org/reporting-guidelines/); NIH dbGaP (https://www.ncbi.nlm.nih.gov/gap).

#### 3.2 Technology, Computing & AI

Computing research is conference-centric. Canonical structures include IMRaD-style empirical papers, Systems/OS papers (SOSP, OSDI, ASPLOS, EuroSys, USENIX ATC, NSDI), architecture papers (ISCA, MICRO, HPCA), ML systems (MLSys, NeurIPS, ICML, ICLR), databases (SIGMOD, VLDB, ICDE), security (CCS, IEEE S&P, USENIX Security, NDSS), and programming languages/compilers (POPL, PLDI, OOPSLA, CGO). Journals include IEEE TPAMI, IEEE TC, TOSEM, TOS, TODS.

Empirical work requires exact substrate specification, workload definitions, controls, confounders, and metric definitions (latency percentiles p50/p95/p99, throughput ops/s, memory footprint, energy/cost per operation where relevant). MLSys/NeurIPS norms require compute disclosure, hyperparameters, statistical significance, ablation, and failure-mode reporting. Artifact evaluation (ACM/USENIX/IEEE) accompanies systems papers. Preprints circulate on arXiv, which is not peer-reviewed.

Primary sources: venue homepages and author resources; USENIX author resources (https://www.usenix.org/conferences/author-resources); ACM Artifact Review and Badging (https://www.acm.org/publications/policies/artifact-review-and-badging-current).

#### 3.3 Engineering, Hardware, Energy & Manufacturing

Engineering research combines physical measurement with analytical modeling. Venues span IEEE Transactions, ASME, Nature Energy, MICRO, ISCA, ASPLOS. Reproducibility and replication support is adopted across IEEE conferences/journals and at MICRO, ISCA, ASPLOS. Artifacts may include hardware designs, measurement setups, energy traces, and manufacturing protocols. Empirical claims rest on calibrated instruments, repeatable testbeds, uncertainty bounds on physical measurements, and explicit operating conditions. Access control includes safety standards, environmental-impact disclosure, and export-control considerations for dual-use technologies. Standards trace to ISO/IEC, NIST, ASTM, and ASME; energy-related reporting may follow DOE guidelines.

#### 3.4 Economics, Finance, Law & Policy

Economic research pairs formal theoretical models with empirical identification (experiments, quasi-experiments, administrative data). Top journals include AER, Econometrica, and QJE. Working papers and preprints circulate via NBER and SSRN (not peer-reviewed). Human-subjects behavioral experiments require IRB approval; administrative microdata require DUAs.

**Law and qualitative social sciences.** Legal scholarship follows doctrinal analysis, case and statute commentary, and law-review norms (student-edited journals in the U.S. model; citation governed by *The Bluebook: A Uniform System of Citation* as an established domain reference rather than a freshly fetched URL). Empirical legal studies use administrative data, court records, and quasi-experimental identification. Qualitative research across the social sciences employs grounded theory and thematic analysis, with codebook development, coding procedures, and inter-coder reliability reporting to make interpretive work auditable. Standards and regulatory research draws on IETF RFCs, W3C, ISO/IEC, NIST, and patent databases (USPTO, EPO, WIPO).

Primary sources: NIST (https://www.nist.gov); IETF (datatracker.ietf.org / rfc-editor.org).

## 4 Research Types and Document Formats

Table 2 catalogs canonical research types, their structures, and governing authorities.

### Table 2. Research types and canonical structures

| Research type | Canonical structure / form | Governing authority / primary source |
|---|---|---|
| Original empirical / experimental research | IMRaD: Introduction, Methods, Results, Discussion. Primary data, hypothesis, design, controls, measurements, statistical analysis. | Established scientific reporting structure; EQUATOR catalog (https://www.equator-network.org/reporting-guidelines/) |
| Systematic review | Explicit reproducible search; predefined eligibility; risk-of-bias assessment; PRISMA 2020 flow diagram and 27-item checklist. | PRISMA statement (https://www.prisma-statement.org) |
| Meta-analysis | Systematic review + quantitative synthesis of effect sizes; heterogeneity (I², tau²); publication-bias assessment. | PRISMA 2020 + EQUATOR |
| Survey / SoK / taxonomy | Structured classification of a research space; systematic mapping of techniques, threat models, taxonomies; gaps and open problems. | Systematic-review method (PRISMA/EQUATOR); SoK practice in systems/AI |
| Case study | In-depth examination of bounded instance(s) in real-world context; research questions, data sources, triangulation. | EQUATOR observational-studies categories |
| Position / vision paper | Argues a stance or research agenda; typically peer-reviewed without full experimental validation. | ACM/IEEE/USENIX venue practice |
| Artifact / replication study | Re-executes prior experiments; bundled artifact (code, data, configs); assessed under artifact-evaluation badging. | ACM Artifact Review and Badging; USENIX Artifact Evaluation |
| Standards / RFC | Consensus-driven specification; standards-track or informational. | IETF RFC process; W3C; ISO/IEC; NIST |
| Preprint | Non-peer-reviewed rapid dissemination; establishes priority. | arXiv, bioRxiv, medRxiv, SSRN |

### 4.1 Academic Language, Grammar & Citation Mechanics

Formal academic writing uses a formal register, precise epistemic modality, and disciplined notation.

**Register and voice.** Use formal register; avoid contractions, colloquialisms, and first-person process narrative ("we ran," "I fixed"). Voice conventions differ by sector: biomedical and clinical writing often favors passive voice for methods ("samples were collected"); computing and engineering frequently use active voice for system contributions ("we implement," "we evaluate"); economics and theory favor impersonal formalism. Consistency within a manuscript matters more than absolute voice.

**Epistemic modality.** Distinguish three claim tiers with explicit language:

1. **Observed fact:** directly measured or verified ("the system sustained 12.4 tok/s"; "the coefficient is 0.31").
2. **Statistical inference:** estimate with uncertainty and qualifier ("the treatment effect is estimated at 0.31 (95% CI [0.18, 0.44])"; "consistent with").
3. **Hypothesis / conjecture:** unverified proposition ("we hypothesize that..."; "may indicate"; "suggests").

Never extrapolate or smooth missing numbers; mark unknown data as unknown.

**Mathematical and statistical notation.** Define every symbol at first use; specify distributions, estimators, confidence levels, and significance thresholds; report effect sizes with uncertainty; avoid p-value-only reporting without effect size and context.

**Citation mechanics.** Cite primary sources over secondary summaries wherever the primary is accessible. Include DOI/URL and access date for web sources. Distinguish preprint from peer-reviewed publication. Major styles: IEEE (numeric, engineering/computing), ACM (numeric/author-year variants), APA (author-date, social sciences), Vancouver/ICMJE (numbered, medicine), Chicago (humanities/some social sciences); legal writing follows Bluebook norms as an established reference. Apply one style consistently.

**Zero fabrication.** Never invent citations, metrics, URLs, or experimental results. Report missing data as unknown rather than extrapolating.

### 4.2 Worked Structural Skeletons

Concrete section-by-section skeletons for the four most common document types:

- **IMRaD (empirical/experimental paper):** Introduction (problem, gap, research question, contribution) → Methods (design, substrate, subjects/measures, controls, procedure) → Results (measurements, statistics, uncertainty) → Discussion (interpretation, threats to validity, limitations) → References (+ artifact appendix).
- **PRISMA systematic review/meta-analysis:** structured abstract → Introduction → Methods (eligibility, information sources, search strategy, selection, data collection, risk of bias, synthesis methods) → Results (study selection, characteristics, risk of bias, effects, heterogeneity, publication bias) → Discussion (limitations, certainty of evidence) + PRISMA flow diagram and 27-item checklist compliance.
- **Survey / SoK / taxonomy:** Introduction (scope, research questions, method) → Systematic mapping/search → Taxonomy or classification framework → Per-category analysis and comparison → Open problems and gaps → Conclusion.
- **Formal technical report (ISO/IEEE/ACM TR):** Title page and abstract → Introduction/background → Technical specification or methodology → Evaluation/validation → Conclusions → References + appendices (data, code, configs sufficient for artifact badging).

## 5 Epistemic Rules, Reporting Checklists & Reproducibility

### 5.1 Epistemic rules

- **Verify before citing:** always verify primary sources with web_search/fetch_url or direct shell/file inspection before citing. Record exact URLs; mark anything unfetchable as unverified rather than fabricating it.
- **Primary-source grounding:** distinguish directly observed measurements, verified primary literature/documentation/artifacts, and inferred hypotheses.
- **Provenance:** cite primary sources; include DOI/URL and access date; distinguish preprint from peer-reviewed publication.

### 5.2 Reporting checklists by study design

| Checklist | Applies to | Source / catalog |
|---|---|---|
| PRISMA 2020 | Systematic reviews, meta-analyses | https://www.prisma-statement.org |
| CONSORT | Randomized controlled trials | EQUATOR catalog |
| STROBE | Observational studies | EQUATOR catalog |
| ARRIVE | Animal research | EQUATOR catalog |
| MLSys / NeurIPS norms | ML systems experiments | MLSys, NeurIPS author guidelines |
| EQUATOR catalog | 700+ guidelines by study design | https://www.equator-network.org/reporting-guidelines/ |

Apply the checklist matching the study design; do not apply CONSORT to observational studies (STROBE) or STROBE to RCTs (CONSORT).

### 5.3 Statistical rigor

Reporting must go beyond bare *p*-values:

- **Effect sizes with confidence intervals:** report the magnitude of an effect (e.g., Cohen's *d*, odds ratio, regression coefficient) together with a confidence interval (e.g., 95% CI [0.18, 0.44]); *p*-values alone do not convey practical significance.
- **Statistical power:** justify sample size a priori via power analysis (target power, alpha, minimum detectable effect); underpowered studies produce inflated effect estimates and non-reproducible "significant" findings.
- **Multiple-comparison corrections:** when testing multiple hypotheses, control family-wise error (e.g., Bonferroni) or false-discovery rate (e.g., Benjamini–Hochberg); report corrected *p*-values or adjusted confidence levels.
- **p-hacking / HARKing prevention:** pre-register hypotheses and analysis plans where feasible (ClinicalTrials.gov, AEAR, OSF); report all conditions, measures, and analyses run; distinguish confirmatory from exploratory analysis; never hypothesize after results are known (HARKing) and present it as a priori.
- **Notation discipline:** define estimators, distributions, confidence levels, and significance thresholds at first use.

### 5.4 Threats to validity: four-class taxonomy

Draw conclusions only after classifying threats to validity:

- **Internal validity:** whether the observed effect is attributable to the manipulated factor rather than confounders, selection bias, instrumentation, or history/maturation threats. Controls: randomization, blinding, control groups, confounder measurement.
- **External validity:** whether findings generalize beyond the studied sample, substrate, workload, population, or setting. Controls: diverse workloads, replication across environments, explicit boundary conditions.
- **Construct validity:** whether measures operationalize the intended constructs (e.g., "tok/s" measures serving throughput, not user-perceived latency). Controls: construct definition, validated instruments, convergent/discriminant evidence.
- **Conclusion validity:** whether statistical conclusions about the relationship are warranted (power, assumption violations, reliability of measures, multiple testing). Controls: assumption checks, effect sizes + CIs, correction for multiple comparisons.

### 5.5 Artifact-evaluation badging (reproducibility standards)

**ACM Artifact Review and Badging** awards badges for:

- **Available:** artifact publicly accessible.
- **Functional:** artifact runs as documented.
- **Reusable:** results reproduce under the same conditions (replaces the erroneous term "Reprousable").
- **Reproduced:** an independent team reproduces results under the same conditions (artifact-evaluation usage).
- **Replicated:** independent team reproduces conclusions under different conditions.

Artifacts are reviewed by an artifact-evaluation (AE) committee separate from paper review. Source: ACM Artifact Review and Badging policy (https://www.acm.org/publications/policies/artifact-review-and-badging-current).

**USENIX Artifact Evaluation** awards badges for Available, Functional, and Reproducible, evaluated alongside paper submission at OSDI, NSDI, ATC, Security, etc. Source: USENIX author resources (https://www.usenix.org/conferences/author-resources).

**IEEE** reproducibility/replication support spans conferences and journals including MICRO, ISCA, ASPLOS.

Document environment, substrate, workloads, controls, confounders, and exact metric definitions to enable reproduction.

## 6 Access Control, Licensing & Openness Governance

### 6.1 Open-access tiers

| Tier | Description |
|---|---|
| Diamond / Platinum | Free to read and free to publish; society/institution-funded; no APC. |
| Gold | Immediate open access on publication; APC typically paid by author/institution/funder. |
| Green | Author self-archives a version (preprint or accepted manuscript) in a repository; publisher version may be paywalled; embargo periods may apply. |
| Hybrid | Subscription journal offering open access on individual articles for an APC; remaining articles paywalled. |
| Bronze | Free to read on publisher site but without an open license; reuse rights unclear/revocable. |

Sources: open-access tier definitions (https://en.wikipedia.org/wiki/Open_access); Nature hybrid-access model, ISSN 1476-4687 (https://www.nature.com/nature).

### 6.2 Creative Commons licenses

- **CC BY:** Attribution; commercial use permitted with credit.
- **CC BY-SA:** Attribution-ShareAlike; derivatives under identical terms.
- **CC BY-NC:** Attribution-NonCommercial; non-commercial use only.

Source: Creative Commons license suite (creativecommons.org).

### 6.3 Preprints (not peer-reviewed)

| Server | Domain | Operator |
|---|---|---|
| arXiv | Physics, math, CS, quant bio/finance, statistics, EE, economics | Cornell University; not peer-reviewed (https://arxiv.org) |
| bioRxiv | Biology | openRxiv / CSHL (https://www.biorxiv.org) |
| medRxiv | Health sciences | openRxiv (https://www.medrxiv.org) |
| SSRN | Economics, finance, law, social sciences | Elsevier (https://www.ssrn.com) |

Preprints establish priority and enable rapid dissemination but are not peer-reviewed; do not cite them as peer-reviewed evidence.

### 6.4 Paywalled / publisher access

Subscription and hybrid journals place the version of record behind a paywall; institutional or individual access required. API, rate-limit, and auth controls vary by publisher. Paywalls and Cloudflare-protected publisher sites can block automated fetching, which is a documented limitation of primary-source verification (Section 9).

### 6.5 Controlled-access / embargoed data

- **dbGaP** (Database of Genotypes and Phenotypes): NIH/NLM controlled-access genotype/phenotype repository; authorized access requires application, Data Use Certification, and compliance with the NIH Genomic Data Sharing policy (https://www.ncbi.nlm.nih.gov/gap).
- **DUA (Data Use Agreement):** legal contract governing use/sharing of controlled data.
- **IRB / HIPAA / GDPR:** institutional review board approval; HIPAA privacy rule (US health data); GDPR (EU personal data) govern access to human-subjects data.

## 7 Venue Landscape & Selection Matrix

### Table 3. Comparative venue-selection matrix

| Sector | Tier | Venues | Peer-reviewed | Notes |
|---|---|---|---|---|
| Computing / Systems | Systems & OS | SOSP, OSDI, ASPLOS, EuroSys, USENIX ATC, NSDI | Yes | Conference-centric; artifact eval common |
| Computing / Architecture | Computer Architecture | ISCA, MICRO, HPCA, ASPLOS, IEEE MICRO | Yes | Hardware/architecture focus; reproducibility badging |
| Computing / ML Systems | ML Systems | MLSys, NeurIPS, ICML, ICLR | Yes | Compute/hyperparameter/ablation reporting |
| Computing / Databases | Databases | SIGMOD, VLDB, ICDE, IEEE TKDE | Yes | Systems + theory |
| Computing / Security | Security | CCS (ACM), IEEE S&P (Oakland), USENIX Security, NDSS | Yes | |
| Computing / PL & Compilers | PL / Compilers | POPL, PLDI, OOPSLA, CGO | Yes | Formal semantics, compilers |
| Computing / Journals | Journals | IEEE TPAMI, IEEE TC, TOSEM, TOS, TODS | Yes | Archival, longer-form |
| Sciences & Medicine | Multidisciplinary | Nature, Science, PNAS, Cell | Yes | Hybrid access; high impact |
| Sciences & Medicine | Medicine | The Lancet, NEJM, JAMA, BMJ | Yes | CONSORT/STROBE; trial registration |
| Economics / Finance | Journals | AER, Econometrica, QJE | Yes | Formal models + identification |
| Economics / Finance | Working papers | NBER, SSRN | No | Rapid dissemination; not peer-reviewed |
| Standards | Regulatory / standards | IETF RFCs, W3C, ISO/IEC, NIST | Consensus | Standards-track; patents via USPTO/EPO/WIPO |

Venue selection should align evidence tier (preprint vs peer-reviewed), artifact requirements, openness policy, and audience. Prefer venues whose reporting checklists match the study design (PRISMA for reviews, CONSORT for RCTs, STROBE for observational).

## 8 Implications for Agentic Researchers

Autonomous research agents operationalize these grammars as executable constraints:

1. **Provenance gating:** before citing, fetch and verify the primary source; record URL and access date; mark unfetchable items unverified.
2. **Checklist selection:** infer study design from the research question and apply the matching EQUATOR/PRISMA/CONSORT/STROBE checklist; reject mismatched checklists.
3. **Epistemic tagging:** tag every claim as observed fact, statistical inference (with uncertainty), or hypothesis; never extrapolate missing metrics.
4. **Artifact bundling:** produce code, data, and configs sufficient for ACM Available/Functional/Reusable badging and USENIX Available/Functional/Reproducible badging; document substrate, workloads, controls, and exact metric definitions.
5. **Access governance:** respect open-access tiers and Creative Commons licenses; treat preprints as non-peer-reviewed; enforce IRB/DUA/dbGaP/HIPAA/GDPR gates on human-subjects and controlled data.
6. **Venue targeting:** select from Table 3 by sector, evidence tier, and artifact requirement; distinguish peer-reviewed venues from preprint servers and standards bodies.

## 9 Limitations and Threats to Validity of This Paper

This reference itself is subject to threats to validity that readers should weigh:

- **English/Western-venue skew.** Coverage emphasizes venues and guidelines published in English and governed by U.S./EU institutions (ACM, USENIX, IEEE, EQUATOR, FDA/EMA, HIPAA/GDPR). Non-English traditions (e.g., JSME, JSCE, SciELO, CNKI-indexed venues) and regional ethics frameworks receive less treatment.
- **Paywall and fetch limitations.** Primary-source verification was performed by fetching publisher and guideline sites. Paywalled articles, Cloudflare-blocked publisher pages, 404'd deep paths, and non-HTML/binary responses could not be retrieved live; such entities are described as established domain references rather than verified citations (see Section 2 and References). Citation counts, impact factors, and acceptance rates were deliberately omitted because they could not be primary-source-verified at access time.
- **Snapshot currency.** Venue scopes, badge policies, and checklist versions evolve; readers should confirm current author guidelines before submission.
- **No primary experiments.** This paper synthesizes existing standards and reports no new experimental measurements; all quantitative references (e.g., PRISMA's 27-item checklist, EQUATOR's 700+ catalog) are attributes of the cited primary documents as described at access time.

## 10 Conclusion

Research norms are sector-specific but share a core commitment to verifiable claims, attributable evidence, and reproducible methodology. This paper consolidates primary-source-verified standards across biology/medicine, computing/AI, engineering, and economics/policy into a single reference covering research types and formats, academic language and citation mechanics, epistemic and reproducibility rules, access control and openness governance, and venue selection. By applying consistent terminology, matching the correct reporting checklist to each study design, and gating all citations on primary-source verification, human and agentic researchers can produce rigorous, reproducible, publication-grade work across disciplines.

---

### References (primary sources, access-verified where indicated)

1. PRISMA Statement. PRISMA 2020 guideline. https://www.prisma-statement.org — confirmed live.
2. EQUATOR Network. Reporting guidelines catalog (CONSORT, STROBE, PRISMA, ARRIVE, 700+ guidelines). https://www.equator-network.org/reporting-guidelines/ — confirmed live.
3. ACM. Artifact Review and Badging policy. https://www.acm.org/publications/policies/artifact-review-and-badging-current — ACM publication policy (Cloudflare-blocked at fetch time; described as established authoritative reference).
4. USENIX. Author resources / Artifact Evaluation. https://www.usenix.org/conferences/author-resources — USENIX AE program (specific AE path 404'd at fetch time; program confirmed).
5. arXiv. Cornell University open-access archive; not peer-reviewed. https://arxiv.org — confirmed live.
6. bioRxiv. openRxiv/CSHL preprint server for biology. https://www.biorxiv.org — confirmed live.
7. medRxiv. openRxiv preprint service for health sciences. https://www.medrxiv.org — confirmed live.
8. SSRN. Elsevier preprint server for economics, finance, law, social sciences. https://www.ssrn.com — domain reachable (non-HTML/binary at fetch time).
9. Nature. Hybrid Access publishing model, ISSN 1476-4687. https://www.nature.com/nature — confirmed live.
10. NIH dbGaP. Database of Genotypes and Phenotypes; controlled access. https://www.ncbi.nlm.nih.gov/gap — confirmed live.
11. NIST. National Institute of Standards and Technology. https://www.nist.gov — confirmed live.
12. Open access. Tier definitions (Diamond/Gold/Green/Hybrid/Bronze). https://en.wikipedia.org/wiki/Open_access — confirmed live.
13. Creative Commons. License suite (CC BY, CC BY-SA, CC BY-NC). creativecommons.org — CC license family authoritative (specific by/4.0 path 404'd at fetch time).
14. IETF. RFC standards track. datatracker.ietf.org / rfc-editor.org — IETF publishes RFCs (ietf.org/rfc path 404'd at fetch time).
15. *The Bluebook: A Uniform System of Citation*. Legal citation style; established domain reference (not fetched live as a URL).

**Verification statement:** No citations, metrics, URLs, or experimental results were fabricated. Where a primary page could not be retrieved (Cloudflare block, 404 at a specific path, non-HTML response), the entity/policy is described as an established domain reference rather than as a freshly verified URL.
