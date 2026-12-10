# AgreeWise: Answering Plain-Language Questions over Privacy Policies

**Team Members:** Bochun Yuan (bochuny2), Jianrui Zhang (jerry12), Liwei Liu (liweil4)
**Project Coordinator:** Bochun Yuan (bochuny2)

## Project Description

### Problem and motivation

Privacy policies have real legal effect on how personal data is collected and shared, yet almost no one reads them. When users do have a concern, they ask it in everyday language, such as "Will this app share my location with advertisers?" The policy, however, may say "we may disclose geolocation data to our marketing partners." Keyword search (Ctrl+F) fails on this vocabulary gap. In addition, many user questions are simply not addressed by the policy, and a useful tool should say so instead of returning a misleading passage.

### Proposed approach

We will use the public PrivacyQA dataset, which contains about 1,750 user questions about mobile app privacy policies along with expert-annotated answer sentences, including questions that cannot be answered from the policy. Policies will be segmented into sentence-level and paragraph-level passages, and we will compare how segmentation granularity affects retrieval.

We will implement and compare four retrieval approaches:

1. A BM25 baseline over an inverted index.
2. BM25 with pseudo-relevance feedback (PRF), which expands the user's question with terms from the top-ranked passages to bridge the gap between everyday and legal wording.
3. Dense retrieval with pretrained sentence embeddings.
4. A hybrid method combining lexical and dense results with Reciprocal Rank Fusion (RRF).

We will also tune a score threshold so the system can return "No relevant clause found" for unanswerable questions.

Optional extensions, if time allows: (a) a legal-to-plain-language term map built from the OPP-115 corpus (e.g., "share" → disclose, third parties, affiliates) as an additional query expansion method, compared against PRF; (b) an LLM that generates a one-sentence plain-English explanation grounded in the top passage, while the original policy text is always shown.

### Tool

A Streamlit web interface where a user selects an app's privacy policy, types a question, and sees ranked passages with highlighted text, relevance scores, and an answerability indicator.

### Difference from existing approaches

Unlike category-based clause finders, our system accepts free-form user questions. Our core research question is how much query expansion and semantic retrieval close the vocabulary gap between users and legal text, and whether the system can reliably recognize when a policy does not answer a question.

### Evaluation

Using PrivacyQA's expert annotations as relevance judgments and its official train/test split, we will report MRR, nDCG@10, and Recall@5 for each method and segmentation setting. For unanswerable questions, we will report precision, recall, and F1 of the "not found" decision. We will also analyze failure cases by question type, such as vague questions or questions that use terms absent from the policy.

**Note on the evaluation setting:** following PrivacyQA, retrieval is performed within a single app's privacy policy, so each question has a candidate pool of only one to two hundred sentences. Absolute scores such as Recall@5 and nDCG@10 may therefore be higher than in large-collection search. We will state this setting clearly in our report and focus our conclusions on the relative differences between methods rather than on absolute values.

### Expected outcome

A working prototype that helps users find the parts of a privacy policy relevant to their concerns, and an empirical comparison showing which retrieval and expansion techniques best handle the gap between everyday and legal language.

## Work Plan

Our team will work collaboratively at every stage so that each member understands the full system and its progress. All three members contribute to every phase, and all code is shared through one GitHub repository where every pull request is reviewed by at least one other member. We will hold a weekly sync meeting to review progress, discuss results, and assign the next tasks. To keep responsibilities clear, each phase has one lead who plans the phase's tasks, integrates the work, and reports progress at the weekly meeting.

- **Phase 1: Data preparation and indexing.** Lead: [Member 1 Name]. Load PrivacyQA, segment policies into sentence- and paragraph-level passages, link expert annotations to passages, and build the inverted index.
- **Phase 2: Lexical retrieval.** Lead: [Member 2 Name]. Implement the BM25 baseline and pseudo-relevance feedback, and tune their parameters on the training split.
- **Phase 3: Semantic and hybrid retrieval.** Lead: [Member 3 Name]. Implement embedding search, RRF fusion, and the answerability threshold.
- **Phase 4: Evaluation and error analysis.** Lead: [Member 1 Name]. Build the evaluation scripts, run all metrics, compare methods, and coordinate the team's joint review of failure cases.
- **Phase 5: Interface and delivery.** Lead: [Member 2 Name] (interface) and [Member 3 Name] (documentation and presentation). Build the Streamlit interface, write documentation, and prepare the presentation.
- **Optional extensions** (OPP-115 term map, LLM explanation): taken on by whichever member finishes their lead work first, after the core system and evaluation are complete.
