# AgreeWise: usage tutorial video (outline and script)

The course asks for a **software usage tutorial**, due Thu, Dec 10, 2026 on Illinois Media Space,
with the link added to our TextData post. Half of its 20% is for completion, and the other half
is based on the graders **testing the software**. So the video should show, step by step, how
to install and run AgreeWise, not just what it does.

Target length: **7–9 minutes**. Suggested split, so that every member presents a part:

| Part | Content | Time | Suggested presenter |
|---|---|---|---|
| 1 | Introduction, setup and the PrivacyQA corpus | 0:00–2:30 | Jianrui Zhang |
| 2 | Comparing lexical, dense and hybrid search in the app | 2:30–6:00 | Liwei Liu |
| 3 | Command line, implementation and evaluation | 6:00–8:30 | Bochun Yuan |

## Before recording

- Run every setup step once beforehand, so the models are already downloaded (the first
  download takes a while and is not worth showing in full).
- Start the app (`python -m streamlit run app.py`) and wait until it has loaded.
- Use a large font in the terminal and zoom the browser to about 125%.
- Have this script open on a second screen.
- Check the example answers below once more before recording; they were checked again on Dec 5,
  2026 with the parameters in `results/`. Sentence numbers count from 1, as in the app.

## Part 1: Introduction and setup (0:00–2:30)

**Show:** the README on GitHub.

**Say:** "AgreeWise answers plain-language questions about mobile-app privacy policies. You ask
something like 'Will this app share my location with advertisers?', and it finds the clauses in
the policy that answer it, even when the policy uses different words, such as 'disclose
geolocation data to marketing partners'. It also tells you when the policy does not address the
question at all. We built it for CS 410 on the PrivacyQA dataset: 35 app privacy policies and
1,750 questions with expert answers. Jianrui built the data loader and BM25 search. Liwei
implemented dense search, hybrid ranking and the threshold for unanswered questions. Bochun
integrated these methods into the app and command line and evaluated them on the test set."

**Show:** a terminal. Type each command; cut the waiting time in editing.

```bash
git clone https://github.com/JerryLove77/AgreeWise.git
cd AgreeWise
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_privacyqa.py
python scripts/build_corpus.py
```

**Say:** "We need Python 3.9 or newer. We create a virtual environment and install the
requirements, including pandas for the PrivacyQA loader, sentence-transformers for the embeddings
and Streamlit for the app. The
download script fetches PrivacyQA from a fixed version of its authors' GitHub repository, about
85 MB, and verifies every file's checksum; build_corpus checks the files and splits every policy into passages. The tuned parameters are
already in the results folder, so this is all you need before starting the app. The README also
lists the scripts that re-tune and re-evaluate everything."

**Show:** the statistics printed by `build_corpus.py` for two seconds.

## Part 2: Using the app (2:30–6:00)

```bash
python -m streamlit run app.py
```

**Say:** "The app opens in the browser at localhost:8501. The first start takes about ten
seconds while the language model loads."

1. **A question that is answered.** Choose *23andMe*. Type *Will you share my genetic data with
   insurance companies?* and press Enter.
   - Expected: green "Relevant clauses found". Result 2 (sentence 118): "However we will not share
     Individual-level Genetic Information or Self-Reported Information with any third party
     without your consent."
   - **Say:** "The green box means the policy addresses the question. Below are the passages,
     ranked, with their position in the policy. Highlighted words match the question; 'sharing'
     matches 'share' because we stem words."

2. **Meaning, not just words.** Open *Example questions*, choose *is my data anonymized?*.
   - Expected: result 1 (sentence 2) is "De-identified Information: information that has been
     stripped of your Registration Information … also known as pseudonymized information", marked
     ⭐ expert-labeled relevant.
   - **Say:** "Example questions come from the dataset, so we can compare with the experts: the
     star means experts marked this passage relevant. Only 'data' is highlighted; the match on
     'anonymized' versus 'de-identified' comes from the sentence embeddings."

3. **Why combine two methods.** Stay on the same question. Open the sidebar (click `>` at the
   top left if it is hidden).
   - Set *Retrieval method* to **BM25**. Expected: yellow "No relevant clause found", and the top
     result (sentence 326) is a link to the EU's data-protection authorities, which shares only the
     word "data" with the question.
   - Switch back to **Hybrid (RRF)**. Expected: green again, with sentence 2 ("De-identified
     Information …", ⭐) first.
   - **Say:** "BM25 only matches words. The question and the right answer share just 'data', so
     BM25 misses the answer and even concludes that the policy does not address the question. The
     hybrid adds a sentence-embedding model and fuses the two rankings, so it finds the passage
     that says the same thing in other words. In our evaluation the hybrid is significantly better
     than BM25 on every metric."
   - Optionally switch *Passages* to *Paragraph* to show three-sentence windows, and open
     *Surrounding text* and *Read the full policy*.

4. **A question the policy does not answer.** Choose *Fiverr*. Type *What is your refund policy
   for gigs?*
   - Expected: yellow "No relevant clause found". Open *How was this decided?*.
   - **Say:** "The privacy policy does not talk about refunds, and AgreeWise says so. It compares
     how close the best passage is to the question with a threshold tuned on the training
     questions. It still shows the closest passages, because this decision is wrong about a
     quarter of the time."
   - Optionally, type *Will you share my location with advertisers?*. Expected: "No relevant clause
     found" with a **Close call** note, because the score is right at the threshold (0.47591
     against 0.47592 in *How was this decided?*). **Say:** "When the score is this close to the
     threshold, the app warns that the decision is less reliable."

## Part 3: Command line, how it works, results (6:00–8:30)

**Show:** the terminal.

```bash
python scripts/search.py --policy fiverr "Do you sell my data to insurance companies?"
```

- Expected: "Relevant clauses found", top sentence "We do not sell or rent your personal information to
  third parties for their direct marketing purposes without your explicit consent."
- **Say:** "The same system is available from the command line, which is handy for scripting."

**Show:** the "How it works" diagram in the README.

**Say:** "Each policy is split into sentences. BM25 ranks them by shared words, with an inverted
index and the Porter stemmer we implemented. A pretrained sentence-embedding model ranks them by
meaning. Reciprocal Rank Fusion combines the two rankings. Separately, the best embedding
similarity decides whether to answer 'not found'. All parameters were tuned on the training
questions only."

**Show:** `results/evaluation.md`, section 1 (sentence passages, majority rule) and section 4
(shared terms).

**Say:** "On the test questions, nDCG@10 goes from 0.25 for BM25 to 0.31 for the hybrid, a
statistically significant gain. The biggest difference is on questions that share no word with
the answer: about a quarter of them. There BM25 scores almost zero, and dense retrieval does much
better. Limitations: the 'not found' decision is wrong about a quarter of the time, and the
policies are the 2019 versions from the dataset."

**Close:** "The code, documentation and full results are on GitHub; the link is in our TextData
post. Thanks for watching."

## After recording

- Upload to Illinois Media Space and copy the share link.
- Add the GitHub link and the Media Space link to our TextData post, then add the `#report`
  hashtag (both links are due Thu, Dec 10, 2026).
