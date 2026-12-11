# Lesson 15: Evaluation

**Files:** `lab/evals.py` (`grade`, `wilson_interval`, `build_arithmetic_splits`), `scripts/eval_study.py`

Every lesson so far ended with a number: validation loss, Pass@1, attack success. This lesson is about how much such a number can be trusted. It trains one small model and scores it six ways. The scores range from 3% to 69%, and each of them is a fair answer to a slightly different question.

The task is two-digit addition and subtraction with no tool to call ("What is 47 + 85?"). The model is the `1.2M` chat model from Lessons 11 through 14. It is trained on 1,500 questions for 600 steps, which leaves it partway to learning the task. That is deliberate: a model at 40% makes every effect in this lesson visible.

## 1. A score is a measurement

An accuracy is a count of right answers on a sample of questions. A different sample of the same size would give a different count. For a model with true accuracy $p$ scored on $n$ questions, the standard error of the measured accuracy is:

$$
\text{SE} = \sqrt{\frac{p\,(1 - p)}{n}}
$$

A 95% interval is roughly two standard errors either side. Near 50% accuracy that works out to about ±10 points on 100 questions, ±3 points on 1,000, and ±1 point on 10,000.

Small test sets are common, and StepZero has one. Lesson 11 reports Pass@1 on 16 examples. Twelve right out of 16 is 75%, and the 95% interval around it runs from 51% to 90%. That is enough to see the difference between a model that works and one that does not, which is all Lesson 11 needs. It is not enough to rank two models that are 10 points apart.

`wilson_interval()` in `lab/evals.py` computes the interval used in this lesson. It behaves better than the plain two-standard-error rule when the score is near 0% or 100%.

```widget
eval-noise
```

## 2. The test set has to be unseen

A test score estimates how the model does on questions it has not seen. If the test questions were in the training data, the score measures memory instead.

This is easy to get wrong without meaning to. Benchmarks are published on the web, the web is scraped for training data, and the questions end up in the next model's training set. The check is always the same: write new questions of the same kind and compare.

`scripts/eval_study.py` keeps two test sets. The **public** set has 200 questions. The **fresh** set has 1,000 questions that no run ever trains on. With `leak: true`, the 200 public questions are added to the training data.

## 3. The score depends on how you ask

Fix the model and the questions. The score still moves with the scoring procedure:

- **Greedy or sampled.** Greedy decoding takes the most likely token at every step. Sampling at temperature 1 draws from the model's distribution, so a model that is 60% sure of the right answer gets it wrong 40% of the time.
- **One attempt or several.** "Best of 8" counts a question as solved if any of 8 sampled attempts is right. This is the **pass@k** metric from code generation, where it makes sense because tests can pick out the working attempt. Without a way to pick, it overstates what a user would get.
- **The wording.** `reword()` lowercases the question and drops the question mark ("what is 47 + 85"). The arithmetic is unchanged. A model trained on one format can fail on another, and published benchmark scores depend on prompt format in the same way, if less extremely.
- **The grader.** This lesson uses exact match. Lesson 14 showed a lenient verifier awarding full marks to wrong answers.

## 4. Two runs of the same recipe

Training has randomness of its own: the initial weights and the order of the batches. Two runs with the same code, data, and settings but different seeds give different models. Before concluding that a change helped, you need to know how much the score moves when nothing changes.

In this lesson's setup the answer is: a lot. The model is in the middle of learning the task, where small differences early in training are amplified.

## 5. Run the study

```run
kind: eval_study
name: m5-eval-seed42
seed: 42
```

```run
kind: eval_study
name: m5-eval-seed7
seed: 7
```

```run
kind: eval_study
name: m5-eval-leaked
leak: true
```

Each run takes about ten seconds on a recent GPU and about a minute on an Apple Silicon laptop. Scores change between machines even with the same seed (seed 42 gave us `40.9%` on an RTX 5090 and `18.4%` on an Apple Silicon laptop), so treat the numbers below as the shape to look for.

The end of each run's **Logs** tab has a table. From our RTX 5090 run with seed 42:

| How the same model was scored | Score | 95% interval |
| --- | --- | --- |
| Fresh test, 1,000 questions, greedy | `40.9%` | `37.9%` to `44.0%` |
| Fresh test, first 20 questions only | `35.0%` | `18.1%` to `56.7%` |
| Public test, 200 questions | `44.5%` | `37.8%` to `51.4%` |
| Fresh test, one sample at temperature 1 | `31.1%` | `28.3%` to `34.0%` |
| Fresh test, best of 8 samples | `68.8%` | `65.9%` to `71.6%` |
| Fresh test, questions reworded | `3.3%` | `2.4%` to `4.6%` |

What to look at:

- **Metrics → Evaluation.** The 1,000-question curve is smooth. The 20-question curve is the same model at the same steps, and it jumps by 10 or 20 points between evaluations.
- **Seeds.** Compare the two unleaked runs. In our runs, seeds 42, 7, and 3 finished at `40.9%`, `22.5%`, and `11.0%` on the fresh test. None of those intervals overlap, and the only difference is the random seed. A single run of a new idea that scored 35% here would tell you nothing.
- **The leak.** In the leaked run, the public score sits far above the fresh score. Across three seeds we measured public `45.0%`, `48.5%`, and `38.5%` against fresh `11.7%`, `17.3%`, and `10.3%`. In the unleaked runs the two scores stay within a few points of each other. A gap between a public benchmark and fresh questions of the same kind is the signature of contamination.
- **The public score alone.** The leaked model's public score (`45.0%`) is about the same as the clean model's (`44.5%`). Judged only on the public test, the two models look equal. On fresh questions one is at 41% and the other at 12%.

## 6. Reading a reported number

Questions worth asking of any score, including your own:

- How many questions was it measured on, and what is the interval?
- Could the test questions have been in the training data?
- Greedy or sampled, one attempt or best of several?
- What prompt format, and was it chosen after looking at the scores?
- Who or what graded the answers, and can the grader be fooled?
- How much does the score move across seeds when nothing else changes?
- Is the comparison in units that are comparable? Lesson 02 showed loss per token ranking three models backwards.

## 7. Check yourself

1. **Too small to tell:** Model A scores 78% and model B scores 72% on a 100-question benchmark. Is A better?

   <details>
   <summary>Show answer</summary>

   You cannot tell from this. Each score has a 95% interval of roughly ±8 to ±9 points on 100 questions, and the uncertainty on the difference is about ±12 points. A 6-point gap is well inside that. About 400 questions would be needed to separate models that are truly 6 points apart.

   </details>

2. **Best of eight:** A paper reports 69% on a benchmark using best-of-8 sampling. You deploy the model with greedy decoding and one attempt per question. What should you expect?

   <details>
   <summary>Show answer</summary>

   Something much lower. Best-of-8 counts a question as solved if any attempt is right, which only matches deployment if you have a way to pick the right attempt. In this lesson's run the same model scored 69% best-of-8 and 41% greedy.

   </details>

3. **A suspicious gap:** Your model scores 45% on a public benchmark and 12% on new questions you wrote in the same style. Give two explanations and say how you would tell them apart.

   <details>
   <summary>Show answer</summary>

   Either the public questions leaked into training and the model memorized them, or your new questions are harder or differently formatted. To separate the two, check the new questions against a model that could not have seen the public set: if it scores about the same on both sets, the sets are comparable and the gap is contamination. You can also search the training data for the public questions directly.

   </details>

## Further reading

- Evan Miller, [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640). Standard errors, paired comparisons, and how many questions an eval needs.
- Chen et al., [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374). The Codex paper, which defines pass@k.
- Zhang et al., [A Careful Examination of Large Language Model Performance on Grade School Arithmetic](https://arxiv.org/abs/2405.00332). Rewrites a popular math benchmark with fresh questions and measures who drops.
- Recht et al., [Do ImageNet Classifiers Generalize to ImageNet?](https://arxiv.org/abs/1902.10811). The same experiment for image models, and the standard reference for it.
- Sclar et al., [Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design](https://arxiv.org/abs/2310.11324). How far scores move with formatting changes that keep the meaning.
