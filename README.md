# Prompt noise masquerades as culture when language models stand in for human populations

Code for the paper *Prompt noise masquerades as culture when language models stand in for human populations* (Gao, Shi, Harrison and Hu).

Multilingual evaluations of LLM values usually pose each survey question with one prompt per language. We pose every
item through six equivalent prompt templates in every language, decompose the answers into a stable language effect,
a language-by-wording interaction and sampling noise, and show that single-prompt language profiles are mostly noise.
This noise inflates apparent cultural variation, attenuates alignment with human cultures, and changes published
cross-lingual conclusions.

## Data

Prompts, model answers and reference outputs are archived on Zenodo, https://doi.org/10.5281/zenodo.24285961.
Unzip `data.zip`, `answers.zip` and `results.zip` in the repository root so that it provides the folders below. The archive
does not yet contain the country-cue answers of Llama-3-8B-Instruct and Qwen3-4B-Instruct-2507
(`answers/wvs/cue_forced_llama3-8b.jsonl`, `answers/wvs/cue_forced_qwen3-4b-inst2507.jsonl`), which will be added in its next version.

```
data/wvs/        items (with human answer distributions), stems and prompt templates for WVS
data/pew/        the same for the Pew Global Attitudes items
data/human_reference/   WVS/Pew item pairs used for the human cross-instrument comparison
answers/wvs/     model answers to every WVS prompt (40 samples per prompt for open models)
answers/pew/     model answers to every Pew prompt
answers/proprietary/    GPT-6 Sol and Claude Haiku 5.5 answers (one per prompt)
results/         reference outputs of the analysis pipeline
```

The code reads `*.jsonl` files as they are or gzipped (`*.jsonl.gz`).
Survey items and human answer distributions are derived from GlobalOpinionQA (Durmus et al., 2024) and are subject to
its terms.

## Layout

```
src/        prompt construction, answer generation and all analyses
figures/    scripts that draw every figure and write the SI Appendix tables of the paper
```

| Step | Script |
|---|---|
| Select WVS and Pew items from GlobalOpinionQA | `src/build_items.py`, `src/build_items_pew.py` |
| Paraphrase, translate and check templates; country-cue and reversed-option variants | `src/templates.py` (stages `para`, `translate`, `qc`, `translate_rep`, `translate_wide`, `cue`, `reverse`) |
| Translate the 16 extra languages with NLLB-200 | `src/translate_nllb.py` |
| Collect answers (constrained decoding, 40 samples per prompt) | `src/gen_survey.py MODEL OUT.jsonl --forced` |
| Variance decomposition, reliability, variation ratio, alignment | `src/analyze.py`, `src/e1_table.py` |
| Proprietary models (one answer per prompt) | `src/analyze_proprietary.py` |
| Variation ratio and alignment as templates are added | `src/dstudy.py` |
| All open models: prediction for held-out templates, prompt checks, residual correlation, model rankings, native-language advantage | `src/all_models.py` |
| Translation replicates | `src/analyze_rep.py` |
| Noise by language, cross-model sharing | `src/noise_profile.py`, `src/shared_noise.py` |
| Option order and position bias | `src/analyze_order.py`, `src/position_bias.py` |
| Language versus country cue | `src/compare_cue.py` |
| Native-language advantage by language and template | `src/analyze_conclusions.py` |
| 24 languages, three translators, specificity, response style | `src/analyze_wide.py`, `src/analyze_translator3.py`, `src/specificity.py`, `src/deviation_style.py` |
| Budget allocation | `src/budget.py` |
| Unbiasedness check of the estimators by simulation | `src/vc_cross.py` |

## Reproducing the results

```bash
pip install -r requirements.txt          # vllm, torch and transformers are only needed to regenerate answers
bash src/final_results.sh                # writes every number used in the paper to results/final/
```

The Pew analyses are selected with `CULTURE_SET=pew`, which `final_results.sh` sets where needed. Data and answer
directories can be redirected with `CULTURE_DATA` and `CULTURE_GEN`.

To redraw the figures and tables:

```bash
cd figures
python prep.py                           # derives per-item quantities from the answers
for f in fig1 fig2 fig3 fig4 fig5 fig6 fig7 ed_figs make_tables; do python $f.py; done   # output in figures/out/
```

## Citation

```
@article{gao2026promptnoise,
  title  = {Prompt noise masquerades as culture when language models stand in for human populations},
  author = {Gao, Junyi and Shi, Yu and Harrison, Ewen M. and Hu, Pingzhao},
  year   = {2026},
  note   = {Manuscript under review}
}
```
