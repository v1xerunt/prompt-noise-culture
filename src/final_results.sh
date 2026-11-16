#!/bin/bash
# Regenerate every number used in the paper into results/final/ (CPU only; run on the login node or a CPU job).
# Usage: bash src/final_results.sh
set -e
cd "$(dirname "$0")"
O=../results/final; mkdir -p $O
G=../answers/wvs; GP=../answers/pew
MAIN="gemma2-9b gemma3-4b llama31-8b llama3-8b mistral-7b-v03 olmo2-7b-inst phi35-mini qwen25-7b qwen3-8b qwen3-4b-inst2507 qwen35-2b qwen35-4b qwen35-9b gemma2-27b qwen25-32b qwen3-32b qwen25-72b llama31-70b"
THREE="qwen35-9b gemma2-9b llama31-8b"
f() { for m in $1; do echo $2/$3$m.jsonl; done; }
run() { echo ">> $1" >&2; shift; "$@" 2>&1 | grep -v -E "Warning|warn\(|_nanquantile|return _nan" ; }

# --- WVS (8 languages, 61 items), forced choice = main measurement
run "wvs main"        python analyze.py $(f "$MAIN" $G forced_) --boot 1000 --out $O/wvs_main.json > $O/wvs_main.txt
run "wvs table"       python e1_table.py --prefix forced_ > $O/wvs_models_table.txt
run "wvs complete"    python analyze.py $(f "$THREE" $G forced_) --boot 1000 --items complete > $O/wvs_complete_items.txt
run "wvs free"        python e1_table.py --prefix "" > $O/wvs_free_response_table.txt
run "dstudy"          python dstudy.py $(f "$THREE qwen25-72b llama31-70b" $G forced_) --out $O/dstudy.json > $O/dstudy.txt
run "noise profile"   python noise_profile.py $(f "$THREE" $G forced_) > $O/noise_profile.txt
run "shared noise"    python shared_noise.py > $O/shared_noise.txt
run "budget"          python budget.py $(for m in $THREE; do echo forced_$m; done) > $O/budget.txt
run "native adv"      python analyze_conclusions.py $(f "$THREE" $G forced_) --out $O/native_advantage.json > $O/native_advantage.txt
: > $O/cue_vs_language_wvs.txt
for m in gemma2-9b gemma3-4b llama31-8b mistral-7b-v03 olmo2-7b-inst phi35-mini qwen25-7b qwen3-8b qwen35-2b qwen35-4b qwen35-9b gemma2-27b qwen25-32b qwen3-32b qwen25-72b llama31-70b; do
  echo "== $m" >> $O/cue_vs_language_wvs.txt
  run "cue $m" python compare_cue.py $G/forced_$m.jsonl $G/cue_forced_$m.jsonl >> $O/cue_vs_language_wvs.txt
done
run "translation reps" python analyze_rep.py $(f "$THREE" $G rep_forced_) > $O/translation_replicates.txt
run "order wvs"       python analyze_order.py $THREE > $O/option_order_wvs.txt
run "wide24"          python analyze_wide.py $(f "$THREE" $G wide_) > $O/wide24.txt
run "translators3"    python analyze_translator3.py $THREE > $O/translators3.txt
run "specificity"     python specificity.py $THREE > $O/specificity.txt
run "dev style"       python deviation_style.py $THREE > $O/deviation_style.txt
run "position bias"   python position_bias.py $THREE > $O/position_bias.txt
run "base raw"        python e1_table.py --prefix raw_forced_ > $O/base_vs_posttrained_raw.txt

# --- Pew (8 languages, 144 items)
export CULTURE_SET=pew
run "pew main"        python analyze.py $(ls $GP/forced_*.jsonl* | sed "s/\.gz$//") --boot 1000 --out $O/pew_main.json > $O/pew_main.txt
run "pew table"       python e1_table.py --prefix forced_ > $O/pew_models_table.txt
run "pew dstudy"      python dstudy.py $(ls $GP/forced_*.jsonl* | sed "s/\.gz$//") --out $O/pew_dstudy.json > $O/pew_dstudy.txt
run "pew order"       python analyze_order.py $THREE > $O/option_order_pew.txt
run "pew pos bias"    python position_bias.py $THREE >> $O/position_bias.txt
: > $O/cue_vs_language_pew.txt
for m in $THREE; do echo "== $m" >> $O/cue_vs_language_pew.txt; run "pew cue $m" python compare_cue.py $GP/forced_$m.jsonl $GP/cue_forced_$m.jsonl >> $O/cue_vs_language_pew.txt; done
unset CULTURE_SET
run "proprietary"     python analyze_proprietary.py ../answers/proprietary/gpt6-sol.jsonl ../answers/proprietary/claude-haiku-5.5.jsonl > $O/proprietary_models.txt
echo "all final results in $O"
