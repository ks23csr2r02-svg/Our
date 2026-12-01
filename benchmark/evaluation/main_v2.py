"""
Main loop — PA, merge, and split queries with LogStore.
Review session pops one query at a time so budget is never
wasted on queries made redundant by earlier answers.
"""
import json
import os
import re
import math
from load_file import generate_logformat_regex, log_to_dataframe, benchmark_settings
from matplotlib.pylab import record
from evaluation_epas import evaluate
from query_pool        import QueryPool
from pa_fixer          import PAFixer
from merge_detector    import MergeDetector
from split_detector    import SplitDetector
from ground_truth_store import GroundTruthStore
from log_store         import LogStore
from run_statistical_parser_v2 import run_statistical_parser
from PIPLUP            import LogParser
from review_session_for_prompt_test import run_review_session
# from codecarbon import EmissionsTracker
import string
from post_process import correct_single_template
from llm_template_generator import get_token_usage
import pandas as pd
import csv
import sys
import time
from collections import Counter, defaultdict
from template_info import TemplateManager
from preprocessing1 import preprocess
# ──────────────────────────────────────────────────────────────────────
file_path = sys.argv[1]
number = int(sys.argv[2]) 
in_budget = int(sys.argv[3])
dataset_name = os.path.basename(os.path.dirname(os.path.abspath(file_path)))
csv_path        = f"{file_path}"
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
else:
    print("file not found")
    setting = benchmark_settings[dataset_name]
    log_file = setting['log_file']
    headers, regex = generate_logformat_regex(setting['log_format'])
    folder = "/".join(file_path.split("/")[:4])
    df = log_to_dataframe(os.path.join(folder,log_file), regex, headers, setting['log_format'])

# ─── settings ───────────────────────────────────────────────────────────────────
Is_with_Labels = False
Is_Full = True
Is_with_Review = False
initial_samples_path = os.path.abspath(os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "Datasets",
    "full_dataset",
    # "samples",
    "Samples_new_weights",
    # "samples_csl",
    dataset_name,
    "32shot.json",
    # "sampled_sim_32.json",
))
destination_folder="Result_PIPLUP_Batch_br=2_with_Our_labels"
tempary_files = f"{destination_folder}/Piplup_temp"
statistics_file = f"{destination_folder}/Statistics"
groundtruth = file_path #currently ground truth is same as input
ground_truth_store = GroundTruthStore(groundtruth)
nooflogs =  df.shape[0]
print(f"Total logs in dataset: {nooflogs}")
# input()
name = dataset_name
if Is_Full:
    number= df.shape[0] #represents whole dataset size
if not os.path.exists(tempary_files):
    os.makedirs(tempary_files)
if not os.path.exists(statistics_file):
    os.makedirs(statistics_file)

# ─── Config ───────────────────────────────────────────────────────────────────
WINDOW_SIZE           = number
REVIEW_INTERVAL       = 2
TOTAL_BUDGET          = in_budget
CONSECUTIVE_THRESHOLD = 1
MIN_LOG_COUNT         = 1
EDIT_SIMILARITY_THRESHOLD = 0.5

# Merge detection
MIN_LOGS_FOR_MERGE    = 2
CARDINALITY_CAP       = 5
MIN_SUBGROUP_FRAC     = 0.01

# Split detection
SPLIT_SIMILARITY_THRESHOLD = 0.7
PREFIX_THRESHOLD           = 0.8
MIN_PREFIX_TOKENS          = 3

# Query priority weights: split queries are evaluated before merge, before PA.
PA_WEIGHT    = 1.0
MERGE_WEIGHT = 2.5
SPLIT_WEIGHT = 2.5

# Log store
LOG_STORE_K = 5

# ─── Initialise ───────────────────────────────────────────────────────────────

df["logID"] = range(1, len(df) + 1)
if "EventTemplate" not in df.columns:
    df["EventTemplate"] = ground_truth_store.templates_for_log_ids(df["logID"])

windows = [
    df.iloc[i: i + WINDOW_SIZE]
    for i in range(0, len(df), WINDOW_SIZE)
]
Batches = len(windows)

# Keep a single PIPLUP object across all batches so it can keep its learned state.
piplup_parser = LogParser(
    log_format="<Content>",
    indir=tempary_files,
    outdir=tempary_files,
)

pool           = QueryPool(
    consecutive_threshold=CONSECUTIVE_THRESHOLD,
    min_log_count=MIN_LOG_COUNT,
)
pa_fixer       = PAFixer(edit_similarity_threshold=EDIT_SIMILARITY_THRESHOLD)
merge_detector = MergeDetector(
    min_logs         =MIN_LOGS_FOR_MERGE,
    cardinality_cap  =CARDINALITY_CAP,
    min_subgroup_frac=MIN_SUBGROUP_FRAC,
)
split_detector = SplitDetector(
    similarity_threshold=SPLIT_SIMILARITY_THRESHOLD,
    prefix_threshold    =PREFIX_THRESHOLD,
    min_prefix_tokens   =MIN_PREFIX_TOKENS,
)
log_store      = LogStore(k=LOG_STORE_K)

PA_dict = {i: 0 for i in range(1, 13)}
df_logger2 = None
df_res = None #LLM statistics
start = time.time()
stats=dict()
rest_of_queries = 0
queries_asked = 0
stats["PA_Total"]=0
stats["PA_Correct"]=0
stats["Merge_Total"]=0
stats["Merge_Correct"]=0
stats["Split_Total"]=0
stats["Split_Correct"]=0
stats["invalid_resp"]=0
stats["total_prompt_tokens"]=0
stats["total_completion_tokens"]=0
stats["total_llm_tokens"]=0

hardcases=0
llm_calls=0
updated_templates_count_total=0
template_manager_update_time=0
log_store_time=0
pool_update_time=0
review_time=0
stat_parse_time=0
log_struct_time =0
overall_splitTime=0
overall_mergeTime=0

#Keeps track of all processed templates
template_manager = TemplateManager()

# ─── Template cleaning ────────────────────────────────────────────────────────
def load_regs():
    regs_common = []
    with open("./common.json", "r") as fr:
        dic = json.load(fr)
    
    patterns = dic['COMMON']['regex']
    for pattern in patterns:
        regs_common.append(re.compile(pattern))
    return regs_common

def post_process_template_afterPIPLUP(template):
    regs_common=load_regs()
    for reg in regs_common:
        template = reg.sub("<*>", template)
    template = correct_single_template(template)
    # print(f"post processed template:{template}")
    static_part = template.replace("<*>", "")
    punc = string.punctuation
    for s in static_part:
        if s != ' ' and s not in punc:
            return template, True
    # print("Get a too general template. Error.")
    return "", False
def get_wildcard_positions(token):
    positions = []
    for match in re.finditer(r"\<\*\>", token):
        start_pos = match.start()
        end_pos = match.end()
        prefix = token[:start_pos]
        suffix = token[end_pos:]
        positions.append((start_pos, end_pos, prefix, suffix))
    return positions

def post_processed_template(log, template):
    # if template in ["0", 0]:
    #     return str(template)
    new_template, flag = post_process_template_afterPIPLUP(str(template))
    if flag:
        return new_template
    preproc_log = preprocess(log)
    new_template, flag = post_process_template_afterPIPLUP(preproc_log)
    if not flag:
        if (preproc_log.strip() == "<*>" or preproc_log.strip() == "<*> = <*>"
            or preproc_log.strip() == "<*>: <*>"
            or preproc_log.strip() == "<*> : <*>"):
            new_template = re.sub(r'\b\d+\b', '<*>', log)
        else:
            # print(f"Preprocessed log is too general: {preproc_log}")
            # print(f"Original log: {log}")
            new_template = preproc_log
        # print("before correction:")
        # print(new_template)
        new_template = correct_single_template(new_template)
        # print("after correction:")
        # print(new_template)
    return str(new_template)

def add_template_to_manager(new_template, log):
    template_id = template_manager.get_template_id(new_template)
    if template_id is None:
        _, template_id = template_manager.add_templates(new_template)
    c_params = get_parameters(new_template, log)
    return template_id, c_params

def apply_piplup_template_mappings(parser):
    mappings = {
        old_template: parser.resolve_template_mapping(old_template)
        for old_template in parser.template_mappings
    }
    if not mappings:
        return
    for old_template, new_template in list(mappings.items()):
        # if they are too general then skip modification
        if post_process_template_afterPIPLUP(new_template)[1] == False:
            del mappings[old_template]

    for old_template, new_template in mappings.items():
        old_ids = [
            template_id
            for template_id, info in template_manager.template_info_map.items()
            if info.template in {old_template, new_template}
        ]
        if not old_ids:
            continue

        new_id = template_manager.get_template_id(new_template)
        if new_id is None:
            _, new_id = template_manager.add_templates(new_template)

        template_manager.replace_templates(old_ids, new_id, new_template)

# ─── Template-match cache (compile each template's regex only once) ──────────
_template_regex_cache = {}

def _get_template_regex(template):
    """Return a compiled regex for `template`, compiling it once and caching."""
    pattern = _template_regex_cache.get(template)
    if pattern is None:
        escaped = re.escape(template).replace(re.escape("<*>"), ".*?")
        pattern = re.compile("^" + escaped + "$", re.DOTALL)
        _template_regex_cache[template] = pattern
    return pattern

def template_matches_log(content, template):
    """Check whether Content matches template, treating '<*>' as a wildcard."""
    if not isinstance(template, str) or not isinstance(content, str):
        return False
    return _get_template_regex(template).match(content) is not None

def get_parameters(template, log):
    """
    Extract the exact parameter values that fill each '<*>' slot in `template`
    when aligned against `log`.

    This preserves all literal characters inside each parameter, including spaces,
    punctuation, and other special symbols. The match is done against the raw
    strings rather than tokenized fragments, so values are not stripped or
    split apart by `message_split()`.

    Returns:
        tuple of parameter strings, in left-to-right order, or
        None if `log` cannot be aligned to `template` at all.
    """
    if not isinstance(template, str) or not isinstance(log, str):
        return None

    if "<*>" not in template:
        return () if template == log else None

    parts = template.split("<*>")
    pattern = "^"

    for idx, part in enumerate(parts):
        if idx > 0:
            pattern += r"([\s\S]*?)"
        pattern += re.escape(part)

    pattern += "$"
    match = re.fullmatch(pattern, log, flags=re.DOTALL)
    if match is None:
        return None

    return tuple(match.groups())

def load_initial_samples(samples_path):
    samples = []
    with open(samples_path, encoding="utf-8") as sample_file:
        for line_number, line in enumerate(sample_file, start=1):
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {samples_path} at line {line_number}"
                ) from error
            if not isinstance(sample, dict):
                raise ValueError(
                    f"Expected a JSON object in {samples_path} "
                    f"at line {line_number}"
                )
            if not all(
                isinstance(sample.get(field), str) and sample[field].strip()
                for field in ("log", "template")
            ):
                raise ValueError(
                    f"Expected non-empty 'log' and 'template' strings in "
                    f"{samples_path} at line {line_number}"
                )
            samples.append(sample)

    if len(samples) != 32:
        raise ValueError(
            f"Expected 32 initial samples in {samples_path}, found {len(samples)}"
        )
    return samples

def create_log_csv(tm, groundtruth, output_file):
    rows = []
    df_groundtruth = pd.read_csv(groundtruth)
    # null_logids = df_groundtruth[~df_groundtruth['EventId'].isnull()].index
    # df_groundtruth = df_groundtruth.loc[null_logids]
    for template_id, info in tm.template_info_map.items():

        # Get predicted template
        predicted_template = info.template
        # print(predicted_template)
        # Go through every length group
        for group in info.length_groups.values():

            for log_id in group.log_ids:
                # print(log_id)
                # if log_id not in null_logids:
                #     continue
                row = df_groundtruth.loc[df_groundtruth["LineId"]==log_id].iloc[0].to_dict()
                content = row["Content"]
                gt = row["EventTemplate"]
                # content, gt = df_groundtruth[df_groundtruth["LineId"]==log_id, "Content", "EventTemplate"]
                rows.append({
                    "logID": log_id,
                    "Content": content,
                    "EventTemplate": gt,
                    "PredictedTemplate": predicted_template,
                    "PredictedTemplateId": template_id
                })
    rows.sort(key=lambda r: r["logID"])
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "logID",
                "Content",
                "EventTemplate",
                "PredictedTemplate",
                "PredictedTemplateId"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)


## ────────────────────────────────────────────────────────────────────────
# MAIN BATCH LOOP
# ────────────────────────────────────────────────────────────────────────
preprocessed_template_list=[]
if Is_with_Labels:
    initial_samples = load_initial_samples(initial_samples_path)
    piplup_parser.seed_templates(initial_samples)
    for cluster in piplup_parser.log_clusters:
        print(f"{cluster.cluster_id}: ht:{cluster.hit_time} {'    |   '.join(cluster.templateList)}")
    # for constant, clusters in piplup_parser.shallow_tree.items():
    #     for cluster in clusters:
    #         print(f"{cluster.cluster_id} [{constant}]: {' | '.join(cluster.templateList)}")
    # input()
    print(
        f"Loaded {len(initial_samples)} initial samples from {initial_samples_path} "
        "into PIPLUP's cluster cache."
    )

for i, window_df in enumerate(windows):
    print("=============================================================================================")
    print(f"\n--- Batch {i + 1}/{len(windows)} "
          f"(templates: {sum(template is not None for template in template_manager.template_list)}, {pool}) ---")
    print("=============================================================================================")
    print(f"Processing logs {i * WINDOW_SIZE} to {(i + 1) * WINDOW_SIZE - 1} "
          f"({len(window_df)} logs)")
    print("=============================================================================================")

    print(f"  Logs sent to PIPLUP    : {len(window_df)}")

    piplup_results = []
    if not window_df.empty:
        start_parse = time.time()
        remaining_df = window_df.reset_index(drop=True)
        piplup_parser = run_statistical_parser(
            remaining_df,
            log_format="<Content>",
            parser_class=LogParser,
            parser_instance=piplup_parser,
            indir=tempary_files,
            outdir=tempary_files,
        )
        stat_parse_time += time.time()-start_parse
        structured_df = piplup_parser.df_log.copy()
        if len(remaining_df) != len(structured_df):
            raise ValueError(
                "PIPLUP returned a different number of rows than it received: "
                f"{len(remaining_df)} input logs, {len(structured_df)} parsed logs."
            )
        if not structured_df["Content"].equals(
            remaining_df["Content"].reset_index(drop=True)
        ):
            raise ValueError(
                "PIPLUP output rows do not match the input batch order/content."
            )

        structured_df.rename(
            columns={"EventTemplate": "PredictedTemplate"},
            inplace=True
        )
        structured_df["row_pos"] = remaining_df["logID"].values
        temp_records = structured_df[["row_pos", "Content", "PredictedTemplate", "EventId"]].to_dict("records")
        # ────────────────────────────────────────────────────────────
        # Apply PIPLUP template updates to the manager before adding current-batch logs.
        # ─────────────────────────────────────────────────────────────
        apply_piplup_template_mappings(piplup_parser)

        # ────────────────────────────────────────────────────────────
        # STEP 3: Post process PIPLUP templates and add them to TemplateManager.
        # ─────────────────────────────────────────────────────────────
        start1 = time.time()
        for idx, record in enumerate(temp_records):
            if record["PredictedTemplate"] in (0, "0"):
                # print("Press Enter to continue... if has 0 templates")
                for temp in preprocessed_template_list:
                    if template_matches_log(record["Content"], temp):
                        record["PredictedTemplate"] = temp
                        break
                else:
                    record["PredictedTemplate"] = preprocess(record["Content"])
                    post_proc_temp = post_processed_template(record["Content"],record["PredictedTemplate"])
                    preprocessed_template_list.append(post_proc_temp)
            new_template = post_processed_template(record["Content"],record["PredictedTemplate"])
            record["PredictedTemplate"] = new_template
            templte_id, param_list = add_template_to_manager(
                new_template,
                record["Content"],
            )
            record["EventId"] = templte_id
            template_manager.add_template(templte_id, new_template, record["Content"], record["row_pos"], param_list)
            piplup_results.append(record)
        template_manager_update_time += time.time()-start1

    if Is_with_Review:
        # ─────────────────────────────────────────────────────────────
        # STEP 4: RECOMBINE ORIGINAL ORDER
        # ─────────────────────────────────────────────────────────────
        combined = piplup_results
        combined.sort(key=lambda x: x["row_pos"])

        batch_df = pd.DataFrame(
            combined,
            columns=[
                "row_pos",
                "Content",
                "PredictedTemplate"
            ]
        )
        batch_df.drop(columns=["row_pos"], inplace=True)
        # ─────────────────────────────────────────────────────────────
        # STEP 4: UPDATE LOG STORE
        # ─────────────────────────────────────────────────────────────
        template_to_logs = defaultdict(list)

        for r in piplup_results:
            if r["PredictedTemplate"] in (0, "0"):
                continue
            template_to_logs[
                r["PredictedTemplate"]
            ].append(r["Content"])
        # for record, template in resolved_pending_records:
        #     template_to_logs[template].append(record["Content"])

        start_log_store_time = time.time()
        for template, logs in template_to_logs.items():
            log_store.update(template, logs)
        end_log_store_time = time.time()
        log_store_time += end_log_store_time - start_log_store_time
        
        # ─────────────────────────────────────────────────────────────
        # STEP 5: FEED QUERY POOL
        # ─────────────────────────────────────────────────────────────
        piplup_counts = Counter(
            r["PredictedTemplate"]
            for r in piplup_results
            if r["PredictedTemplate"] not in (0, "0")
        )
        # cache_counts = Counter(
        #     r["PredictedTemplate"]

        # all_counts = piplup_counts + cache_counts
        start_pool_update=time.time()
        for template, count in piplup_counts.items():
            pool.observe(1, template, count, len(batch_df), PA_dict)
            pool.flush_batch(1,seen_templates=set(piplup_counts.keys()))
        
        # # ─────────────────────────────────────────────────────────────
        # # STEP 6: SPLIT DETECTOR
        # # ─────────────────────────────────────────────────────────────
        split_stime=time.time()
        # template_counts = {}
        # for info in template_manager.template_info_map.values():
        #     # length += info.total_log_count()
        #     template_counts[info.template]=info.total_log_count()


        split_detector.update(dict(piplup_counts), template_manager)
        for q in split_detector.get_split_queries():
            pool.upsert_split(
                q["uid"],
                q["templates"],
                q["total_logs"]
            )
            # print("Split Query added:")
            # print()
            # print(q["uid"])
            # print(q["templates"])
            # print(q["total_logs"])
            # input("next")
        split_etime=time.time()

        # # ─────────────────────────────────────────────────────────────
        # # STEP 7: MERGE DETECTOR
        # # ─────────────────────────────────────────────────────────────
        merge_stime=time.time()
        
        for candidate in merge_detector.scan(template_manager
        ):
            pool.add_merge(
                candidate["template"],
                candidate["total_logs"],
                candidate["signal"],
                candidate["length_groups"],
                candidate["semantic_sigs"]
                
            ) 
            # print()
            # print("Merge Query added:")
            # print(candidate["template"])
            # print(candidate["total_logs"])
            # print(candidate["signal"])
            # if candidate["signal"] == 'length_variance':
            #     # print(type(candidate['length_groups']))
            #     print(candidate['length_groups'])
            #     # for key, value in candidate['length_groups']:
            #     #     print(key)
            #     #     print(value)
            #     #     print()
            # else:
            #     # print(type(candidate['semantic_sigs']))
            #     print(candidate['semantic_sigs'])
            # print()
            # input("next")
        merge_etime=time.time()
        overall_mergeTime+=merge_etime-merge_stime
            
        end_pool_update=time.time()
    
        pool_update_time += end_pool_update - start_pool_update
        
        # ─────────────────────────────────────────────────────────────
        # STEP 8: REVIEW SESSION
        # ─────────────────────────────────────────────────────────────
        
        Query_per_Batch = math.ceil(
            TOTAL_BUDGET / (Batches / 2)
        )
        
        start_review_time = time.time()
        if (1 + 1) % REVIEW_INTERVAL == 0 and len(pool) > 0:

            print(f"\n[REVIEW SESSION] Batch {1+1} — {pool}")
            
            if Query_per_Batch + rest_of_queries + queries_asked > TOTAL_BUDGET:
                budget = TOTAL_BUDGET - queries_asked
            else:
                budget = Query_per_Batch + rest_of_queries

            template_assignments_before_review = {
                log_id: info.template
                for info in template_manager.template_info_map.values()
                for log_id in info.get_sorted_log_ids()
            }
            confirmed, q_a, df_logger2, df_res, stats,a,b,updated_templates_count = run_review_session(
                pool, template_manager,
                pa_fixer, merge_detector,
                split_detector, log_store,stats,
                budget,
                pa_weight=PA_WEIGHT, merge_weight=MERGE_WEIGHT, split_weight=SPLIT_WEIGHT, df2=df_logger2, df3=df_res,
                ground_truth_store=ground_truth_store,
                label="    ", ds_name=name
            )
            piplup_parser.sync_templates_from_manager(
                template_manager,
                template_assignments_before_review,
            )
            if df_res is not None:
                file_path = f"{statistics_file}/LLM_calls_response.csv"
                #insert headers to file if file does not exist
                file_exists = os.path.exists(file_path)
                df_res.to_csv(
                    file_path,
                    mode='a',
                    header=not file_exists,
                    index=False
                )
                df_res = None
                # print("Completed Printing")

            hardcases+=b
            llm_calls+=a
            updated_templates_count_total+=updated_templates_count
            if q_a < Query_per_Batch:
                rest_of_queries = Query_per_Batch - q_a
            else:
                rest_of_queries = 0
            
            queries_asked += q_a
        review_time += time.time()-start_review_time

# ─── statistics printing ─────────────────────────────────────────────────────────

if df_logger2 is not None:
    file_path = f"{statistics_file}/Expert_decision_logs.csv"

    file_exists = os.path.exists(file_path)

    df_logger2.to_csv(
        file_path,
        mode='a',
        header=not file_exists,
        index=False
    )

token_usage = get_token_usage()
stats["total_prompt_tokens"] = token_usage.get("prompt_tokens", 0)
stats["total_completion_tokens"] = token_usage.get("completion_tokens", 0)
stats["total_llm_tokens"] = token_usage.get("total_tokens", 0)
print(f"Total LLM tokens consumed: {stats['total_llm_tokens']}")
stats["inference_time"] = token_usage.get("inference_time", 0)
stats["no_of_llm_calls"] = token_usage.get("no_of_llm_calls", 0) 
stats["TotalQueries"] = queries_asked
stats["dataset"] = name
df = pd.DataFrame([stats])

file_path = f"{statistics_file}/Queries_stats.csv"

if not os.path.exists(file_path):
    df.to_csv(file_path, index=False)
else:
    df.to_csv(file_path, mode="a", header=False, index=False)

    
# print("all templates in template manager:")
# for temp_id, info in template_manager.template_info_map.items():
#     print(f"{temp_id}: {info.template}")
#     print(f"  Log count: {info.total_log_count()}")
#     print()

file_path = f'{statistics_file}/calls_data.csv'
fieldnames = ['Dataset', 'hardcases', 'llm_calls', 'updated_templates_count', 'total_llm_tokens']

rows = [{
    'Dataset': name,
    'hardcases': hardcases,
    'llm_calls': llm_calls,
    'updated_templates_count': updated_templates_count_total,
    'total_llm_tokens': stats.get('total_llm_tokens', 0)
}]

file_exists = os.path.isfile(file_path)

with open(file_path, mode='a', newline='', encoding='utf-8') as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)

    # Write header only if file does not exist or is empty
    if not file_exists or os.path.getsize(file_path) == 0:
        writer.writeheader()

    writer.writerows(rows)


eval_Stime1=time.time()

# Find and print other TemplateManager templates that match each preprocessed template.
output_file = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "main_v2_output.txt",
)
sys.stdout = open(output_file, "a", encoding="utf-8")

preprocessed_template_matches = {}
# print all 

for x in preprocessed_template_list:
    print(x)
preprocedict = {}
for index, preprocessed_template in enumerate(preprocessed_template_list):
    for candidate_template in preprocessed_template_list[index + 1:]:
        if (
            candidate_template not in preprocedict.setdefault(preprocessed_template, [])
            and template_matches_log(preprocessed_template, candidate_template)
        ):
            preprocedict[preprocessed_template].append(candidate_template)

for key, value in preprocedict.items():
    print(key)
    print(value)

# for preprocessed_template, candidate_templates in preprocedict.items():
#     if not candidate_templates:
#         continue
#     matching_templates = [
#         (template_id, info)
#         for template_id, info in template_manager.template_info_map.items()
#         if info.template == preprocessed_template
#     ]
#     for candidate_template in candidate_templates:
#         preprocessed_template_matches[candidate_template] = matching_templates


for preprocessed_template in dict.fromkeys(preprocessed_template_list):
    if any(
        preprocessed_template in candidate_templates
        for candidate_templates in preprocedict.values()
    ):
        continue
    candidate_templates = preprocedict.get(preprocessed_template, [])
    matching_templates = [
        (template_id, info)
        for template_id, info in template_manager.template_info_map.items()
        if info.template not in preprocessed_template_list
        and template_matches_log(preprocessed_template, info.template)
    ]
    preprocessed_template_matches[preprocessed_template] = matching_templates
    print(f"\nPreprocessed template: {preprocessed_template}")
    if matching_templates:
        for template_id, info in matching_templates:
            print(
                f"  Matching template ID {template_id}: {info.template} "
                f"({info.total_log_count()} logs)"
            )
        for candidate_template in candidate_templates:
            preprocessed_template_matches[candidate_template] = matching_templates
    else:
        print("  No matching templates found in TemplateManager.")
        for candidate_template in candidate_templates:
            matching_templates = [
                    (template_id, info)
                    for template_id, info in template_manager.template_info_map.items()
                    if info.template == preprocessed_template
            ]
            preprocessed_template_matches[candidate_template] = matching_templates

# Merge each registered preprocessed template into its first matching template.
for preprocessed_template, matching_templates in preprocessed_template_matches.items():
    if not matching_templates:
        continue

    source_id = template_manager.get_template_id(preprocessed_template)
    source_info = (
        template_manager.get(source_id)
        if source_id is not None
        else None
    )
    if source_id is None or source_info is None:
        print(
            f"Cannot merge {preprocessed_template!r}: "
            "it has no active TemplateManager entry."
        )
        continue

    target_id, target_info = matching_templates[0]
    source_log_count = source_info.total_log_count()
    template_manager.replace_templates(
        [source_id],
        target_id,
        target_info.template,
    )
    merged_info = template_manager.get(target_id)
    print(
        f"Merged {source_log_count} logs from template ID {source_id} "
        f"into first match template ID {target_id}: {target_info.template} "
        f"({merged_info.total_log_count()} total logs)"
    )

GA, PGA, RGA, FGA, PA, PTA, RTA, FPA, G_Set, length, gt_len = evaluate(
    template_manager,
    groundtruth,
    name,
)
# assert length == nooflogs, f"Length mismatch: {length} != {nooflogs}"
eval_Etime1=time.time()
print("ground truth templates:", gt_len)
evalTime2=eval_Etime1-eval_Stime1
print("\n=================================")
print("Total logs processed :", length)
print("Group Accuracy (GA)  :", round(GA, 4))
print("Parsing Accuracy (PA):", round(PA, 4))
print("FGA                  :", round(FGA, 4))
print("FTA                  :", round(FPA, 4))
print("Time                 :", round(evalTime2, 4))
print("=================================\n")

print(f"splitquery detection Time:{overall_splitTime}")
print(f"mergequery detection Time:{overall_mergeTime}")


# c=0
# for info in template_manager.template_info_map.values():
#     print(f"{info.template}")
#     # print(f"{c+1}. {info.template}")
#     c+=1
#     # print(f"  Log count: {info.total_log_count()}")
#     # print(f"  Length groups: {list(info.length_groups.keys())}")
#     # for length, group in info.length_groups.items():
#     #     print(f"    Length {length}: {len(group.log_ids)} logs")
#     # print()
# print(f"Total templates in template manager: {c}")


results = pd.DataFrame([{
    "DataSet": name,
    "GA": round(GA, 4),
    "PA": round(PA, 4),
    "FGA": round(FGA, 4),
    "FTA": round(FPA, 4),
    "query_per_batch":0,
    # "Time(sec)": executioTime,
    "Batches":Batches,
    "Batch_Size":WINDOW_SIZE,
    "QueriesAsked":queries_asked,
    "Number_of_templates": len(template_manager.template_info_map),
    "Groung_truth_templates": gt_len,
    "number_of_logs_in_template_Manager":length,
    "size_of_dataset":nooflogs,
    "Stat_parse_time": stat_parse_time,
    "TemplateManager_update_time": template_manager_update_time,
    "Log_store_time": log_store_time,
    "Pool_update_time": pool_update_time,
    "Review_time": review_time,
    # "carbon_emission": emissions,
    # "carbon_emission_tracking_time": end_emission - start_emission,
}])

file_path = f"{statistics_file}/Accuracy.csv"

# # Check if file exists
file_exists = os.path.isfile(file_path)

results.to_csv(
    file_path,
    mode='a',           # ✅ append mode
    header=not file_exists,  # write header only if file doesn't exist
    index=False
)
# create_log_csv(template_manager, groundtruth, f"{folder_name}/{name}_parsed_results.csv")

# diagnostic_df = analyze_template_errors(final_df,name,folder_name)
# diagnostic_df.to_csv(f"{folder_name}/template_diagnostics.csv", index=False)
# print("\nTemplate Diagnostic Summary")
# print(diagnostic_df["Case"].value_counts())
