# REWARD_PATH=./webarbiter/verl/utils/reward_score/lm_as_judge_evidence_rubric_reasoning.py

def answer_reward(solution_str: str, answer: str) ->float:
    pred = solution_str[-80:]

    if answer == 'response_1':
        if '<Answer>Response 1</Answer>' in pred and '<Answer>Response 2</Answer>' not in pred:
            return 1.0
        else:
            return -1.0
    elif answer == 'response_2':
        if '<Answer>Response 2</Answer>' in pred and '<Answer>Response 1</Answer>' not in pred:
            return 1.0
        else:
            return -1.0
    else:
        raise NotImplementedError('Check your dataset label!')

def lm_as_judge_match(
    data_source,
    solution_str,
    ground_truth,
    extra_info,
):
    r = answer_reward(solution_str, ground_truth)
    
    return r 