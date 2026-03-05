import pandas as pd
import numpy as np
import os
import json
from collections import defaultdict
from .utils import set_seed, sta_infos, write_txt, format_list2str, split_sequences_by_time_gap

KEYS = ["student_id", "concept", "question_id"]

def check_equal(row):
    try:
        # Check for non-numeric values
        if pd.isna(row['score']) or pd.isna(row['full_score']):
            return 0
        if row['score'] == 'n.a.' or row['full_score'] == 'n.a.':
            return 0

        # Convert to integer and compare
        score = int(float(row['score']))
        full_score = int(float(row['full_score']))
        return 1 if score == full_score else 0
    except Exception:
        # Any conversion error returns 0
        return 0

def process_data(read_file, write_file, mode=1, time_gap_weeks=0, seed=42, alpha=0.5):
    """Process CSV data and output to TXT file, supports three different processing modes

    Args:
        read_file (str): Input CSV file path
        write_file (str): Output TXT file path
        mode (int): Processing mode (1, 2, or 3)
        time_gap_weeks (int): Time gap threshold (weeks), will split sequences when greater than 0
        alpha (float): Weight coefficient for personal accuracy in mode 3
        seed (int): Random seed
    """
    set_seed(seed)
    stares = []
    
    # Load data
    df = pd.read_csv(read_file, sep=',', header=0, index_col=False, encoding='utf-8', low_memory=False)

    # Data statistics
    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(
        f"original interaction num: {df.shape[0]}, user num: {df['student_id'].nunique()}, question num: {df['question_id'].nunique()}, "
        f"concept num: {df['concept'].nunique()}, avg(ins) per s:{avgins}, avg(c) per q:{avgcq}, na:{na}")

    # Score conversion
    df['correct'] = df.apply(check_equal, axis=1)
    df['concept'] = df['concept'].astype(str).str.replace(';', '_')

    # Data cleaning and preprocessing
    df["index"] = range(len(df))
    df = df.dropna(subset=["student_id", "question_id", "correct", "concept", "time_access"])
    df = df[df['concept'].astype(str).str.lower() != 'n.a.']
    df = df[df['correct'].isin([0, 1])]
    
    # Add index column and convert time to milliseconds
    df.loc[:, 'time_access'] = pd.to_datetime(df['time_access'])
    df['correct'] = df['correct'].astype(float)  # Ensure average can be computed

    ins, us, qs, cs, avgins, avgcq, na = sta_infos(df, KEYS, stares)
    print(f"after drop interaction num: {ins}, user num: {us}, question num: {qs}, concept num: {cs}, avg(ins) per s: {avgins}, avg(c) per q: {avgcq}, na: {na}")
    
    # Split sequences based on time gap
    if time_gap_weeks > 0:
        df, gap_stats = split_sequences_by_time_gap(df, time_gap_weeks, 'student_id', 'time_access')
        print(f"Time-gap splitting statistics (gap={time_gap_weeks} weeks):")
        for k, v in gap_stats.items():
            print(f"  {k}: {v}")
    
    # Pre-generate a consistent random question order for each user
    user_problem_orders = {}
    for user_id in df['student_id'].unique():
        # Get all unique questions for this user
        user_problems = df[df['student_id'] == user_id]['question_id'].unique()
        # Generate random indices
        indices = np.arange(len(user_problems))
        np.random.shuffle(indices)
        # Create a mapping from question to random order
        problem_order = {problem: order for problem, order in zip(user_problems, indices)}
        user_problem_orders[user_id] = problem_order  # {user:{question_id: index,xxx},xxx}
    
    # Process data according to the selected mode
    if mode == 1:
        # Mode 1: Keep each user's first attempt at each question

        # Sort by user ID, question ID, and answer order
        sorted_data = df.sort_values(by=['student_id', 'question_id', 'time_access', 'index'])

        # Initialize results list
        processed_records = []

        # Use a set to track already-processed user-question pairs
        processed_pairs = set()

        # Iterate over the sorted data
        for _, row in sorted_data.iterrows():
            user_id = row['student_id']
            problem_id = row['question_id']
            pair = (user_id, problem_id)

            # If this user-question pair has not been processed, keep it
            if pair not in processed_pairs:
                processed_records.append(row.to_dict())
                processed_pairs.add(pair)

        # Convert back to DataFrame
        processed_df = pd.DataFrame(processed_records)
        
    elif mode == 2:
        # Mode 2: Compute the average accuracy for each user on each question

        # Use defaultdict(list) to collect all answers per user-question pair, then compute the average
        user_problem_answers = defaultdict(list)
        user_problem_skills = {}  # Store skill ID for each user-question pair
        user_problem_timestamps = {}  # Store the earliest timestamp
        user_problem_response_times = defaultdict(list)  # Store response times

        # Collect all answers
        for _, row in df.iterrows():
            user_id = row['student_id']
            problem_id = row['question_id']
            correct = float(row['correct'])
            skill_id = row['concept']
            timestamp = row['time_access']

            pair = (user_id, problem_id)
            user_problem_answers[pair].append(correct)
            user_problem_skills[pair] = skill_id  # Assume skill ID is consistent for the same question (last value wins)

            # Store the earliest timestamp
            if pair not in user_problem_timestamps or timestamp < user_problem_timestamps[pair]:
                user_problem_timestamps[pair] = timestamp

        # Compute averages
        processed_records = []
        for (user_id, problem_id), answers in user_problem_answers.items():
            avg_correct = sum(answers) / len(answers)
            skill_id = user_problem_skills[(user_id, problem_id)]
            timestamp = user_problem_timestamps[(user_id, problem_id)]
            # avg_response_time = sum(user_problem_response_times[(user_id, problem_id)]) / len(user_problem_response_times[(user_id, problem_id)])

            processed_records.append({
                'student_id': user_id,
                'question_id': problem_id,
                'concept': skill_id,
                'correct': avg_correct,
                'time_access': timestamp,
                'response_time': 'NA',
                'attempt_count': len(answers)
            })

        # Convert back to DataFrame
        processed_df = pd.DataFrame(processed_records)

        # Print information about multiple attempts
        multi_attempts = [r for r in processed_records if r['attempt_count'] > 1]
        print(f"Number of student-question pairs with multiple attempts: {len(multi_attempts)}")
        
    elif mode == 3:
        # Mode 3: Use weighted average for multiple attempts

        # Step 1: Collect all answers for each user-question pair
        user_problem_answers = defaultdict(list)
        user_problem_skills = {}  # Store skill ID for each user-question pair
        user_problem_timestamps = {}  # Store the earliest timestamp

        for _, row in df.iterrows():
            user_id = row['student_id']
            problem_id = row['question_id']
            correct = float(row['correct'])
            skill_id = row['concept']
            timestamp = row['time_access']

            pair = (user_id, problem_id)
            user_problem_answers[pair].append(correct)
            user_problem_skills[pair] = skill_id

            # Store the earliest timestamp
            if pair not in user_problem_timestamps or timestamp < user_problem_timestamps[pair]:
                user_problem_timestamps[pair] = timestamp

        # Step 2: Compute the global average accuracy for each question
        problem_all_answers = defaultdict(list)
        for (user_id, problem_id), answers in user_problem_answers.items():
            for answer in answers:
                problem_all_answers[problem_id].append(answer)

        problem_global_avg = {}
        for problem_id, answers in problem_all_answers.items():
            problem_global_avg[problem_id] = sum(answers) / len(answers)

        # Step 3: Compute the weighted average for each user-question pair
        processed_records = []
        for (user_id, problem_id), answers in user_problem_answers.items():
            # Compute personal average accuracy
            personal_avg = sum(answers) / len(answers)
            skill_id = user_problem_skills[(user_id, problem_id)]
            timestamp = user_problem_timestamps[(user_id, problem_id)]
            # avg_response_time = sum(user_problem_response_times[(user_id, problem_id)]) / len(user_problem_response_times[(user_id, problem_id)])

            # If there are multiple attempts, apply the weighted average
            if len(answers) > 1:
                global_avg = problem_global_avg[problem_id]
                weighted_avg = alpha * personal_avg + (1 - alpha) * global_avg
            else:
                weighted_avg = personal_avg

            processed_records.append({
                'student_id': user_id,
                'question_id': problem_id,
                'concept': skill_id,
                'correct': weighted_avg,
                'time_access': timestamp,
                'response_time': 'NA',
                'attempt_count': len(answers)
            })

        # Convert back to DataFrame
        processed_df = pd.DataFrame(processed_records)

        # Print information about multiple attempts
        multi_attempts = [r for r in processed_records if r['attempt_count'] > 1]
        print(f"Number of student-question pairs with multiple attempts: {len(multi_attempts)}")
        print(f"Alpha value for weighted average: {alpha}")
    
    # Process user interaction data - using the pre-generated random order
    user_inters = []

    # Ensure consistent user ordering - sort by user ID to keep all three mode outputs consistent
    if time_gap_weeks > 0:
        # When time-gap splitting is applied, use string sorting
        sorted_students = sorted(processed_df['student_id'].unique(), key=str)
    else:
        # When time-gap splitting is not applied, use default sorting
        sorted_students = sorted(processed_df['student_id'].unique())
    
    for user_id in sorted_students:
        user_data = processed_df[processed_df['student_id'] == user_id].copy()
        
        # Get the question list and corresponding data for this user
        problem_data = []
        for _, row in user_data.iterrows():
            problem_id = row['question_id']
            problem_data.append({
                'question_id': problem_id,
                'concept': row['concept'],
                'correct': row['correct'],
                'time_access': row['time_access'],
                'response_time': 'NA',
                'random_order': user_problem_orders[user_id].get(problem_id, 0)
            })

        # Sort by random order
        problem_data.sort(key=lambda x: x['random_order'])

        # Extract the sorted data
        seq_len = len(problem_data)
        seq_problems = [item['question_id'] for item in problem_data]
        seq_skills = [item['concept'] for item in problem_data]
        
        # Choose whether to retain decimals based on mode
        if mode == 1:
            seq_ans = [round(item['correct']) for item in problem_data]  # Mode 1 uses integers
        else:
            seq_ans = [float(item['correct']) for item in problem_data]  # Modes 2 and 3 retain decimals

        seq_submit_time = [item['time_access'] for item in problem_data]
        seq_response_cost = ['NA'] * seq_len  # Update response time list length to match other lists
        
        assert seq_len == len(seq_problems) == len(seq_skills) == len(seq_ans) == len(seq_submit_time)
        
        seq_is_test = [0] * seq_len
        user_inters.append(
            [[str(user_id), str(seq_len)],
             format_list2str(seq_problems),
             format_list2str(seq_skills),
             format_list2str(seq_ans),
             format_list2str(seq_submit_time),
             format_list2str(seq_response_cost),
             format_list2str(seq_is_test)])
    
    # Ensure the directory exists
    os.makedirs(os.path.dirname(write_file), exist_ok=True)

    # Output results
    write_txt(write_file, user_inters)
    print("\n".join(stares))
    return

def read_data_from_csv(read_file, write_file, split_mode, time_gap_weeks=0, seed=42):
    """Main function for processing CSV data

    Args:
        read_file (str): Input CSV file path
        write_file (str): Output TXT file path
        split_mode (int): Processing mode (1, 2, or 3)
        time_gap_weeks (int): Time gap threshold (weeks), used to split long sequences
        seed (int): Random seed
    """
    if split_mode not in [1]:
        raise ValueError(f"Unsupported processing mode for SLP-math: {split_mode}")

    # Call the processing function
    process_data(read_file, write_file, mode=split_mode, time_gap_weeks=time_gap_weeks, seed=seed)