from sqlalchemy import create_engine, text
from sklearn.linear_model import LinearRegression
from sqlalchemy.orm import sessionmaker
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import re
import plotly.io as oui
import warnings
from sklearn.linear_model import LinearRegression
import statistics
warnings.filterwarnings("ignore")

######################################################################### IMPORTANT CONSTANTS ####################################################################################

AGGREGATE_WEIGHTED_ACCURACY = {
    'INFO': 0.59,
    'PSDA': 0.64,
    'CONV': 0.60,
    'EXP': 0.73,
    'CRAFT': 0.70,
    'ADV': 0.60,
    'GTRIG': 0.55,
    'ALG': 0.71,
    'CENTRAL': 0.64,
    'RHET': 0.76,
    'DATA2': 0.77,
    'PERC': 0.73,
    'FORM': 0.71,
    'RATP': 0.75,
    'AV': 0.63,
    'LE1': 0.82,
    'NLF': 0.57,
    'DATA1': 0.43,
    'LE2': 0.54,
    'SLE2': 0.81,
    'CROSS': 0.45,
    'LE12': 0.76,
    'TRANS': 0.71,
    'INFERENCE': 0.55,
    'CIRC': 0.49,
    'LAT': 0.56,
    'SSME': 0.69,
    'LF': 0.70,
    'PCOND': 0.69,
    'EE': 0.62,
    'WIC': 0.75,
    'BOUND': 0.51,
    'STRUCPURP': 0.75,
    'RATRIG': 0.54,
    'COMMAND': 0.60,
    'NLE1S2': 0.62
}


AGGREGATE_AVGTIME_MEAN_SD = {
    'INFO': (97.70, 58.59),
    'CONV': (42.86, 29.58),
    'ALG': (81.88, 76.66),
    'EXP': (47.78, 43.21),
    'CRAFT': (67.07, 49.55),
    'ADV': (86.28, 73.74),
    'GTRIG': (102.44, 91.77),
    'PSDA': (73.31, 60.32),
    'CENTRAL': (64.28, 64.28),
    'RHET': (75.56, 75.56),
    'DATA2': (76.63, 76.63),
    'PERC': (73.18, 73.18),
    'FORM': (71.49, 71.49),
    'RATP': (74.90, 74.90),
    'AV': (62.76, 62.76),
    'LE1': (82.27, 82.27),
    'NLF': (56.73, 56.73),
    'DATA1': (43.42, 43.42),
    'LE2': (54.32, 54.32),
    'SLE2': (80.91, 80.91),
    'CROSS': (45.10, 45.10),
    'LE12': (75.55, 75.55),
    'TRANS': (71.42, 71.42),
    'INFERENCE': (54.66, 54.66),
    'CIRC': (48.94, 48.94),
    'LAT': (56.24, 56.24),
    'SSME': (69.14, 69.14),
    'LF': (70.06, 70.06),
    'PCOND': (68.72, 68.72),
    'EE': (62.49, 62.49),
    'WIC': (74.59, 74.59),
    'BOUND': (51.14, 51.14),
    'STRUCPURP': (75.16, 75.16),
    'RATRIG': (53.90, 53.90),
    'COMMAND': (59.73, 59.73),
    'NLE1S2': (62.26, 62.26)
}

AGGREGATE_DRIFT_VARIANCE = {'INFO': np.float64(0.21639374230389288),
 'PSDA': np.float64(0.9442489964328187),
 'CONV': np.float64(0.40353526494168934),
 'EXP': np.float64(0.6493298657714335),
 'CRAFT': np.float64(0.43492422221363725),
 'ADV': np.float64(0.5122686996688556),
 'GTRIG': np.float64(0.7506952869812599),
 'ALG': np.float64(1.1277263622659284),
 'CENTRAL': np.float64(0.2482346648320931),
 'RHET': np.float64(1.0600279227060607),
 'DATA2': np.float64(2.4019562871301834),
 'PERC': np.float64(1.4307168551257234),
 'FORM': np.float64(0.3856909571238028),
 'RATP': np.float64(0.30258081394818553),
 'AV': np.float64(0.7993707919523341),
 'LE1': np.float64(2.0026862559402727),
 'NLF': np.float64(0.4192666935185706),
 'DATA1': np.float64(0.6125209337647504),
 'LE2': np.float64(0.5165979233751669),
 'SLE2': np.float64(1.9413031598788038),
 'CROSS': np.float64(0.19086192588161804),
 'LE12': np.float64(0.3883754230501652),
 'TRANS': np.float64(0.2798744394918758),
 'INFERENCE': np.float64(0.2126490742402515),
 'CIRC': np.float64(0.4536109545161706),
 'LAT': np.float64(0.6927221422103572),
 'SSME': np.float64(0.39674614574455286),
 'LF': np.float64(1.0335591921793728),
 'PCOND': np.float64(0.629130086381564),
 'EE': np.float64(0.7412981612561508),
 'WIC': np.float64(0.6009576400254643),
 'BOUND': np.float64(0.4249265571933576),
 'STRUCPURP': np.float64(0.2527002602609864),
 'RATRIG': np.float64(0.9946547574108836),
 'COMMAND': np.float64(0.2055940084628498),
 'NLE1S2': np.float64(0.47398052281313696)}

AGGREGATE_OVERALL_TIME_VARIANCE = {'INFO': 3364.6580615204357,
 'PSDA': 3597.06621817144,
 'CONV': 904.5753637512709,
 'EXP': 2083.4539805107906,
 'CRAFT': 2387.92806886207,
 'ADV': 5513.173475158406,
 'GTRIG': 8571.52225360383,
 'ALG': 5912.622043569541,
 'CENTRAL': 2162.6221259906924,
 'RHET': 3625.3844262219836,
 'DATA2': 4142.884780021493,
 'PERC': 3649.934530204947,
 'FORM': 789.2725523149484,
 'RATP': 1993.2150466966682,
 'AV': 11816.292288326318,
 'LE1': 5968.529323018088,
 'NLF': 6708.365453991417,
 'DATA1': 3555.30630818322,
 'LE2': 5671.862560994259,
 'SLE2': 6234.542520715454,
 'CROSS': 3771.489339792183,
 'LE12': 2352.59950879551,
 'TRANS': 655.8402406129242,
 'INFERENCE': 2261.719217889685,
 'CIRC': 4431.581805174357,
 'LAT': 7320.864149760159,
 'SSME': 4108.60628917264,
 'LF': 7037.916017405766,
 'PCOND': 3180.6970528964725,
 'EE': 4993.462636493931,
 'WIC': 1370.932465496786,
 'BOUND': 1009.4825819838476,
 'STRUCPURP': 1896.517567790827,
 'RATRIG': 9481.409308207778,
 'COMMAND': 4290.031119628089,
 'NLE1S2': 3615.8695845441184}

subtopic_translation_dict = {
    'Percentages' : 'PERC',
    'Evaluating statistical claims: Observational studies and experiments' : 'SSME',
    'Central Ideas and Details' : 'CENTRAL',
    'Rhetorical Synthesis' : 'RHET',
    'Text Structure and Purpose' : 'STRUCPURP',
    'Inferences' : 'INFERENCE',
    'Two-variable data: Models and scatterplots' : 'DATA2',
    'One-variable data: Distributions and measures of center and spread' : 'DATA1',
    'Nonlinear functions' : 'NLF',
    'Cross-Text Connections' : 'CROSS',
    'Circles' : 'CIRC',
    'Equivalent expressions' : 'EE',
    'Command of Evidence' : 'COMMAND',
    'Inference from sample statistics and margin of error' : 'SSME',
    'Linear equations in two variables' : 'LE2',
    'Linear functions' : 'LF',
    'Ratios, rates, proportional relationships, and units' : 'RATP',
    'Probability and Conditional Probability' : 'PCOND',
    'Right triangles and trigonometry' : 'RATRIG',
    'Right Triangle Trigonometry' : 'RATRIG',
    'Probability and conditional probability' : 'PCOND',
    'Nonlinear equations in one variable and systems of equations in two variables' : 'NLE1S2',
    'Words in Context' : 'WIC',
    'Lines, angles, and triangles' : 'LAT',
    'Linear inequalities in one or two variables' : 'LE12',
    'Area and volume' : 'AV',
    'Form, Structure, and Sense' : 'FORM',
    'Transitions' : 'TRANS',
    'Boundaries' : 'BOUND',
    'Linear equations in one variable' : 'LE1',
    'Systems of two linear equations in two variables' : 'SLE2'
}

quest_convert = {'Two-variable data: Models and scatterplots' : 'DATA2',
 'Evaluating statistical claims: Observational studies and experiments' : 'SSME',
 'Probability and Conditional Probability' : 'PCOND',
 'Right Triangle Trigonometry' : 'RATRIG',
 'Percentages' : 'PERC',
 'Lines, angles, and triangles' : 'LAT',
 'Area and volume' : 'AV',
 'Linear inequalities in one or two variables' : 'LE12',
 'Inference from sample statistics and margin of error' : 'SSME',
 'Probability and conditional probability' : 'PCOND',
 'Linear equations in one variable' : 'LE1',
 'Circles' : 'CIRC',
 'Right triangles and trigonometry' : 'RATRIG',
 'Systems of two linear equations in two variables' : 'SLE2',
 'Triangle Properties' : 'RATRIG',
 'Equivalent expressions' : 'EE',
 'One-variable data: Distributions and measures of center and spread' : 'DATA1',
 'Linear equations in two variables' : 'LE2',
 'Ratios, rates, proportional relationships, and units' : 'RATP',
 'Linear functions' : 'LF',
 'Nonlinear equations in one variable and systems of equations in two variables' : 'NLE1S2',
 'Nonlinear functions' : 'NLF'}

######################################################################### PREPROCESSING HELPERS ####################################################################################

def get_topic_code(subtopic_code):
	
  if subtopic_code in ['LE1','LE2','LF','SLE2','LE12']:
    return 'ALG'
  elif subtopic_code in ['NLE1S2','NLF','EE']:
    return 'ADV'
  elif subtopic_code in ['DATA1','DATA2','RATP','PERC','PCOND','SSME']:
    return 'PSDA'
  elif subtopic_code in ['AV','LAT','RATRIG','CIRC']:
    return 'GTRIG'
  elif subtopic_code in ['CROSS','WIC','STRUCPURP']:
    return 'CRAFT'
  elif subtopic_code in ['INFERENCE','CENTRAL','COMMAND']:
    return 'INFO'
  elif subtopic_code in ['RHET','TRANS']:
    return 'EXP'
  elif subtopic_code in ['FORM','BOUND']:
    return 'CONV'

def add_drift_vals(data, unique_questions):

  quest = dict(zip(unique_questions['questionId'], unique_questions['avg_time_spent']))

  data['time_mean'] = [quest[val] for val in data['questionId']]
  data = data[data['time_mean'] != 0]
  fast = []
  slow = []

  for i, row in data.iterrows():
    if row['time_mean'] == 0:
      print(row['questionId'])
    difference = ((row['time_spent_seconds'] - row['time_mean']) / row['time_mean'])
    if difference < 0:
      slow.append(0)
      fast.append(abs(difference))
    elif difference > 0:
      slow.append(difference)
      fast.append(0)
    else:
      slow.append(0)
      fast.append(0)

  data['fast_drift'] = fast
  data['slow_drift'] = slow

  return data

######################################################################### DATA RETRIEVAL ####################################################################################

def fetch_student_test_data(first_name, last_name, test_list=None):
	
    engine = create_engine(
        "mysql+pymysql://portalmycramcrew_ro:Cr%40mCrew!123@mycramcrew.com:3306/portalmycramcrew_live"
    )

    # Base SQL query
    db_prompt = '''
    select first_name,
           last_name,
           event_date,
           module_name,
           subject,
           sort_order,
           questionId,
           skill_desc,
           primary_class_cd_desc,
           difficulty,
           question_type,
           student_answer,
           time_spent_seconds,
           is_correct_answer
    from user_dsat_practice_test test
    join user u
    on test.fk_student_user_id = u.user_id
    join dsat_practice_test ref
    on test.fk_dsat_practice_test_id = ref.dsat_practice_test_id
    join user_event event
    on test.fk_user_event_id = event.user_event_id
    join user_dsat_practice_test_answer_sheet answers
    on test.user_dsat_practice_test_id = answers.fk_user_dsat_practice_test_id
    join blue_book_question_header head
    on answers.question_uid = head.uId
    join dsat_test_module_questions questions
    on answers.question_uid = questions.fk_bluebook_question_uid
    join dsat_test_module module
    on questions.fk_dsat_test_module_id = module.dsat_test_module_id
    where first_name = :first_name
    and last_name = :last_name
    '''

    # Add test list filter if provided
    if test_list:
        db_prompt += ' and dsat_practice_test_name in :test_list'

    # Prepare parameters
    params = {
        'first_name': first_name,
        'last_name': last_name
    }

    # Add test_list to parameters if provided
    if test_list:
        params['test_list'] = tuple(test_list)

    # Execute query using text() for proper parameter binding
    test_df = pd.read_sql(text(db_prompt), engine, params=params)
    test_df['skill_desc'] = test_df['skill_desc'].map(subtopic_translation_dict)
    test_df['primary_class_cd_desc'] = [get_topic_code(val) for val in test_df['skill_desc']]

    return test_df

def fix_student_dset(original_df, unique_questions):

  diff_dict = {'E' : 1, 'M' : 2, 'H' : 3}

  rmv_lst = []

  for val in list(set(list(original_df['module_name']))):
    if val.split("-")[1].split(" ")[1] == 'Math':
      if original_df[original_df['module_name'] == val].shape[0] != 22:
        rmv_lst.append(val)
      else:
        pass
    elif val.split('-')[1].split(" ")[1] == 'Verbal':
      if original_df[original_df['module_name'] == val].shape[0] != 27:
        rmv_lst.append(val)
      else:
        pass
    else:
      pass

  new_df = original_df[~original_df['module_name'].isin(rmv_lst)]

  new_df['exam_name'] = [val.split("-")[0].strip() for val in new_df['module_name']]

  new_df['module_diff'] = [val.split("-")[1].split(" ")[-1].strip() for val in new_df['module_name']]

  new_df['correct_encoded'] = [1 if val == 'Y' else 0 for val in new_df['is_correct_answer']]

  new_df['diff_encoded'] = new_df['difficulty'].map(diff_dict)

  new_df['weighted_acc'] = new_df['correct_encoded'] * new_df['diff_encoded']

  new_df = add_drift_vals(new_df, unique_questions)

  return new_df

######################################################################### AGGREGATE RETRIEVAL ####################################################################################

def fetch_aggregate_test_data(test_list=None):
	
    engine = create_engine(
        "mysql+pymysql://portalmycramcrew_ro:Cr%40mCrew!123@mycramcrew.com:3306/portalmycramcrew_live"
    )

    # Base SQL query
    db_prompt = '''
    select first_name,
           last_name,
           event_date,
           module_name,
           subject,
           sort_order,
           questionId,
           skill_desc,
           primary_class_cd_desc,
           difficulty,
           question_type,
           student_answer,
           time_spent_seconds,
           is_correct_answer
    from user_dsat_practice_test test
    join user u
    on test.fk_student_user_id = u.user_id
    join dsat_practice_test ref
    on test.fk_dsat_practice_test_id = ref.dsat_practice_test_id
    join user_event event
    on test.fk_user_event_id = event.user_event_id
    join user_dsat_practice_test_answer_sheet answers
    on test.user_dsat_practice_test_id = answers.fk_user_dsat_practice_test_id
    join blue_book_question_header head
    on answers.question_uid = head.uId
    join dsat_test_module_questions questions
    on answers.question_uid = questions.fk_bluebook_question_uid
    join dsat_test_module module
    on questions.fk_dsat_test_module_id = module.dsat_test_module_id
    where concat(first_name, " ", last_name) not in ('Student 01 BBT DTX',
 'BBT Shadab',
 '01022025 Bbt Student',
 'bbt prashant',
 'bbt prashant103',
 'Chromebook Testing',
 'BBT Prashant100',
 'Frodo Baggins',
 'self3 bbt',
 'John Snow',
 'Test BBT',
 'self01 bbttest',
 'Student BBT ATX',
 'Student 02 BBT',
 'TestSA Dsat',
 'TestS Dsat',
 'Student 01 BBT',
 'BBT Student')
 and event_date > '2024-10-08 08:00:00'
    '''

    # Add test list filter if provided
    if test_list:
        db_prompt += ' and dsat_practice_test_name in :test_list'


    # Execute query using text() for proper parameter binding
    test_df = pd.read_sql(text(db_prompt), engine)

    test_df['skill_desc'] = test_df['skill_desc'].map(subtopic_translation_dict)
    test_df['primary_class_cd_desc'] = [get_topic_code(val) for val in test_df['skill_desc']]

    return test_df

def clean_aggregate_data(data, unique_questions):

  data['event_name'] = pd.to_datetime(data['event_date'])
  data['full_name'] = data['first_name'] + " " + data['last_name']
  mods_dict = dict(zip(data['full_name'],data['module_name']))

  unique_mods = []

  for name in mods_dict.keys():
    if (name, mods_dict[name]) not in unique_mods:
      unique_mods.append((name, mods_dict[name]))

  indices_to_remove = []

  for mod in unique_mods:

    idx_lst = []

    if 'Math' in mod[1].split(" - ")[1]:
      idx_lst = list(data[(data['full_name']==mod[0]) &
                          (data['module_name']==mod[1])].index)
      if len(idx_lst) != 22:
        indices_to_remove += idx_lst
      else:
        pass

    elif 'Verbal' in mod[1].split(" - ")[1]:
      idx_lst = list(data[(data['full_name']==mod[0]) &
                          (data['module_name']==mod[1])].index)
      if len(idx_lst) != 27:
        indices_to_remove += idx_lst
      else:
        pass

  final_aggs = data.drop(indices_to_remove)
  final_aggs = final_aggs.reset_index(drop=True)
  final_aggs['correct_num'] = [1 if val=='Y' else 0 for val in final_aggs['is_correct_answer']]

  diff_dict = {
      'E' : 1,
      'M' : 2,
      'H' : 3
  }

  final_aggs['diff_encoded'] = final_aggs['difficulty'].map(diff_dict)
  final_aggs['weighted_acc'] = final_aggs['correct_num'] * final_aggs['diff_encoded']
  final_aggs = add_drift_vals(final_aggs, unique_questions)

  return final_aggs

######################################################################### PROFICIENCY STACK ####################################################################################

def calculate_weighted_acc(data, cats, cat_name='primary_class_cd_desc'):
	
  weighted = {}

  for cat in cats:
    if data[data[cat_name]==cat]['diff_encoded'].sum() != 0:
      weighted[cat] = (data[data[cat_name]==cat]['weighted_acc'].sum() / data[data[cat_name]==cat]['diff_encoded'].sum())
    else:
      weighted[cat] = 0

  return weighted

def regressed_rate_of_change(values, *, drop_na=True, return_model=False):
	
  y = np.asarray(values, dtype=float)

  if drop_na:
    mask = np.isfinite(y)
    y = y[mask]
    X = np.arange(len(values))[mask].reshape(-1,1)
  else:
    X = np.arange(len(y)).reshape(-1,1)

  model = LinearRegression().fit(X,y)
  slope = float(model.coef_[0])
  intercept = float(model.intercept_)
  r2 = float(model.score(X,y))

  if return_model:
    return slope, intercept, r2, model
  return slope

def calculate_growth(data, cats, cat_name='primary_class_cd_desc'):

  growth = {}

  EXAM_ORDER = ['1000D','901D','902D','903D','904D']
  exams = list(set(list(data['exam_name'])))
  exams = sorted(exams, key=lambda x: EXAM_ORDER.index(x))

  for cat in cats:
    per_test = []

    for exam in exams:
      single_dict = calculate_weighted_acc(data[data['exam_name']==exam], [cat], cat_name=cat_name)
      per_test.append(single_dict[cat])

    growth[cat] = regressed_rate_of_change(per_test)

  return growth

def calculate_proficiency(weighted, growth, lambda_1=0.5):
	
  profs = {}

  for val in weighted.keys():

    profs[val] = weighted[val] + ((1 - weighted[val]) * lambda_1 * growth[val])

  return profs

######################################################################### EFFICIENCY STACK ####################################################################################

def calculate_efficiency(data, weighted, cats, k=0.4, cat_name='primary_class_cd_desc'):
	
  eff = {}

  for cat in cats:
    mu = AGGREGATE_AVGTIME_MEAN_SD[cat][0]
    sigma = AGGREGATE_AVGTIME_MEAN_SD[cat][1]
    x_val = data[data[cat_name]==cat]['time_spent_seconds'].mean()
    z_time = (x_val - mu) / sigma
    
    eff[cat] = weighted[cat] - (k * z_time)
  
  return eff

def normalize_time(data):
	
  normed_times = []

  for i, row in data.iterrows():
    x_val = row['time_spent_seconds']
    sub = row['skill_desc']
    mu = AGGREGATE_AVGTIME_MEAN_SD[sub][0]
    sigma = AGGREGATE_AVGTIME_MEAN_SD[sub][1]
    normed_times.append((x_val - mu) / sigma)
  
  data['time_norm'] = normed_times 

  return data 

######################################################################### URGENCY STACK ####################################################################################

params = {
    'beta_1' : 2,
    'beta_2' : 1,
    'beta_3' : 1,
    'beta_4' : -1
}

def calculate_urgency(data, acc, grow, eff, cats, cat_name='primary_class_cd_desc', params=params):

  #### INITIALIZE ####

  urgencies = {}

  for cat in cats:

    #### BASE CASE #### 

    urg_val = 0

    #### CASE 1: ACCURACY UNDER CATEGORY MEAN --> add 2 * percent difference ####
    if acc[cat] < AGGREGATE_AVGTIME_MEAN_SD[cat][0]:
      urg_val += 2 * ((abs(acc[cat] - AGGREGATE_AVGTIME_MEAN_SD[cat][0]))/AGGREGATE_AVGTIME_MEAN_SD[cat][0])
    
    #### CASE 2: EFFICIENCY ABOVE A THRESHOLD --> add 1 * percent difference ####
    if eff[cat] > statistics.mean(eff.values()):
      urg_val += ((abs(eff[cat] - statistics.mean(eff.values())))) / statistics.mean(eff.values())
    
    #### CASE 3: POSITIVE OR NEGATIVE GROWTH ---> if positive, subtract growth, if negative, add 2 * growth #####
    if grow[cat] < 0:
      urg_val += 2 * abs(grow[cat])
    elif grow[cat] > 0:
      urg_val += -1 * (grow[cat])
    
    subset_wrong = data[(data[cat_name]==cat) & (data['is_correct_answer']=='N')]
    subset_right = data[(data[cat_name]==cat) & (data['is_correct_answer']=='Y')]

    conceptual_error = subset_wrong[subset_wrong['time_norm'] > 1].shape[0] / subset_wrong.shape[0]
    rushing = subset_wrong[subset_wrong['time_norm'] < -1].shape[0] / subset_wrong.shape[0]
    inefficient = subset_right[subset_right['time_norm'] > 1].shape[0] / subset_right.shape[0]
    mastery = subset_right[subset_right['time_norm'] < -1].shape[0] / subset_right.shape[0]

    #### FLAG 1: CONCEPTUAL ERROR ----> wrong, slow, threshold beta_1 ####
    if conceptual_error > 0.6:
      urg_val += params['beta_1']
    
    #### FLAG 2: SILLY MISTAKE ----> wrong, fast, threshold beta_2 ####
    if rushing > 0.2:
      urg_val += params['beta_2']

    #### FLAG 3: CORRECT BUT INEFFICIENT ----> right, slow, threshold beta_3 ####
    if inefficient > 0.4:
      urg_val += params['beta_3']
    
    #### FLAG 4: MASTERY ----> wrong, slow, threshold beta_1 ####
    if mastery > 0.8:
      urg_val += params['beta_4']
    
    urgencies[cat] = urg_val
  
  return urgencies

######################################################################### FOCUSTILT STACK ####################################################################################

focusTilt_params = {
    'k1' : 1,
    'k2' : 1,
    'c1' : 1,
    'c2' : 1,
    'c3' : 1,
    'c4' : 1,
    's1' : 1,
    's2' : 1,
    's3' : 1,
    's4' : 1,
    'lower' : -0.7,
    'higher' : 0.5
}

def sigmoid(x):
  return 1 / 1 + np.exp(-x)

def evaluate_focusTilt_vector(ft_vec):

  ft_mu = statistics.mean([val[1] for val in list(ft_vec.items())])
  ft_sigma = statistics.stdev([val[1] for val in list(ft_vec.items())])

  ft_vec = {k: (v - ft_mu) / ft_sigma for k,v in ft_vec.items()}

  return ft_vec

def make_decision(ft_vec, params=focusTilt_params):

  decision_vec = {}
  
  for val in ft_vec.keys():
    if ft_vec[val] < params['lower']:
      decision_vec[val] = 'prioritize strategy'
    else:
      if ft_vec[val] < params['higher']:
        decision_vec[val] = 'blended_plan'
      else:
        decision_vec[val] = 'prioritize content'
  
  return decision_vec


def create_focusTilt_vector(data, acc, cats, cat_name='primary_class_cd_desc', params=focusTilt_params, subject='Math'):

  focusTilt = {}
  ft_dist = []
  
  #### for content vector

  wrongSlow = {}
  easyMeds = {}
  longerTime = {}
  slowDrift = {}

  #### for strategy vector

  wrongFast = {}
  rightSlow = {}
  fastDrift = {}
  timeVar = {}

  avg_time_dict = {
      'Math' : 95,
      'Verbal' : 71
  }

  thresh = avg_time_dict[subject]

  for cat in cats:

    #### INITIALIZATION #### 
    # print(f'URGENCY CALCULATION FOR {cat}')
    # print("")
    # print("")
    cont = 0
    strat = 0
    subset0 = data[data[cat_name]==cat]
    subset1 = data[(data[cat_name]==cat) & 
                   data['is_correct_answer']=='N']
    subset2 = data[(data[cat_name]==cat) & 
                   (data['is_correct_answer']=='Y')]

    #### CONT FACTORS ####
    ## 1) wrongSlow
    if subset1.shape[0] != 0:
      wrongSlow[cat] = subset1[subset1['time_norm'] > 0].shape[0] / subset1.shape[0]
    else:
      wrongSlow[cat] = 0

    ## 2) easyMeds
    if subset1.shape[0] != 0:
      easyMeds[cat] = subset1[subset1['diff_encoded'] < 3].shape[0] / subset1.shape[0]
    else:
      easyMeds[cat] = 0
    
    ## 3) longerTime
    if subset0.shape[0] != 0:
      longerTime[cat] = subset0[subset0['time_spent_seconds'] > thresh].shape[0] / subset0.shape[0]
    
    ## 4) slowDrift Trajectory
    slowDrift_vals = []
    for exam in ['1000D','901D','902D','903D','904D']:
      if exam in list(set(list(subset0['exam_name']))):
        slowDrift_vals.append(subset0[(subset0['exam_name']==exam)]['slow_drift'].mean())
    m, b, _, __ = regressed_rate_of_change(slowDrift_vals, return_model=True)
    slowDrift[cat] = b + (1- (params['k1'] * m))
    
    # print(f"CONT FACTORS: (wrongSlow : {wrongSlow[cat]}), (easyMeds: {easyMeds[cat]}), (longerTime: {longerTime[cat]}), (slowDrift: {slowDrift[cat]})")
    # print("")
    # print("")

    #### STRAT FACTORS ####
    ## 1) wrongFast
    if subset1.shape[0] != 0:
      wrongFast[cat] = subset1[subset1['time_norm'] < 0].shape[0] / subset1.shape[0]
    else:
      wrongFast[cat] = 0
    
    ## 2) rightSlow
    if subset2.shape[0] != 0:
      rightSlow[cat] = subset2[subset2['time_spent_seconds'] > thresh].shape[0] / subset2.shape[0]

    
    ## 3) fastDrift Trajectory
    fastDrift_vals = []
    for exam in ['1000D','901D','902D','903D','904D']:
      if exam in list(set(list(subset0['exam_name']))):
        fastDrift_vals.append(subset0[subset0['exam_name']==exam]['fast_drift'].mean())
    m, b, _, __ = regressed_rate_of_change(fastDrift_vals, return_model=True)
    fastDrift[cat] = b + (1 - (params['k2'] * m))
    
    ## 4) High Drift Variance
    var_test = statistics.variance(list(set(list(subset0['time_spent_seconds']))))
    if var_test > AGGREGATE_OVERALL_TIME_VARIANCE[cat]:
      timeVar[cat] = (var_test - AGGREGATE_OVERALL_TIME_VARIANCE[cat]) / AGGREGATE_OVERALL_TIME_VARIANCE[cat]
    else:
      timeVar[cat] = 0
    
    # print(f"STRAT FACTORS: (wrongFast: {wrongFast[cat]}), (rightSlow: {rightSlow[cat]}), (fastDrift: {fastDrift[cat]}), (timeVar: {timeVar[cat]})")
    # print("")
    # print("")

    cont = (params['c1'] * wrongSlow[cat]) + (params['c2'] * easyMeds[cat]) + (params['c3'] * longerTime[cat]) + (params['c4'] * slowDrift[cat])
    strat = (params['s1'] * wrongFast[cat]) + (params['s2'] * rightSlow[cat]) + (params['s3'] * fastDrift[cat]) + (params['s4'] * timeVar[cat])

    # print("**************************************************************************")
    # print("CONT:")
    # print(f"({params['c1']} * {wrongSlow[cat]}) + ({params['c2']} * {easyMeds[cat]}) + ({params['c3']} * {longerTime[cat]}) + ({params['c4']} * {slowDrift[cat]})")
    # print("")
    # print("")
    # print("STRAT:")
    # print(f"({params['s1']} * {wrongFast[cat]}) + ({params['s2']} * {rightSlow[cat]}) + ({params['s3']} * {fastDrift[cat]}) + ({params['s4']} * {timeVar[cat]})")
    focusTilt[cat] = sigmoid(cont-strat)
    # print(f"FOCUS TILT = sigmoid(cont - strat) = {focusTilt[cat]}")
    # print("")
    # print("")
    # print("**************************************************************************")  

  new_ft = evaluate_focusTilt_vector(focusTilt)

  decision_vec = make_decision(new_ft)

  return decision_vec, new_ft

####################################################################### FULL CONSOLIDATION ####################################################################################

def get_analysis(first_name, last_name, unique_questions, chosen_subject):
    
    data = fetch_student_test_data(first_name, last_name)
    data = fix_student_dset(data, unique_questions)
    
    data_subj = data[data['subject']==chosen_subject]
    
    tops = list(set(list(data_subj[data_subj['primary_class_cd_desc']])))
    subs = list(set(list(data_subj[data_subj['skill_desc']])))
    
    weighted_tops = calculate_weighted_acc(data_subj, tops)
    weighted_subs = calculate_weighted_acc(data_subj, subs, cat_name='skill_desc')
    
    growth_tops = calculate_growth(data_subj, tops)
    growth_subs = calculate_growth(data_subj, subs, cat_name='skills_desc')
    
    prof_tops = calculate_proficiency(weighted_tops, growth_tops)
    prof_subs = calculate_proficiency(weighted_subs, growth_subs)
    
    eff_tops = calculate_efficiency(data_subj, weighted_tops, tops)
    eff_subs = calculate_efficiency(data_subj, weighted_subs, subs, k=0.4, cat_name='skill_desc')
    
    data_subj = normalize_time(data_subj)
    
    urg_tops = calculate_urgency(data_subj, weighted_tops, growth_tops, eff_tops, tops)
    urg_subs = calculate_urgency(data_subj, weighted_subs, growth_subs, eff_subs, subs, cat_name='skill_desc')
    
    decision_tops, ft_tops = create_focusTilt_vector(data_subj, weighted_tops, tops)
    decision_subs, ft_subs = create_focusTilt_vector(data_subj, weighted_subs, subs, cat_name='skill_desc')
    
    return weighted_tops, weighted_subs, growth_tops, growth_subs, prof_tops, prof_subs, eff_tops, eff_subs, urg_tops, urg_subs, decision_tops, decision_subs, ft_tops, ft_subs