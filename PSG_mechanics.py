import numpy as np
import pandas as pd
import time
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

import pikepdf

import csv
from bs4 import BeautifulSoup, NavigableString, Comment

import re
from html import unescape


import time, pathlib

import base64
import os
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from PyPDF2 import PdfMerger
import re

from regex_stuff import * 

import warnings


'''
JUST CONTAINS WHAT IS NECESSARY FOR PRACTICE SET GENERATION:

1) Imports and constants (imports above, constants below)
2) Metric analysis---basically most of the Jordan bot stuff, urgency is being used to get question amts (NOT IMPLEMENTED YET)
3) Database call to get worksheet data
4) csv to html, html to pdf transcriptions

I will add the higher level stuff as I go---hoping to ultimately merge this with Jordan bot but we'll see
'''
'''
*********************************************************** CONSTANTS BELOW ***********************************************************
'''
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

'''
*********************************************************** CSV TO HTML ***********************************************************
'''
def psg_generate(input_file, output_file, title):
    print("convert convert convert ! ! !  (X L)")

    # Read the CSV file
    with open(input_file, 'r', encoding='utf-8-sig') as csvfile:
        reader = csv.DictReader(csvfile)
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        rows = list(reader)

    html_template = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>{title}</title>
  <link href="https://fonts.cdnfonts.com/css/sofia-pro" rel="stylesheet">
  <script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
  <style>
      body {{
          font-family: 'Sofia Pro', -apple-system, sans-serif;
          font-size: 12pt;
          font-weight: 400;
          line-height: 1.5;
          max-width: 900px;
          margin: 0 auto;
          padding: 25px 0.8cm; /* match 0.8cm margin sides */
      }}
      /* === Sharp Sans local mappings (Windows local files) === */
      /* Book / Regular (400) */
      @font-face {{
        font-family: "Sharp Sans";
        src:
          local("Sharp Sans Book"),
          local("SharpSans-Book"),
          url("file:///C:/Users/wriky/Downloads/Sharp%20Type%20Order%20%23ST-256723031/Sharp%20Sans/TTF-Windows/SharpSans-Book.ttf") format("truetype");
        font-weight: 400;
        font-style: normal;
        font-display: swap;
      }}
      /* Bold (700) */
      @font-face {{
        font-family: "Sharp Sans";
        src:
          local("Sharp Sans Bold"),
          local("SharpSans-Bold"),
          url("file:///C:/Users/wriky/Downloads/Sharp%20Type%20Order%20%23ST-256723031/Sharp%20Sans/TTF-Windows/SharpSans-Bold.ttf") format("truetype");
        font-weight: 700;
        font-style: normal;
        font-display: swap;
      }}
      /* ExtraBold (800) */
      @font-face {{
        font-family: "Sharp Sans";
        src:
          local("Sharp Sans ExtraBold"),
          local("SharpSans-ExtraBold"),
          local("SharpSans-Extrabold"),
          url("file:///C:/Users/wriky/Downloads/Sharp%20Type%20Order%20%23ST-256723031/Sharp%20Sans/TTF-Windows/SharpSans-ExtraBold.ttf") format("truetype");
        font-weight: 800;
        font-style: normal;
        font-display: swap;
      }}
      h1, h2, h3, h4, .page-title {{
        font-family: "Sharp Sans", Arial, sans-serif;
        font-weight: 700;
      }}
      html, body {{ font-synthesis: none; }}
      .header-title {{
          font-family: 'Sharp Sans', sans-serif;
          font-size: 2.5rem;
          font-weight: 700;
          text-align: center;
          margin: 20px 0 40px 0;
          letter-spacing: -0.5px;
      }}
      .prompt {{ font-weight: 500; margin-bottom: 12px; }}
      .choices {{ margin-left: 30px; }}
      .choice {{
          display: flex;
          margin-bottom: 8px;
          align-items: baseline;
      }}
      .choice-letter {{ min-width: 25px; font-weight: 700; }}
      .choice-text {{ flex: 1; }}
      .rationale {{
          font-family: 'Sofia Pro', sans-serif;
          font-weight: 300;
          margin-top: 15px;
          padding-top: 10px;
          border-top: none;
      }}
      .question {{
          margin-bottom: 30px;
          padding-bottom: 20px;
          border: none;
          page-break-inside: avoid;
          break-inside: avoid;
          display: block;
      }}
      .page-title {{
        display: block;
        font-family: 'Sharp Sans', sans-serif;
        font-size: 21pt;
        font-weight: 800;
        text-align: center;
        color: #000;
        margin: 0 0 40px 0;
        padding-bottom: 10px;
        border-bottom: 2px solid #000;
        background: none;
        box-shadow: none;
      }}

      .question:last-child {{ margin-bottom: 15px; }}
      .question-id {{ font-size: 13pt; font-weight: 600; margin-bottom: 10px; }}
      @media (max-width: 768px) {{
          body {{ padding: 15px 0.8cm; font-size: 11pt; }}
          .header-title {{ margin: 20px 0 30px 0; font-size: 2.2rem; }}
          .choices {{ margin-left: 20px; }}
      }}
  </style>
  

</head>
<body>
    <div class="page-title">{title}</div>
    {questions}
</body>
</html>
"""

    def clean(val: str) -> str:
        if val is None:
            return ""
        v = str(val).strip()
        return "" if v == "" or v.lower() == "na" else v

    questions_html = ""
    for i, row in enumerate(rows, 1):
        qid = int(float(str(clean(row.get('sort_order', ''))).strip()))
        qval = clean(row.get('style', ''))
        prompt = clean(row.get('prompt', ''))
        stem = clean(row.get('stem', ''))
        body = clean(row.get('body', ''))
        stim = clean(row.get('stimulus', ''))
        rationale = clean(row.get('rationale', '')) if 'rationale' in row else ""
        correct = clean(row.get('correct_choice', '')).upper()

        choices = {
            'A': row.get('choice_a', '').strip(),
            'B': row.get('choice_b', '').strip(),
            'C': row.get('choice_c', '').strip(),
            'D': row.get('choice_d', '').strip()
        }
        choices = {k: v for k, v in choices.items() if v.lower() != "na" and v.strip() != ""}

        questions_html += f"""
        <div class="question">
          <div class="question-id">Question {qid} ({qval})</div>
          {f'<div class="prompt">{prompt}</div>' if prompt else ''}
          {f'<div class="stem">{stem}</div>' if stem else ''}
          {f'<div class="body">{body}</div>' if body else ''}
          {f'<div class="stem">{stim}</div>' if stim else ''}
          """

        if choices:
            questions_html += """
          <div class="choices">"""
            for letter, text in choices.items():
                questions_html += f"""
            <div class="choice">
                <div class="choice-letter">({letter})</div>
                <div class="choice-text">{text}</div>
            </div>"""
            questions_html += """
          </div>"""
        else:
            questions_html += """
          <div class="free-response"></div>"""
        
        if rationale:
              questions_html += f"""<div class="rationale"><strong>Rationale:</strong> {rationale}</div>"""
        else:
          pass
          

        questions_html += """
        </div>"""  # Removed <hr> so no visible line

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(html_template.format(title=title, questions=questions_html))

    print(f"Generated adaptive worksheet: {output_file}")
    
'''
*********************************************************** HTML TO PDF ***********************************************************
'''

def html_to_pdf_math_enhanced(html_file, output_pdf):
    """Convert HTML to PDF with proper MathJax rendering + Sharp Sans title checks."""
    chrome_options = Options()
    chrome_options.add_argument('--headless=new')   # new headless is nicer with fonts
    chrome_options.add_argument('--no-sandbox')
    chrome_options.add_argument('--disable-dev-shm-usage')
    chrome_options.add_argument('--disable-gpu')
    chrome_options.add_argument('--force-device-scale-factor=1')
    chrome_options.add_argument('--font-render-hinting=none')
    chrome_options.add_argument('--allow-file-access-from-files')

    driver = webdriver.Chrome(options=chrome_options)
    try:
        file_url = pathlib.Path(html_file).resolve().as_uri()
        driver.get(file_url)

        # Wait for MathJax (if present)
        driver.execute_script("""
            if (typeof MathJax !== 'undefined' && MathJax.typesetPromise) {
                return MathJax.typesetPromise();
            }
            return null;
        """)
        # Ensure fonts are fully loaded
        driver.execute_script("return document.fonts.ready && document.fonts.ready.then(() => true)")

        # -------- Check #1: Inject a last-word-wins CSS block to force Sharp Sans on titles
        driver.execute_script("""
          const css = `
            /* take over common title spots (HTML + possible SVG text) */
            h1, h2, h3, h4, .title, .page-title, #title,
            header h1, header .title,
            svg text, .mjx-svg text, .mjx-svg-text {
              font-family: "Sharp Sans", Arial, sans-serif !important;
              font-weight: 700 !important;
            }
            /* catch any inline styles or title-like classes still fighting us */
            [style*="font-family"], [class*="title"] {
              font-family: "Sharp Sans", Arial, sans-serif !important;
            }
          `;
          const tag = document.createElement('style');
          tag.setAttribute('data-injected', 'force-sharp-sans');
          tag.textContent = css;
          document.head.appendChild(tag);
        """)

        # Give the browser a tick to reflow with the injected CSS
        time.sleep(0.1)

        # -------- Check #2: Log what Chrome thinks your title is using
        info = driver.execute_script("""
          function snap(e){
            if(!e) return null;
            const cs = getComputedStyle(e);
            return {
              tag: e.tagName,
              id: e.id || "",
              class: (e.className || "").toString(),
              text: (e.textContent || "").trim().slice(0, 120),
              fontFamily: cs.fontFamily,
              fontWeight: cs.fontWeight,
              fontSize: cs.fontSize
            };
          }
          // Big heading-looking element among h1..h4/.title/.page-title/#title
          const big = [...document.querySelectorAll('h1,h2,h3,h4,.title,.page-title,#title')]
                      .sort((a,b)=>parseFloat(getComputedStyle(b).fontSize)-parseFloat(getComputedStyle(a).fontSize))[0];
          // Also sample first visible SVG text node, if any (for SVG-rendered titles)
          const svgText = document.querySelector('svg text');
          return [snap(big), snap(svgText)];
        """)
        print("[Title debug]", info)

        # Print options
        print_options = {
            'landscape': False,
            'printBackground': True,
            'preferCSSPageSize': False,  # specifying explicit size below
            'paperWidth': 8.5,
            'paperHeight': 11,
            'marginTop': 0.5,
            'marginBottom': 0.5,
            'marginLeft': 0.75,
            'marginRight': 0.75,
            'scale': 1.0
        }

        result = driver.execute_cdp_cmd('Page.printToPDF', print_options)
        with open(output_pdf, 'wb') as f:
            f.write(base64.b64decode(result['data']))
        print(f"[OK] Wrote PDF → {output_pdf}")

    finally:
        driver.quit()

'''
*********************************************************** PDF COLLATION ***********************************************************
'''

def merge_pdfs(pdf_files, output_name):
	
  pdf_merger = pikepdf.Pdf.new()

  for pdf_file in pdf_files:
    with pikepdf.open(pdf_file) as pdf:
      pdf_merger.pages.extend(pdf.pages)

  pdf_merger.save(f'{output_name}.pdf')


  print(f"Merged PDF saved as {f'{output_name}.pdf'}.")

'''
*********************************************************** WORKSHEET DATA PROCESS ***********************************************************
'''

def retrieve_worksheet_data(id_list):
	
    engine = create_engine(
        "mysql+pymysql://portalmycramcrew_ro:Cr%40mCrew!123@mycramcrew.com:3306/portalmycramcrew_live"
    )

    # Base SQL query
    db_prompt = '''
    select questionId, question_id, CONCAT("ccw-",question_id) as ccw_num, skill_desc, prompt, body, stem, stimulus, choice_a, choice_b, choice_c, choice_d, correct_choice, rationale
	from blue_book_question_header head 
	join blue_book_question_details detail 
	on head.uId = detail.uId 
	where question_id in :id_list
    '''

    # Prepare parameters
    params = {
        'id_list' : id_list
    }

    # Execute query using text() for proper parameter binding
    test_df = pd.read_sql(text(db_prompt), engine, params=params)

    return test_df

def generate_worksheets(sub, subs_dict, styles):
    
    ws_df = retrieve_worksheet_data(subs_dict[sub])
    ws_df['style'] = ws_df['ccw_num'].map(styles)
    ws_df = ws_df.sort_values(by='style')
    ws_df['sort_order'] = range(1, len(ws_df) + 1)
    
    ws_df.to_csv(f"output_csv/{sub}_solns.csv")
    ws_df.drop(columns=['correct_choice','rationale']).to_csv(f"output_csv/{sub}_questions.csv")
    
    psg_generate(f"output_csv/{sub}_solns.csv", f"output_html/{sub}_solns.html", f"{sub} Worksheet Solutions")
    psg_generate(f"output_csv/{sub}_questions.csv",f"output_html/{sub}_questions.html",f"{sub} Worksheet")
    
    html_to_pdf_math_enhanced(f"output_html/{sub}_solns.html",f"output_pdf/{sub}_solns.pdf")
    html_to_pdf_math_enhanced(F"output_html/{sub}_questions.html",f"output_pdf/{sub}_questions.pdf")
    
    return f"output_pdf/{sub}_questions.pdf", f"output_pdf/{sub}_solns.pdf"

def question_set_generation_flow(all_math, question_vibes, topic):
    
    topic_dict = {
		'ALG' : ['LE1','LE2','LF','SLE2','LE12'],
        'ADV' : ['NLE1S2','NLF','EE'], 
        'PSDA' : ['DATA1','DATA2','RATP','PERC','PCOND','SSME'],
        'GTRIG' : ['AV','LAT','RATRIG','CIRC'],
        'INFO' : ['INFERENCE','CENTRAL','COMMAND'],
        'CRAFT' : ['CROSS','STRUCPURP','WIC'],
        'EXP' : ['RHET','TRANS'],
        'CONV' : ['FORM','BOUND']}
    
    subs_dict = {}
    styles_dict = {}
    available_styles = {}
    
    q_concat = []
    soln_concat = []
    
    all_math['subtopic'] = all_math['subtopic'].map(quest_convert)
    all_math = all_math[~all_math['style'].isna()]
    
    styles_qs = dict(zip(question_vibes['questionId'], question_vibes['vibe']))
    ccw_styles = dict(zip(all_math['portal_id'], all_math['style']))
    
    for val in list(set(list(all_math['subtopic']))):
        subs_dict[val] = list(set(list(all_math[all_math['subtopic']==val].sort_values(by='style')['database_id'])))
        styles_dict[val] = list(set(list(all_math[all_math['subtopic']==val]['style'])))
    
    for _, row in all_math.iterrows():
        
        if row['bb_id'] in styles_qs.keys():
            available_styles[row['bb_id']] = styles_qs[row['bb_id']]
        elif row['portal_id'] in styles_qs.keys():
            available_styles[row['bb_id']] = styles_qs[row['portal_id']]
        else:
            pass
    
    for sub in topic_dict[topic]:
        
        sub_q, sub_soln = generate_worksheets(sub, subs_dict, ccw_styles)
        q_concat.append(sub_q)
        soln_concat.append(sub_soln)
    
    merge_pdfs(q_concat, f'{topic}_comprehensive_worksheet')
    merge_pdfs(soln_concat, f'{topic}_comprehensive_worksheet_soln')