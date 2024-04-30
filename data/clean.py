"""
Purpose of this script is to curate the data from open_source/gpt and to insert it into database with basic identifiers

Proposed data model:
name == pws
value (text) | length (int) | unq (int) | embedding (vector [3072]) | lower_case (int) | upper_case (int) | special_case (int) | unq_lower_case (int) | unq_upper_case (int) | unq_special_case (int)

text-embedding-3-large shoudl be used for the embeddings portion
"""
from lib.embedding import get_embedding
from lib.db import db
from lib.files import parse_data
from lib.pw_stats import stats
import os
import json
import datetime

def output_filename(file_extension=".txt"):
    ts = datetime.datetime.now()
    return f"{ts.year}-{ts.month}-{ts.day}-{ts.hour}-{ts.min}-{ts.second}-{ts.microsecond}{file_extension}"

print("Setting up database...")
# Database conn
conn = db("localhost","postgres","password")
setup_query = """CREATE EXTENSION if not exists vector"""
table_instantiation = """
        CREATE TABLE if not exists pws (value text, length bigint, unq bigint, embedding vector(3072), 
                                        lower_case bigint, upper_case bigint, special_case bigint, number_case bigint, 
                                        unq_lower_case bigint, unq_upper_case bigint, unq_special_case bigint, unq_number_case bigint)"""
conn.dbe(setup_query)
conn.dbe(table_instantiation)

print("Reading files...")
# Relative data dirs
raw_dirs = ["chat_gpt/output/w_special_chars", "open_source/raw/seclists","open_source/raw/yuqian"]
raw_pws = []
# For each dir
for d in raw_dirs:
    # Read the text files
    d_files = list(os.listdir(d))
    for f in d_files:
        if f[-4:]!=".txt":
            continue
        file_data = parse_data(os.path.join(d,f))
        raw_pws.extend(file_data)

print(f"Files read - total of {len(raw_pws)} passwords to clean")


# Due to previous error we re-run
prev = conn.dbq("select distinct value from pws")
clean_pws = [i[0] for i in prev]
errors_from_r1 = 3754303 # 51092
clean_idx = len(clean_pws)+errors_from_r1
sub_pws = raw_pws[len(clean_pws)+errors_from_r1:]

for rp in sub_pws:
    clean_idx+=1
    print(f"Processsing {clean_idx}/{len(raw_pws)} ({round((clean_idx/len(raw_pws)),4)*100}%) - {(clean_idx-len(clean_pws))+errors_from_r1} duplicates/bad passwords found.", end="\r", flush=True)
    # Unique passwords of credible length (5 minimum? 24 maximum?)
    if len(rp)>=5 and len(rp)<=24:
    # if len(rp)>=5 and len(rp)<=24 and rp not in clean_pws:
        clean_pws.append(rp)
        analysis = stats(rp)
        ins_q = """INSERT INTO public.pws
        (value, length, unq, embedding, lower_case, upper_case, special_case, number_case, unq_lower_case, unq_upper_case, unq_special_case, unq_number_case)
        VALUES(%(value)s, %(length)s, %(unq)s, %(embedding)s, %(lower_case)s, %(upper_case)s, %(special_case)s, %(number_case)s, %(unq_lower_case)s, %(unq_upper_case)s, %(unq_special_case)s, %(unq_number_case)s);
        """
        conn.dbep(ins_q,analysis)


# Error bound update
# 3284874/28536149 (11.51%) - 51092 duplicates/bad passwords found.

# Close connection
conn.close()

# For post cleanup:
identify_query = r"""
SELECT *
FROM pws
WHERE value !~* '^[a-zA-Z0-9~!@#$%^&*()_=+|\\{}\[\]:";''/<> ,.?`-]*$'
"""