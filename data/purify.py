import psycopg2
import random

class db:
    def __init__(self, host, username, password):
        self.conn = psycopg2.connect(
            host=host, user=username, password=password)
        self.conn.autocommit = True

    def dbq(self, query):
        cur = self.conn.cursor()
        cur.execute(query)
        data = cur.fetchall()
        cur.close()
        return data

    def dbep(self, query, params):
        cur = self.conn.cursor()
        cur.execute(query, params)
        cur.close()
        return True

    def dbe(self, query):
        cur = self.conn.cursor()
        cur.execute(query)
        cur.close()
        return True

    def dbd(data, columns):
        if len(data[0]) < len(columns):
            raise Exception("dbd got columns that dont match data length.")
        return [{column: value for column, value in zip(columns, row)} for row in data]

    def close(self):
        self.conn.close()

conn = db("localhost","postgres","password")

# ~~~~~~~~~
# Create pure shell
# ~~~~~~~~~
create_table_query = """
CREATE TABLE if not exists pure_pws (value text, length bigint, unq bigint, embedding vector(3072), 
                                        lower_case bigint, upper_case bigint, special_case bigint, number_case bigint, 
                                        unq_lower_case bigint, unq_upper_case bigint, unq_special_case bigint, unq_number_case bigint)
"""

conn.dbe(create_table_query)


# ~~~~~~~~~
# Populate only normal characters, unique count from clean.py
# ~~~~~~~~~
instantiate = """
INSERT INTO public.pure_pws
(value, length, unq, embedding, lower_case, upper_case, special_case, number_case, unq_lower_case, unq_upper_case, unq_special_case, unq_number_case)
SELECT distinct value, length, unq, embedding, lower_case, upper_case, special_case, number_case, unq_lower_case, unq_upper_case, unq_special_case, unq_number_case
FROM public.pws
where value ~* '^[a-zA-Z0-9~!@#$%^&*()_=+|\\{}\[\]:";''/<> ,.?`-]*$'
"""

conn.dbe(instantiate)
