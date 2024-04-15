import psycopg2

class db:
    def __init__(self, host,username,password):
        self.conn = psycopg2.connect(host=host, user=username, password=password)
        self.conn.autocommit = True

    def dbq(self,query):
        cur = self.conn.cursor()
        cur.execute(query)
        data = cur.fetachall()
        cur.close()
        return data

    def dbe(self,query):
        cur = self.conn.cursor()
        cur.execute(query)
        cur.close()
        return True
    
    def dbep(self, query, params):
        cur = self.conn.cursor()
        cur.execute(query, params)
        cur.close()
        return True

    def dbd(data,columns):
        if len(data[0])<len(columns):
            raise Exception("dbd got columns that dont match data length.")
        return [{column: value for column, value in zip(columns, row)} for row in data]
    def close(self):
        self.conn.close()