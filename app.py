from flask import Flask, send_file

app = Flask(__name__)

@app.get("/")
def trang_chu():
    return send_file("index.html")

@app.get("/studio")
def xuong_thiep():
    return send_file("studio.html")
