import os,time,threading,requests,numpy as np
from flask import Flask,render_template_string
from lightgbm import LGBMRegressor
app=Flask(__name__)
state={"status":"Загрузка данных MEXC"}
def run():
    while True:
        try:
            r=requests.get("https://contract.mexc.com/api/v1/contract/kline/SOL_USDT",params={"interval":"Min5","start":int(time.time())-86400*3,"end":int(time.time())},timeout=20)
            r.raise_for_status()
            d=r.json()["data"]
            c=np.asarray(d["close"],dtype=float)
            if len(c)<100: raise ValueError("Недостаточно свечей")
            c=c[:-1]
            x=np.array([[c[i]/c[i-k]-1 for k in (1,3,6,12,24)] for i in range(24,len(c))])
            y=c[30:]/c[24:-6]-1
            n=int(len(y)*.8)
            model=LGBMRegressor(n_estimators=40,n_jobs=1,verbosity=-1)
            model.fit(x[:n],y[:n])
            score=float(np.mean(np.sign(model.predict(x[n:len(y)]))==np.sign(y[n:])))
            model.fit(x[:len(y)],y)
            p=float(model.predict(x[-1:])[0])
            price=float(c[-1])
            state.update(status="Данные получены",price=price,forecast=round(p*100,3),side="LONG" if p>0 else "SHORT",accuracy=round(score*100,1),updated=time.strftime("%Y-%m-%d %H:%M UTC",time.gmtime()))
        except Exception as e:
            state.update(status="Ошибка источника: "+str(e))
        time.sleep(300)
@app.route("/")
def home():
    return render_template_string("""<meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="30"><style>body{background:#101820;color:#eee;font:18px system-ui;padding:20px}section{background:#202d38;padding:18px;border-radius:16px}small{color:#bbb}</style><h2>MEXC QUANT AI</h2><section><p>{{s.status}}</p><h3>SOL/USDT Futures</h3>{% if s.price %}<p>Последняя закрытая свеча: {{s.price}}</p><h2>{{s.side}}</h2><p>Прогноз на 30 мин: {{s.forecast}}%</p><p>Историческая точность направления: {{s.accuracy}}%</p><small>{{s.updated}}</small>{% endif %}</section><p>Только аналитика. LightGBM, не FreqAI. Не торговый сигнал с гарантией. Обновление модели каждые 5 минут.</p>""",s=dict(state))
threading.Thread(target=run,daemon=True).start()
if __name__=="__main__": app.run(host="0.0.0.0",port=int(os.getenv("PORT","10000")))
