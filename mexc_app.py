import os,time,threading,requests,numpy as np
from flask import Flask,render_template_string
from lightgbm import LGBMRegressor
app=Flask(__name__)
symbols=("SOL","AAVE","FIGHT","ADA","DUSK")
states={s:{"status":"Загрузка данных MEXC"} for s in symbols}
def scan(symbol):
        state=states[symbol]
        try:
            errors=[]
            d=None
            for host in ("https://contract.mexc.com","https://api.mexc.com"):
                try:
                    r=requests.get(host+"/api/v1/contract/kline/"+symbol+"_USDT",params={"interval":"Min5"},headers={"Accept":"application/json","User-Agent":"MEXCQuantAnalytics/1.0"},timeout=15)
                    r.raise_for_status()
                    payload=r.json()
                    candidate=payload.get("data")
                    if not isinstance(candidate,dict) or not all(k in candidate for k in ("close","high","low","time")):
                        raise ValueError(str(payload.get("message",payload.get("msg","Нет свечей")))+" code="+str(payload.get("code")))
                    if len(candidate["close"])<100: raise ValueError("Недостаточно свечей")
                    if time.time()-float(candidate["time"][-1])>900: raise ValueError("Устаревшие свечи")
                    d=candidate
                    break
                except Exception as e:
                    errors.append(host+": "+str(e))
            if d is None: raise ValueError("; ".join(errors))
            c=np.asarray(d["close"],dtype=float)
            if len(c)<100: raise ValueError("Недостаточно свечей")
            c=c[:-1]
            x=np.array([[c[i]/c[i-k]-1 for k in (1,3,6,12,24)] for i in range(24,len(c))])
            y=c[30:]/c[24:-6]-1
            n=int(len(y)*.8)
            model=LGBMRegressor(n_estimators=40,n_jobs=1,verbosity=-1)
            model.fit(x[:n-6],y[:n-6])
            score=float(np.mean(np.sign(model.predict(x[n:len(y)]))==np.sign(y[n:])))
            model.fit(x[:len(y)],y)
            p=float(model.predict(x[-1:])[0])
            price=float(c[-1])
            h=np.asarray(d["high"],dtype=float)[:-1]
            l=np.asarray(d["low"],dtype=float)[:-1]
            atr=float(np.mean(np.maximum(h[1:]-l[1:],np.maximum(abs(h[1:]-c[:-1]),abs(l[1:]-c[:-1])))[-14:]))
            direction=1 if p>0 else -1
            lo=price-0.2*atr
            hi=price+0.2*atr
            stop=price-direction*1.5*atr
            worst=hi if direction==1 else lo
            risk=abs(worst-stop)
            state.update(entry_low=format(lo,".7g"),entry_high=format(hi,".7g"),stop=format(stop,".7g"),tp1=format(worst+direction*risk,".7g"),tp2=format(worst+direction*2*risk,".7g"),tp3=format(worst+direction*3*risk,".7g"),atr=format(atr,".7g"))
            state.update(status="Данные получены",price=price,forecast=round(p*100,3),side="LONG" if p>0 else "SHORT",accuracy=round(score*100,1),updated=time.strftime("%Y-%m-%d %H:%M UTC",time.gmtime()))
        except Exception as e:
            state.update(status="Ошибка источника: "+str(e))
def run():
    while True:
        for symbol in symbols:
            scan(symbol)
            time.sleep(1)
        time.sleep(300)
@app.route("/")
def home():
    return render_template_string("""<meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="30"><style>body{background:#101820;color:#eee;font:18px system-ui;padding:20px}section{background:#202d38;padding:18px;border-radius:16px}small{color:#bbb}</style><h2>MEXC QUANT AI</h2>{% for symbol,s in states.items() %}<section style="margin-bottom:16px"><p>{{s.status}}</p><h3>{{symbol}}/USDT Futures</h3>{% if s.price and s.status == "Данные получены" %}<p>Последняя закрытая свеча: {{s.price}}</p><h2 style="color:{{ '#49d99a' if s.side == 'LONG' else '#ff7777' }}">{{s.side}}</h2><p>Диапазон входа: <b>{{s.entry_low}} – {{s.entry_high}}</b></p><p style="color:#ff7777">Stop Loss: {{s.stop}}</p><p style="color:#49d99a">Take Profit 1: {{s.tp1}} (1R)<br>Take Profit 2: {{s.tp2}} (2R)<br>Take Profit 3: {{s.tp3}} (3R)</p><p>ATR (14): {{s.atr}}</p><small>Расчетные уровни по закрытой свече, не подтвержденные исполнением. Не входить вне диапазона. Комиссии и проскальзывание не учтены.</small><p>Прогноз на 30 мин: {{s.forecast}}%</p><p>Историческая точность направления: {{s.accuracy}}%</p><small>{{s.updated}}</small>{% endif %}</section>{% endfor %}<p>Только аналитика. LightGBM, не FreqAI. Не торговый сигнал с гарантией. Обновление модели каждые 5 минут.</p>""",states={k:dict(v) for k,v in states.items()})
threading.Thread(target=run,daemon=True).start()
if __name__=="__main__": app.run(host="0.0.0.0",port=int(os.getenv("PORT","10000")))
